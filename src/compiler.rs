//! The two optimization passes that turn a naive graph into an execution plan.
//!
//! 1. **Fusion** - peephole rewrites that collapse adjacent ops into one kernel:
//!    `RmsNormRaw -> MulVec` becomes a single `RmsNorm`, and `Silu -> Mul`
//!    becomes a single `SwiGLU`. Fewer ops means fewer full passes over the
//!    activation and one less intermediate buffer per match.
//!
//! 2. **Memory planning** - a linear-scan liveness analysis that reuses buffers.
//!    Each value's lifetime is `[def, last_use]`; non-overlapping lifetimes share
//!    a slot. This is register allocation, applied to activation tensors: it turns
//!    ~N live buffers into a handful of reused slots.

use crate::graph::{Graph, Op, Value};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct CompileStats {
    pub ops_before: usize,
    pub ops_after: usize,
    pub fused_rmsnorm: usize,
    pub fused_swiglu: usize,
    pub values: usize,
    pub slots: usize,
    pub naive_bytes: usize,
    pub planned_bytes: usize,
}

impl CompileStats {
    pub fn report(&self) -> String {
        let saved = if self.naive_bytes > 0 {
            100.0 * (1.0 - self.planned_bytes as f64 / self.naive_bytes as f64)
        } else {
            0.0
        };
        format!(
            "compiler: {} ops -> {} ops ({} rmsnorm + {} swiglu fused)\n\
             compiler: {} activation values -> {} reused buffers \
             ({:.1} KB -> {:.1} KB activations, {:.0}% saved)",
            self.ops_before,
            self.ops_after,
            self.fused_rmsnorm,
            self.fused_swiglu,
            self.values,
            self.slots,
            self.naive_bytes as f64 / 1024.0,
            self.planned_bytes as f64 / 1024.0,
            saved,
        )
    }
}

/// The output of compilation: the optimized op list plus a buffer assignment.
pub struct Plan {
    pub ops: Vec<Op>,
    pub value_len: Vec<usize>,
    /// `slot_of[value]` = which physical buffer holds that value (usize::MAX if
    /// the value is never materialized, e.g. a fused-away temporary).
    pub slot_of: Vec<usize>,
    pub slot_len: Vec<usize>,
    pub input: Value,
    pub output: Value,
    pub stats: CompileStats,
}

pub fn compile(graph: &Graph) -> Plan {
    let ops_before = graph.ops.len();
    let (ops, fused_rmsnorm, fused_swiglu) = fuse(&graph.ops);
    let ops_after = ops.len();

    let (slot_of, slot_len) = plan_memory(&graph.value_len, &ops, graph.input, graph.output);

    // Naive footprint = every materialized value gets its own buffer.
    let mut materialized = vec![false; graph.value_len.len()];
    materialized[graph.input] = true;
    for op in &ops {
        materialized[op.output()] = true;
    }
    let naive_bytes: usize = (0..graph.value_len.len())
        .filter(|&v| materialized[v])
        .map(|v| graph.value_len[v] * 4)
        .sum();
    let planned_bytes: usize = slot_len.iter().map(|&l| l * 4).sum();

    let stats = CompileStats {
        ops_before,
        ops_after,
        fused_rmsnorm,
        fused_swiglu,
        values: materialized.iter().filter(|&&m| m).count(),
        slots: slot_len.len(),
        naive_bytes,
        planned_bytes,
    };

    Plan {
        ops,
        value_len: graph.value_len.clone(),
        slot_of,
        slot_len,
        input: graph.input,
        output: graph.output,
        stats,
    }
}

/// Peephole fusion. Returns the rewritten op list and the fusion counts.
fn fuse(ops: &[Op]) -> (Vec<Op>, usize, usize) {
    // def[value] = index of the op that produces it.
    let mut def: HashMap<Value, usize> = HashMap::new();
    for (i, op) in ops.iter().enumerate() {
        def.insert(op.output(), i);
    }
    // consumer counts, so we only fuse a producer that has exactly one user.
    let mut consumers: HashMap<Value, usize> = HashMap::new();
    for op in ops {
        for v in op.inputs() {
            *consumers.entry(v).or_insert(0) += 1;
        }
    }

    let mut skip = vec![false; ops.len()];
    let mut rewrite: HashMap<usize, Op> = HashMap::new();
    let mut fused_rmsnorm = 0;
    let mut fused_swiglu = 0;

    for (i, op) in ops.iter().enumerate() {
        match op {
            // RmsNormRaw(x) -> MulVec(_, w)  ==>  RmsNorm(x, w)
            Op::MulVec { x, w, out } => {
                if let Some(&pi) = def.get(x) {
                    if consumers.get(x).copied() == Some(1) {
                        if let Op::RmsNormRaw { x: src, eps, .. } = ops[pi] {
                            skip[pi] = true;
                            rewrite.insert(
                                i,
                                Op::RmsNorm {
                                    x: src,
                                    w: *w,
                                    eps,
                                    out: *out,
                                },
                            );
                            fused_rmsnorm += 1;
                        }
                    }
                }
            }
            // Silu(g) -> Mul(_, up)  ==>  SwiGLU(g, up)
            Op::Mul { a, b, out } => {
                if let Some(&pi) = def.get(a) {
                    if consumers.get(a).copied() == Some(1) {
                        if let Op::Silu { x: g, .. } = ops[pi] {
                            skip[pi] = true;
                            rewrite.insert(
                                i,
                                Op::SwiGLU {
                                    gate: g,
                                    up: *b,
                                    out: *out,
                                },
                            );
                            fused_swiglu += 1;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let mut out = Vec::with_capacity(ops.len());
    for (i, op) in ops.iter().enumerate() {
        if skip[i] {
            continue;
        }
        out.push(rewrite.remove(&i).unwrap_or_else(|| op.clone()));
    }
    (out, fused_rmsnorm, fused_swiglu)
}

/// Linear-scan buffer allocation over the op schedule.
///
/// Output buffers are allocated *before* the op's inputs are freed, so an op's
/// output can never alias one of its still-live inputs - the runtime relies on
/// every value touched by an op living in a distinct slot.
fn plan_memory(
    value_len: &[usize],
    ops: &[Op],
    input: Value,
    output: Value,
) -> (Vec<usize>, Vec<usize>) {
    let n = value_len.len();

    // last_use[v] = highest op index that reads v. The graph output is pinned
    // (never freed) so the final logits survive to the caller.
    let mut last_use = vec![usize::MAX; n];
    for (i, op) in ops.iter().enumerate() {
        for v in op.inputs() {
            last_use[v] = if last_use[v] == usize::MAX { i } else { last_use[v].max(i) };
        }
    }
    last_use[output] = usize::MAX; // pinned

    let mut slot_of = vec![usize::MAX; n];
    let mut slot_len: Vec<usize> = Vec::new();
    let mut free: Vec<usize> = Vec::new();

    let alloc = |v: Value, slot_of: &mut [usize], slot_len: &mut Vec<usize>, free: &mut Vec<usize>| {
        let len = value_len[v];
        if let Some(s) = free.pop() {
            slot_len[s] = slot_len[s].max(len);
            slot_of[v] = s;
        } else {
            slot_of[v] = slot_len.len();
            slot_len.push(len);
        }
    };

    // The input value is live from the start.
    alloc(input, &mut slot_of, &mut slot_len, &mut free);

    for (i, op) in ops.iter().enumerate() {
        // Allocate the output first...
        alloc(op.output(), &mut slot_of, &mut slot_len, &mut free);
        // ...then release any inputs that die here (but never the pinned output).
        // Dedup first: an op may read the same value twice (e.g. Add{a:x, b:x}),
        // and freeing its slot twice would corrupt the free list into aliasing.
        let mut inputs = op.inputs();
        inputs.sort_unstable();
        inputs.dedup();
        for v in inputs {
            if last_use[v] == i && v != output && slot_of[v] != usize::MAX {
                free.push(slot_of[v]);
            }
        }
    }

    (slot_of, slot_len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Builder;

    #[test]
    fn fuses_rmsnorm_and_swiglu() {
        let mut b = Builder::new();
        let x = b.value(4);
        let t = b.value(4);
        let h = b.value(4);
        b.push(Op::RmsNormRaw {
            x,
            eps: 1e-6,
            out: t,
        });
        b.push(Op::MulVec {
            x: t,
            w: crate::graph::W::AttnNorm(0),
            out: h,
        });
        let g = b.finish(x, h);
        let (ops, rms, swiglu) = fuse(&g.ops);
        assert_eq!(rms, 1);
        assert_eq!(swiglu, 0);
        assert_eq!(ops.len(), 1);
        assert!(matches!(ops[0], Op::RmsNorm { .. }));
    }

    #[test]
    fn memory_planner_reuses_buffers() {
        // A long elementwise chain should collapse to a tiny number of slots.
        let mut b = Builder::new();
        let mut prev = b.value(8);
        let input = prev;
        for _ in 0..10 {
            let next = b.value(8);
            b.push(Op::Silu { x: prev, out: next });
            prev = next;
        }
        let g = b.finish(input, prev);
        let plan = compile(&g);
        // 11 values, but a linear chain needs at most 2 live at once.
        assert!(plan.slot_len.len() <= 2, "slots = {}", plan.slot_len.len());
        assert!(plan.stats.planned_bytes < plan.stats.naive_bytes);
    }

    /// Assert the runtime's core invariant: any two values whose live ranges
    /// overlap are placed in different slots (and so an op's output never aliases
    /// a live input).
    fn assert_no_coalive_aliasing(plan: &Plan) {
        let n = plan.value_len.len();
        let mut start = vec![isize::MAX; n];
        let mut end = vec![isize::MIN; n];
        let mut live = vec![false; n];
        start[plan.input] = -1;
        end[plan.input] = -1;
        live[plan.input] = true;
        for (i, op) in plan.ops.iter().enumerate() {
            let o = op.output();
            start[o] = i as isize;
            end[o] = end[o].max(i as isize);
            live[o] = true;
            for v in op.inputs() {
                end[v] = end[v].max(i as isize);
            }
        }
        end[plan.output] = plan.ops.len() as isize; // pinned to the end

        for u in 0..n {
            if !live[u] {
                continue;
            }
            for v in (u + 1)..n {
                if !live[v] {
                    continue;
                }
                let overlap = start[u] <= end[v] && start[v] <= end[u];
                if overlap {
                    assert_ne!(
                        plan.slot_of[u], plan.slot_of[v],
                        "co-live values {u} and {v} were assigned the same slot"
                    );
                }
            }
        }
    }

    #[test]
    fn planner_handles_repeated_operands() {
        // Each Add reads the same value twice. The old planner freed the repeated
        // operand's slot twice, corrupting the free list so two simultaneously
        // live values later collided on one buffer. This graph reproduces it.
        let mut b = Builder::new();
        let x = b.value(8);
        let y = b.value(8);
        let a = b.value(8);
        let c = b.value(8);
        let out = b.value(8);
        b.push(Op::Add { a: x, b: x, out: y });
        b.push(Op::Add { a: y, b: y, out: a });
        b.push(Op::Add { a: y, b: y, out: c });
        b.push(Op::Add { a, b: c, out });
        let g = b.finish(x, out);
        let plan = compile(&g);
        assert_no_coalive_aliasing(&plan);
    }
}
