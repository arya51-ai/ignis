//! Executes a compiled [`Plan`]: walks the scheduled ops, reading and writing the
//! shared buffer arena the memory planner laid out, dispatching the actual math to
//! [`crate::kernels`].
//!
//! The planner guarantees an op's output slot is distinct from each of its input
//! slots, so [`out_and_ins`] can hand out one `&mut` output slice alongside several
//! `&` input slices into the same arena without aliasing. Input slots *may* coincide
//! with each other (an op reading the same value twice); that stays sound because
//! the inputs are borrowed immutably. This is the one place the crate uses `unsafe`,
//! justified by that planner invariant and checked with `debug_assert`.

use crate::compiler::Plan;
use crate::graph::Op;
use crate::kernels;
use crate::model::Model;

pub struct GraphRuntime<'a> {
    model: &'a Model<'a>,
    ops: Vec<Op>,
    value_len: Vec<usize>,
    slot_of: Vec<usize>,
    input: usize,
    output: usize,
    arena: Vec<Vec<f32>>,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    scores: Vec<f32>,
    capacity: usize,
}

impl<'a> GraphRuntime<'a> {
    pub fn new(model: &'a Model<'a>, plan: &Plan, capacity: usize) -> Self {
        let kv_dim = model.cfg.n_kv * model.cfg.head_dim;
        GraphRuntime {
            model,
            ops: plan.ops.clone(),
            value_len: plan.value_len.clone(),
            slot_of: plan.slot_of.clone(),
            input: plan.input,
            output: plan.output,
            arena: plan.slot_len.iter().map(|&l| vec![0.0; l]).collect(),
            k_cache: (0..model.cfg.n_layer).map(|_| vec![0.0; capacity * kv_dim]).collect(),
            v_cache: (0..model.cfg.n_layer).map(|_| vec![0.0; capacity * kv_dim]).collect(),
            scores: vec![0.0; capacity],
            capacity,
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// One decode step for `token` at position `pos`; returns the logits.
    pub fn forward(&mut self, token: u32, pos: usize) -> &[f32] {
        let model = self.model;
        let in_slot = self.slot_of[self.input];
        let n_embd = model.cfg.n_embd;
        kernels::embed(&model.token_embd, token as usize, &mut self.arena[in_slot][..n_embd]);

        for i in 0..self.ops.len() {
            let op = self.ops[i].clone();
            self.exec(model, &op, pos);
        }

        let out_slot = self.slot_of[self.output];
        &self.arena[out_slot][..self.value_len[self.output]]
    }

    fn exec(&mut self, model: &Model, op: &Op, pos: usize) {
        match *op {
            Op::MatMul { w, bias, x, out } => {
                let wt = model.wtensor(w);
                let bv = bias.map(|b| model.wvec(b));
                let (lx, lo) = (self.value_len[x], self.value_len[out]);
                let (o, ins) = out_and_ins(&mut self.arena, self.slot_of[out], &[self.slot_of[x]]);
                kernels::matmul(wt, &ins[0][..lx], bv, &mut o[..lo]);
            }
            Op::RmsNorm { x, w, eps, out } => {
                let wv = model.wvec(w);
                let (lx, lo) = (self.value_len[x], self.value_len[out]);
                let (o, ins) = out_and_ins(&mut self.arena, self.slot_of[out], &[self.slot_of[x]]);
                kernels::rmsnorm(&ins[0][..lx], wv, eps, &mut o[..lo]);
            }
            Op::RmsNormRaw { x, eps, out } => {
                let (lx, lo) = (self.value_len[x], self.value_len[out]);
                let (o, ins) = out_and_ins(&mut self.arena, self.slot_of[out], &[self.slot_of[x]]);
                let xs = ins[0];
                let mut ss = 0.0f32;
                for &v in &xs[..lx] {
                    ss += v * v;
                }
                let sc = 1.0 / (ss / lx as f32 + eps).sqrt();
                for i in 0..lo {
                    o[i] = xs[i] * sc;
                }
            }
            Op::MulVec { x, w, out } => {
                let wv = model.wvec(w);
                let lo = self.value_len[out];
                let (o, ins) = out_and_ins(&mut self.arena, self.slot_of[out], &[self.slot_of[x]]);
                let xs = ins[0];
                for i in 0..lo {
                    o[i] = xs[i] * wv[i];
                }
            }
            Op::Silu { x, out } => {
                let lo = self.value_len[out];
                let (o, ins) = out_and_ins(&mut self.arena, self.slot_of[out], &[self.slot_of[x]]);
                let xs = ins[0];
                for i in 0..lo {
                    let s = xs[i];
                    o[i] = s / (1.0 + (-s).exp());
                }
            }
            Op::Mul { a, b, out } => {
                let lo = self.value_len[out];
                let (o, ins) = out_and_ins(
                    &mut self.arena,
                    self.slot_of[out],
                    &[self.slot_of[a], self.slot_of[b]],
                );
                for i in 0..lo {
                    o[i] = ins[0][i] * ins[1][i];
                }
            }
            Op::SwiGLU { gate, up, out } => {
                let lo = self.value_len[out];
                let (o, ins) = out_and_ins(
                    &mut self.arena,
                    self.slot_of[out],
                    &[self.slot_of[gate], self.slot_of[up]],
                );
                kernels::swiglu(&ins[0][..lo], &ins[1][..lo], &mut o[..lo]);
            }
            Op::Add { a, b, out } => {
                let lo = self.value_len[out];
                let (o, ins) = out_and_ins(
                    &mut self.arena,
                    self.slot_of[out],
                    &[self.slot_of[a], self.slot_of[b]],
                );
                for i in 0..lo {
                    o[i] = ins[0][i] + ins[1][i];
                }
            }
            Op::Rope { x, n_heads, head_dim, theta, out } => {
                let lx = self.value_len[x];
                let (o, ins) = out_and_ins(&mut self.arena, self.slot_of[out], &[self.slot_of[x]]);
                o[..lx].copy_from_slice(&ins[0][..lx]);
                kernels::rope(&mut o[..lx], n_heads, head_dim, pos, theta);
            }
            Op::Attention { q, k, v, layer, n_head, n_kv, head_dim, out } => {
                let hd = head_dim;
                let kv_dim = n_kv * hd;
                let group = n_head / n_kv;
                let scale = 1.0 / (hd as f32).sqrt();
                let (lq, lk, lv, lo) = (
                    self.value_len[q],
                    self.value_len[k],
                    self.value_len[v],
                    self.value_len[out],
                );
                let (outb, ins) = out_and_ins(
                    &mut self.arena,
                    self.slot_of[out],
                    &[self.slot_of[q], self.slot_of[k], self.slot_of[v]],
                );
                let qv = &ins[0][..lq];
                let kvec = &ins[1][..lk];
                let vvec = &ins[2][..lv];
                let outv = &mut outb[..lo];

                let kc = &mut self.k_cache[layer];
                let vc = &mut self.v_cache[layer];
                let base = pos * kv_dim;
                kc[base..base + kv_dim].copy_from_slice(kvec);
                vc[base..base + kv_dim].copy_from_slice(vvec);

                let scores = &mut self.scores;
                for h in 0..n_head {
                    let kvh = h / group;
                    let qoff = h * hd;
                    for t in 0..=pos {
                        let koff = t * kv_dim + kvh * hd;
                        let mut s = 0.0f32;
                        for d in 0..hd {
                            s += qv[qoff + d] * kc[koff + d];
                        }
                        scores[t] = s * scale;
                    }
                    kernels::softmax(&mut scores[..=pos]);
                    for d in 0..hd {
                        outv[qoff + d] = 0.0;
                    }
                    for t in 0..=pos {
                        let voff = t * kv_dim + kvh * hd;
                        let w = scores[t];
                        for d in 0..hd {
                            outv[qoff + d] += w * vc[voff + d];
                        }
                    }
                }
            }
        }
    }
}

/// Borrow one output arena slot mutably plus several input slots immutably.
///
/// Sound because the memory planner guarantees `out` differs from every entry in
/// `ins` (an op never writes a slot it is reading), so the `&mut` output never
/// overlaps the `&` inputs. The input slices may alias each other, which is fine
/// since they are immutable.
fn out_and_ins<'x>(
    arena: &'x mut [Vec<f32>],
    out: usize,
    ins: &[usize],
) -> (&'x mut [f32], Vec<&'x [f32]>) {
    debug_assert!(
        !ins.contains(&out),
        "memory planner produced an output slot that aliases an input slot"
    );
    let base = arena.as_mut_ptr();
    // SAFETY: `out` is distinct from every index in `ins`, so the mutable borrow of
    // slot `out` does not overlap any of the shared borrows; the shared borrows may
    // overlap each other, which is permitted.
    unsafe {
        let o = (*base.add(out)).as_mut_slice();
        let is = ins.iter().map(|&s| (*base.add(s)).as_slice()).collect();
        (o, is)
    }
}
