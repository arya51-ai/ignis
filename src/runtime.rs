//! Executes a compiled [`Plan`]: walks the scheduled ops, reading and writing the
//! shared buffer arena the memory planner laid out, dispatching the actual math to
//! [`crate::kernels`].
//!
//! The planner guarantees every value an op touches lives in a distinct slot, so
//! [`disjoint_mut`] can hand out several `&mut [f32]` into the arena at once
//! without aliasing - the one place this crate reaches for `unsafe`, justified by
//! that invariant (and checked with `debug_assert` in debug builds).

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
                let mut it = disjoint_mut(&mut self.arena, &[self.slot_of[out], self.slot_of[x]]);
                let o = it.next().unwrap();
                let xs = it.next().unwrap();
                kernels::matmul(wt, &xs[..lx], bv, &mut o[..lo]);
            }
            Op::RmsNorm { x, w, eps, out } => {
                let wv = model.wvec(w);
                let (lx, lo) = (self.value_len[x], self.value_len[out]);
                let mut it = disjoint_mut(&mut self.arena, &[self.slot_of[out], self.slot_of[x]]);
                let o = it.next().unwrap();
                let xs = it.next().unwrap();
                kernels::rmsnorm(&xs[..lx], wv, eps, &mut o[..lo]);
            }
            Op::RmsNormRaw { x, eps, out } => {
                let (lx, lo) = (self.value_len[x], self.value_len[out]);
                let mut it = disjoint_mut(&mut self.arena, &[self.slot_of[out], self.slot_of[x]]);
                let o = it.next().unwrap();
                let xs = it.next().unwrap();
                let mut ss = 0.0f32;
                for &val in &xs[..lx] {
                    ss += val * val;
                }
                let sc = 1.0 / (ss / lx as f32 + eps).sqrt();
                for i in 0..lo {
                    o[i] = xs[i] * sc;
                }
            }
            Op::MulVec { x, w, out } => {
                let wv = model.wvec(w);
                let lo = self.value_len[out];
                let mut it = disjoint_mut(&mut self.arena, &[self.slot_of[out], self.slot_of[x]]);
                let o = it.next().unwrap();
                let xs = it.next().unwrap();
                for i in 0..lo {
                    o[i] = xs[i] * wv[i];
                }
            }
            Op::Silu { x, out } => {
                let lo = self.value_len[out];
                let mut it = disjoint_mut(&mut self.arena, &[self.slot_of[out], self.slot_of[x]]);
                let o = it.next().unwrap();
                let xs = it.next().unwrap();
                for i in 0..lo {
                    let s = xs[i];
                    o[i] = s / (1.0 + (-s).exp());
                }
            }
            Op::Mul { a, b, out } => {
                let lo = self.value_len[out];
                let mut it = disjoint_mut(
                    &mut self.arena,
                    &[self.slot_of[out], self.slot_of[a], self.slot_of[b]],
                );
                let o = it.next().unwrap();
                let av = it.next().unwrap();
                let bv = it.next().unwrap();
                for i in 0..lo {
                    o[i] = av[i] * bv[i];
                }
            }
            Op::SwiGLU { gate, up, out } => {
                // Slot buffers can be larger than the value (the planner sizes a
                // reused slot to its biggest occupant), so truncate to value_len.
                let lo = self.value_len[out];
                let mut it = disjoint_mut(
                    &mut self.arena,
                    &[self.slot_of[out], self.slot_of[gate], self.slot_of[up]],
                );
                let o = it.next().unwrap();
                let g = it.next().unwrap();
                let u = it.next().unwrap();
                kernels::swiglu(&g[..lo], &u[..lo], &mut o[..lo]);
            }
            Op::Add { a, b, out } => {
                let lo = self.value_len[out];
                let mut it = disjoint_mut(
                    &mut self.arena,
                    &[self.slot_of[out], self.slot_of[a], self.slot_of[b]],
                );
                let o = it.next().unwrap();
                let av = it.next().unwrap();
                let bv = it.next().unwrap();
                for i in 0..lo {
                    o[i] = av[i] + bv[i];
                }
            }
            Op::Rope { x, n_heads, head_dim, theta, out } => {
                let lx = self.value_len[x];
                let mut it = disjoint_mut(&mut self.arena, &[self.slot_of[out], self.slot_of[x]]);
                let o = it.next().unwrap();
                let xs = it.next().unwrap();
                o[..lx].copy_from_slice(&xs[..lx]);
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
                let mut it = disjoint_mut(
                    &mut self.arena,
                    &[self.slot_of[out], self.slot_of[q], self.slot_of[k], self.slot_of[v]],
                );
                let outb = it.next().unwrap();
                let qb = it.next().unwrap();
                let kb = it.next().unwrap();
                let vb = it.next().unwrap();
                let qv = &qb[..lq];
                let outv = &mut outb[..lo];

                let kc = &mut self.k_cache[layer];
                let vc = &mut self.v_cache[layer];
                let base = pos * kv_dim;
                kc[base..base + kv_dim].copy_from_slice(&kb[..lk]);
                vc[base..base + kv_dim].copy_from_slice(&vb[..lv]);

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

/// Borrow several arena slots mutably at once. Sound because the caller only ever
/// passes pairwise-distinct slot indices (the memory planner's invariant).
fn disjoint_mut<'x>(
    arena: &'x mut [Vec<f32>],
    slots: &[usize],
) -> impl Iterator<Item = &'x mut [f32]> {
    #[cfg(debug_assertions)]
    for i in 0..slots.len() {
        for j in i + 1..slots.len() {
            debug_assert_ne!(slots[i], slots[j], "memory planner produced aliasing slots");
        }
    }
    let base = arena.as_mut_ptr();
    let collected: Vec<&'x mut [f32]> = slots
        .iter()
        .map(|&s| unsafe { (*base.add(s)).as_mut_slice() })
        .collect();
    collected.into_iter()
}
