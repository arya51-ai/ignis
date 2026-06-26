//! The tensor compute graph - Ignis's intermediate representation.
//!
//! A forward pass is lowered to a flat list of [`Op`]s in SSA form: every op
//! writes a fresh value id, and values are immutable once written. That property
//! is what makes the two compiler passes simple and safe - fusion is local
//! pattern rewriting, and memory planning is a single liveness scan (see
//! [`crate::compiler`]).
//!
//! Weights are referenced symbolically through [`W`] (a layer index + a role)
//! rather than by pointer, so the graph carries no lifetimes and can be built,
//! fused, and planned without touching the model's memory. The runtime resolves
//! a `W` back to a concrete tensor at execution time.

/// A symbolic reference to a model weight: which block, and which role.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum W {
    Output,
    OutputNorm,
    AttnNorm(usize),
    Wq(usize),
    Bq(usize),
    Wk(usize),
    Bk(usize),
    Wv(usize),
    Bv(usize),
    Wo(usize),
    FfnNorm(usize),
    Gate(usize),
    Up(usize),
    Down(usize),
}

/// A value id - an index into the graph's value table (one logical buffer).
pub type Value = usize;

#[derive(Debug, Clone)]
pub enum Op {
    /// `out = W*x (+ bias)`.
    MatMul {
        w: W,
        bias: Option<W>,
        x: Value,
        out: Value,
    },
    /// Normalize only: `out = x / sqrt(mean(x^2) + eps)` (no learned gain).
    RmsNormRaw { x: Value, eps: f32, out: Value },
    /// Elementwise multiply a value by a weight vector: `out = x * w`.
    MulVec { x: Value, w: W, out: Value },
    /// Fused RMSNorm + gain: `out = x / sqrt(mean(x^2)+eps) * w`.
    RmsNorm { x: Value, w: W, eps: f32, out: Value },
    /// `out = silu(x)`.
    Silu { x: Value, out: Value },
    /// Elementwise `out = a * b`.
    Mul { a: Value, b: Value, out: Value },
    /// Fused SwiGLU: `out = silu(gate) * up`.
    SwiGLU { gate: Value, up: Value, out: Value },
    /// Elementwise `out = a + b` (the residual add).
    Add { a: Value, b: Value, out: Value },
    /// Rotary embedding applied to `x` at the current position: `out = rope(x)`.
    Rope {
        x: Value,
        n_heads: usize,
        head_dim: usize,
        theta: f32,
        out: Value,
    },
    /// Causal GQA attention with KV cache. Appends `k`,`v` at the current
    /// position, then attends `q` over all cached positions.
    Attention {
        q: Value,
        k: Value,
        v: Value,
        layer: usize,
        n_head: usize,
        n_kv: usize,
        head_dim: usize,
        out: Value,
    },
}

impl Op {
    /// The value this op writes.
    pub fn output(&self) -> Value {
        match *self {
            Op::MatMul { out, .. }
            | Op::RmsNormRaw { out, .. }
            | Op::MulVec { out, .. }
            | Op::RmsNorm { out, .. }
            | Op::Silu { out, .. }
            | Op::Mul { out, .. }
            | Op::SwiGLU { out, .. }
            | Op::Add { out, .. }
            | Op::Rope { out, .. }
            | Op::Attention { out, .. } => out,
        }
    }

    /// The values this op reads.
    pub fn inputs(&self) -> Vec<Value> {
        match *self {
            Op::MatMul { x, .. } => vec![x],
            Op::RmsNormRaw { x, .. } => vec![x],
            Op::MulVec { x, .. } => vec![x],
            Op::RmsNorm { x, .. } => vec![x],
            Op::Silu { x, .. } => vec![x],
            Op::Mul { a, b, .. } => vec![a, b],
            Op::SwiGLU { gate, up, .. } => vec![gate, up],
            Op::Add { a, b, .. } => vec![a, b],
            Op::Rope { x, .. } => vec![x],
            Op::Attention { q, k, v, .. } => vec![q, k, v],
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Op::MatMul { .. } => "matmul",
            Op::RmsNormRaw { .. } => "rmsnorm_raw",
            Op::MulVec { .. } => "mulvec",
            Op::RmsNorm { .. } => "rmsnorm",
            Op::Silu { .. } => "silu",
            Op::Mul { .. } => "mul",
            Op::SwiGLU { .. } => "swiglu",
            Op::Add { .. } => "add",
            Op::Rope { .. } => "rope",
            Op::Attention { .. } => "attention",
        }
    }
}

/// A complete compute graph: value lengths, the op list, and the input/output ids.
#[derive(Debug, Clone)]
pub struct Graph {
    pub value_len: Vec<usize>,
    pub ops: Vec<Op>,
    pub input: Value,
    pub output: Value,
}

/// Incremental graph construction helper.
pub struct Builder {
    value_len: Vec<usize>,
    ops: Vec<Op>,
}

impl Builder {
    pub fn new() -> Self {
        Builder {
            value_len: Vec::new(),
            ops: Vec::new(),
        }
    }

    /// Allocate a fresh value of the given length.
    pub fn value(&mut self, len: usize) -> Value {
        self.value_len.push(len);
        self.value_len.len() - 1
    }

    pub fn push(&mut self, op: Op) {
        self.ops.push(op);
    }

    pub fn finish(self, input: Value, output: Value) -> Graph {
        Graph {
            value_len: self.value_len,
            ops: self.ops,
            input,
            output,
        }
    }
}

impl Default for Builder {
    fn default() -> Self {
        Self::new()
    }
}
