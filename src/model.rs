//! The Qwen2 transformer: config, weight binding, KV-cached decode state, and the
//! imperative forward pass.
//!
//! This path is written for clarity and as the *reference* the graph compiler is
//! validated against (see `tests/parity.rs`). Both share [`crate::kernels`], so
//! the numerics are identical; the graph engine only changes how the ops are
//! scheduled and how their buffers are allocated.

use crate::gguf::Gguf;
use crate::graph::{Builder, Graph, Op, W};
use crate::kernels;
use crate::quant;
use crate::tensor::Tensor;

/// Architecture hyperparameters, read straight from GGUF metadata.
#[derive(Debug, Clone)]
pub struct Config {
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub vocab: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub ctx: usize,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Config, String> {
        let a = g.architecture().to_string();
        let key = |k: &str| format!("{a}.{k}");
        let need = |k: &str| -> Result<u64, String> {
            g.get_u64(&key(k)).ok_or(format!("missing metadata {a}.{k}"))
        };

        let n_embd = need("embedding_length")? as usize;
        let n_head = need("attention.head_count")? as usize;
        let n_kv = need("attention.head_count_kv")? as usize;
        let n_layer = need("block_count")? as usize;
        let n_ff = need("feed_forward_length")? as usize;
        let ctx = need("context_length")? as usize;
        let vocab = g
            .tensor_info("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .ok_or("cannot determine vocab size from token_embd.weight")? as usize;

        // Reject malformed metadata before it reaches a divide-by-zero (n_head),
        // a bad head grouping, or an overflowing allocation. Limits are generous
        // but finite so a hostile GGUF can't ask for terabytes of buffers.
        if n_head == 0 || n_embd == 0 || n_embd % n_head != 0 {
            return Err(format!("invalid n_embd/n_head ({n_embd}/{n_head})"));
        }
        if n_kv == 0 || n_kv > n_head || n_head % n_kv != 0 {
            return Err(format!("invalid n_kv ({n_kv}) for n_head {n_head}"));
        }
        for (name, v) in [("n_layer", n_layer), ("n_ff", n_ff), ("vocab", vocab), ("ctx", ctx)] {
            if v == 0 {
                return Err(format!("{name} must be > 0"));
            }
        }
        if n_embd > 1 << 20 || n_layer > 1 << 16 || ctx > 1 << 24 || vocab > 1 << 24 {
            return Err("model hyperparameters exceed sane limits".into());
        }

        Ok(Config {
            n_embd,
            n_layer,
            n_head,
            n_kv,
            head_dim: n_embd / n_head,
            n_ff,
            vocab,
            eps: g
                .get_f32(&key("attention.layer_norm_rms_epsilon"))
                .unwrap_or(1e-6),
            rope_theta: g.get_f32(&key("rope.freq_base")).unwrap_or(10000.0),
            ctx,
        })
    }
}

/// All weights for one transformer block. Big matrices stay as borrowed (possibly
/// quantized) `Tensor` views; the small norm/bias vectors are dequantized to f32
/// once at load time.
pub struct Layer<'a> {
    pub attn_norm: Vec<f32>,
    pub wq: Tensor<'a>,
    pub bq: Vec<f32>,
    pub wk: Tensor<'a>,
    pub bk: Vec<f32>,
    pub wv: Tensor<'a>,
    pub bv: Vec<f32>,
    pub wo: Tensor<'a>,
    pub ffn_norm: Vec<f32>,
    pub w_gate: Tensor<'a>,
    pub w_up: Tensor<'a>,
    pub w_down: Tensor<'a>,
}

pub struct Model<'a> {
    pub cfg: Config,
    pub token_embd: Tensor<'a>,
    pub output: Tensor<'a>,
    pub output_norm: Vec<f32>,
    pub layers: Vec<Layer<'a>>,
}

fn load_tensor<'a>(g: &'a Gguf, name: &str) -> Result<Tensor<'a>, String> {
    let info = g
        .tensor_info(name)
        .ok_or(format!("missing tensor {name}"))?;
    Tensor::from_gguf(g, info)
}

/// Load a 1-D tensor (norm gain or bias) fully into f32.
fn load_vec(g: &Gguf, name: &str) -> Result<Vec<f32>, String> {
    let t = load_tensor(g, name)?;
    let mut v = vec![0.0; t.n_elements()];
    quant::dequant_row(t.dtype, t.raw, &mut v);
    Ok(v)
}

impl<'a> Model<'a> {
    pub fn load(g: &'a Gguf) -> Result<Model<'a>, String> {
        let cfg = Config::from_gguf(g)?;
        let token_embd = load_tensor(g, "token_embd.weight")?;
        // `output.weight` is materialized in these files even when weights are tied;
        // fall back to the embedding table if a model ever omits it.
        let output = match g.tensor_info("output.weight") {
            Some(_) => load_tensor(g, "output.weight")?,
            None => token_embd.clone(),
        };
        let output_norm = load_vec(g, "output_norm.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            layers.push(Layer {
                attn_norm: load_vec(g, &p("attn_norm.weight"))?,
                wq: load_tensor(g, &p("attn_q.weight"))?,
                bq: load_vec(g, &p("attn_q.bias"))?,
                wk: load_tensor(g, &p("attn_k.weight"))?,
                bk: load_vec(g, &p("attn_k.bias"))?,
                wv: load_tensor(g, &p("attn_v.weight"))?,
                bv: load_vec(g, &p("attn_v.bias"))?,
                wo: load_tensor(g, &p("attn_output.weight"))?,
                ffn_norm: load_vec(g, &p("ffn_norm.weight"))?,
                w_gate: load_tensor(g, &p("ffn_gate.weight"))?,
                w_up: load_tensor(g, &p("ffn_up.weight"))?,
                w_down: load_tensor(g, &p("ffn_down.weight"))?,
            });
        }

        Ok(Model {
            cfg,
            token_embd,
            output,
            output_norm,
            layers,
        })
    }

    /// Run one decode step for `token` at sequence position `pos`, updating the KV
    /// cache in `st`, and return the logits over the vocabulary.
    pub fn forward<'s>(&self, st: &'s mut State, token: u32, pos: usize) -> &'s [f32] {
        let cfg = &self.cfg;
        let hd = cfg.head_dim;
        let kv_dim = cfg.n_kv * hd;
        let group = cfg.n_head / cfg.n_kv; // query heads per kv head
        let scale = 1.0 / (hd as f32).sqrt();

        kernels::embed(&self.token_embd, token as usize, &mut st.x);

        for l in 0..cfg.n_layer {
            let lw = &self.layers[l];

            // --- attention ---
            kernels::rmsnorm(&st.x, &lw.attn_norm, cfg.eps, &mut st.h);
            kernels::matmul(&lw.wq, &st.h, Some(&lw.bq), &mut st.q);
            kernels::matmul(&lw.wk, &st.h, Some(&lw.bk), &mut st.k);
            kernels::matmul(&lw.wv, &st.h, Some(&lw.bv), &mut st.v);
            kernels::rope(&mut st.q, cfg.n_head, hd, pos, cfg.rope_theta);
            kernels::rope(&mut st.k, cfg.n_kv, hd, pos, cfg.rope_theta);

            // Append this step's K/V to the cache.
            let base = pos * kv_dim;
            st.k_cache[l][base..base + kv_dim].copy_from_slice(&st.k);
            st.v_cache[l][base..base + kv_dim].copy_from_slice(&st.v);

            for h in 0..cfg.n_head {
                let kvh = h / group;
                let qoff = h * hd;
                // scores over all cached positions 0..=pos (causal)
                for t in 0..=pos {
                    let koff = t * kv_dim + kvh * hd;
                    let mut s = 0.0f32;
                    for d in 0..hd {
                        s += st.q[qoff + d] * st.k_cache[l][koff + d];
                    }
                    st.scores[t] = s * scale;
                }
                kernels::softmax(&mut st.scores[..=pos]);
                // weighted sum of V
                for d in 0..hd {
                    st.attn[qoff + d] = 0.0;
                }
                for t in 0..=pos {
                    let voff = t * kv_dim + kvh * hd;
                    let w = st.scores[t];
                    for d in 0..hd {
                        st.attn[qoff + d] += w * st.v_cache[l][voff + d];
                    }
                }
            }
            kernels::matmul(&lw.wo, &st.attn, None, &mut st.attn_proj);
            kernels::add_inplace(&mut st.x, &st.attn_proj);

            // --- feed-forward (SwiGLU) ---
            kernels::rmsnorm(&st.x, &lw.ffn_norm, cfg.eps, &mut st.h2);
            kernels::matmul(&lw.w_gate, &st.h2, None, &mut st.gate);
            kernels::matmul(&lw.w_up, &st.h2, None, &mut st.up);
            kernels::swiglu(&st.gate, &st.up, &mut st.act);
            kernels::matmul(&lw.w_down, &st.act, None, &mut st.down);
            kernels::add_inplace(&mut st.x, &st.down);
        }

        kernels::rmsnorm(&st.x, &self.output_norm, cfg.eps, &mut st.h);
        kernels::matmul(&self.output, &st.h, None, &mut st.logits);
        &st.logits
    }

    /// Resolve a symbolic weight reference to its matrix tensor.
    pub fn wtensor(&self, w: W) -> &Tensor<'a> {
        match w {
            W::Output => &self.output,
            W::Wq(l) => &self.layers[l].wq,
            W::Wk(l) => &self.layers[l].wk,
            W::Wv(l) => &self.layers[l].wv,
            W::Wo(l) => &self.layers[l].wo,
            W::Gate(l) => &self.layers[l].w_gate,
            W::Up(l) => &self.layers[l].w_up,
            W::Down(l) => &self.layers[l].w_down,
            other => panic!("{other:?} is not a matrix weight"),
        }
    }

    /// Resolve a symbolic weight reference to its 1-D vector (norm gain or bias).
    pub fn wvec(&self, w: W) -> &[f32] {
        match w {
            W::OutputNorm => &self.output_norm,
            W::AttnNorm(l) => &self.layers[l].attn_norm,
            W::FfnNorm(l) => &self.layers[l].ffn_norm,
            W::Bq(l) => &self.layers[l].bq,
            W::Bk(l) => &self.layers[l].bk,
            W::Bv(l) => &self.layers[l].bv,
            other => panic!("{other:?} is not a vector weight"),
        }
    }

    /// Lower one full forward pass to a graph. RMSNorm and SwiGLU are emitted in
    /// their *unfused* primitive form so the compiler's fusion pass has real work
    /// to do; the result is numerically identical either way.
    pub fn build_graph(&self) -> Graph {
        let cfg = &self.cfg;
        let hd = cfg.head_dim;
        let mut b = Builder::new();

        let input = b.value(cfg.n_embd);
        let mut resid = input;

        for l in 0..cfg.n_layer {
            // attention RMSNorm, emitted as normalize-then-scale
            let t = b.value(cfg.n_embd);
            b.push(Op::RmsNormRaw { x: resid, eps: cfg.eps, out: t });
            let h = b.value(cfg.n_embd);
            b.push(Op::MulVec { x: t, w: W::AttnNorm(l), out: h });

            let q = b.value(cfg.n_head * hd);
            b.push(Op::MatMul { w: W::Wq(l), bias: Some(W::Bq(l)), x: h, out: q });
            let k = b.value(cfg.n_kv * hd);
            b.push(Op::MatMul { w: W::Wk(l), bias: Some(W::Bk(l)), x: h, out: k });
            let v = b.value(cfg.n_kv * hd);
            b.push(Op::MatMul { w: W::Wv(l), bias: Some(W::Bv(l)), x: h, out: v });

            let qr = b.value(cfg.n_head * hd);
            b.push(Op::Rope { x: q, n_heads: cfg.n_head, head_dim: hd, theta: cfg.rope_theta, out: qr });
            let kr = b.value(cfg.n_kv * hd);
            b.push(Op::Rope { x: k, n_heads: cfg.n_kv, head_dim: hd, theta: cfg.rope_theta, out: kr });

            let a = b.value(cfg.n_head * hd);
            b.push(Op::Attention {
                q: qr,
                k: kr,
                v,
                layer: l,
                n_head: cfg.n_head,
                n_kv: cfg.n_kv,
                head_dim: hd,
                out: a,
            });
            let ap = b.value(cfg.n_embd);
            b.push(Op::MatMul { w: W::Wo(l), bias: None, x: a, out: ap });
            let r1 = b.value(cfg.n_embd);
            b.push(Op::Add { a: resid, b: ap, out: r1 });

            // feed-forward RMSNorm, again normalize-then-scale
            let t2 = b.value(cfg.n_embd);
            b.push(Op::RmsNormRaw { x: r1, eps: cfg.eps, out: t2 });
            let h2 = b.value(cfg.n_embd);
            b.push(Op::MulVec { x: t2, w: W::FfnNorm(l), out: h2 });

            let gate = b.value(cfg.n_ff);
            b.push(Op::MatMul { w: W::Gate(l), bias: None, x: h2, out: gate });
            let up = b.value(cfg.n_ff);
            b.push(Op::MatMul { w: W::Up(l), bias: None, x: h2, out: up });

            // SwiGLU, emitted as silu-then-multiply
            let s = b.value(cfg.n_ff);
            b.push(Op::Silu { x: gate, out: s });
            let sg = b.value(cfg.n_ff);
            b.push(Op::Mul { a: s, b: up, out: sg });

            let dn = b.value(cfg.n_embd);
            b.push(Op::MatMul { w: W::Down(l), bias: None, x: sg, out: dn });
            let r2 = b.value(cfg.n_embd);
            b.push(Op::Add { a: r1, b: dn, out: r2 });
            resid = r2;
        }

        let tf = b.value(cfg.n_embd);
        b.push(Op::RmsNormRaw { x: resid, eps: cfg.eps, out: tf });
        let hf = b.value(cfg.n_embd);
        b.push(Op::MulVec { x: tf, w: W::OutputNorm, out: hf });
        let logits = b.value(cfg.vocab);
        b.push(Op::MatMul { w: W::Output, bias: None, x: hf, out: logits });

        b.finish(input, logits)
    }
}

/// Per-generation scratch buffers and KV cache, sized to a fixed capacity so the
/// hot loop never allocates.
pub struct State {
    pub x: Vec<f32>,
    h: Vec<f32>,
    h2: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    attn_proj: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    act: Vec<f32>,
    down: Vec<f32>,
    scores: Vec<f32>,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    pub logits: Vec<f32>,
}

impl State {
    pub fn new(cfg: &Config, capacity: usize) -> State {
        let kv_dim = cfg.n_kv * cfg.head_dim;
        State {
            x: vec![0.0; cfg.n_embd],
            h: vec![0.0; cfg.n_embd],
            h2: vec![0.0; cfg.n_embd],
            q: vec![0.0; cfg.n_head * cfg.head_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            attn: vec![0.0; cfg.n_head * cfg.head_dim],
            attn_proj: vec![0.0; cfg.n_embd],
            gate: vec![0.0; cfg.n_ff],
            up: vec![0.0; cfg.n_ff],
            act: vec![0.0; cfg.n_ff],
            down: vec![0.0; cfg.n_embd],
            scores: vec![0.0; capacity],
            k_cache: (0..cfg.n_layer).map(|_| vec![0.0; capacity * kv_dim]).collect(),
            v_cache: (0..cfg.n_layer).map(|_| vec![0.0; capacity * kv_dim]).collect(),
            logits: vec![0.0; cfg.vocab],
        }
    }

    /// Maximum number of sequence positions this state can hold.
    pub fn capacity(&self) -> usize {
        self.scores.len()
    }
}
