//! The numeric primitives the transformer is built from: matmul, RMSNorm, RoPE,
//! softmax, SwiGLU. These are the leaves the graph runtime dispatches to, and the
//! imperative reference path calls them directly too, so both engines share one
//! source of truth for the math.

use crate::quant;
use crate::tensor::Tensor;
use std::sync::OnceLock;

fn num_threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    })
}

/// `y = W*x (+ bias)`, where `w` has `w.rows()` output rows each `w.ne0()` long.
///
/// Output rows are split across threads - every row is an independent dot product,
/// so this is embarrassingly parallel with no synchronization on the hot path.
pub fn matmul(w: &Tensor, x: &[f32], bias: Option<&[f32]>, y: &mut [f32]) {
    let rows = w.rows();
    // Real asserts (not debug-only): the dot kernels index `x` up to the weight's
    // row length via unsafe NEON, so a shape mismatch from a malformed model must
    // fault cleanly here rather than read out of bounds in release builds. The cost
    // is two comparisons against thousands of flops per call.
    assert_eq!(x.len(), w.ne0(), "matmul input width != weight row length");
    assert_eq!(y.len(), rows, "matmul output length != weight row count");

    let nthreads = num_threads();
    // Tiny projections aren't worth the thread-spawn overhead; everything bigger
    // wins from splitting the output rows across cores.
    if nthreads == 1 || rows < 64 {
        for (o, yo) in y.iter_mut().enumerate() {
            let mut s = quant::dot(w.dtype, w.row_bytes(o), x);
            if let Some(b) = bias {
                s += b[o];
            }
            *yo = s;
        }
        return;
    }

    let chunk = rows.div_ceil(nthreads);
    std::thread::scope(|scope| {
        for (ci, ychunk) in y.chunks_mut(chunk).enumerate() {
            let row0 = ci * chunk;
            scope.spawn(move || {
                for (i, yo) in ychunk.iter_mut().enumerate() {
                    let o = row0 + i;
                    let mut s = quant::dot(w.dtype, w.row_bytes(o), x);
                    if let Some(b) = bias {
                        s += b[o];
                    }
                    *yo = s;
                }
            });
        }
    });
}

/// Look up token `id`'s embedding row out of the (possibly quantized) embedding
/// table, dequantized into `out`.
pub fn embed(table: &Tensor, id: usize, out: &mut [f32]) {
    quant::dequant_row(table.dtype, table.row_bytes(id), out);
}

/// RMSNorm with the learned per-channel gain folded in:
/// `out = x / sqrt(mean(x^2) + eps) * weight`.
pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let scale = 1.0 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * scale * weight[i];
    }
}

/// Rotary position embedding, NeoX / "rotate-halves" convention (what HF Qwen2
/// uses): the first and second halves of each head form the rotated pairs.
pub fn rope(v: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    let half = head_dim / 2;
    // Precompute the per-pair angle once; it's shared across all heads.
    for j in 0..half {
        let freq = 1.0 / theta.powf((2 * j) as f32 / head_dim as f32);
        let angle = pos as f32 * freq;
        let (s, c) = angle.sin_cos();
        for h in 0..n_heads {
            let base = h * head_dim;
            let x0 = v[base + j];
            let x1 = v[base + j + half];
            v[base + j] = x0 * c - x1 * s;
            v[base + j + half] = x1 * c + x0 * s;
        }
    }
}

/// In-place numerically-stable softmax over `x`.
pub fn softmax(x: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// SwiGLU feed-forward activation: `out = silu(gate) * up`, fused elementwise.
pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for i in 0..out.len() {
        out[i] = silu(gate[i]) * up[i];
    }
}

/// `a += b`, the residual add.
pub fn add_inplace(a: &mut [f32], b: &[f32]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_sums_to_one() {
        let mut v = vec![1.0, 2.0, 3.0, -1.0];
        softmax(&mut v);
        let s: f32 = v.iter().sum();
        assert!((s - 1.0).abs() < 1e-6);
        assert!(v[2] > v[1] && v[1] > v[0]);
    }

    #[test]
    fn rmsnorm_unit_scale() {
        let x = vec![3.0f32, 4.0, 0.0, 0.0];
        let w = vec![1.0f32; 4];
        let mut out = vec![0.0; 4];
        rmsnorm(&x, &w, 0.0, &mut out);
        // rms = sqrt((9+16)/4) = 2.5 -> out = x/2.5
        assert!((out[0] - 1.2).abs() < 1e-5);
        assert!((out[1] - 1.6).abs() < 1e-5);
    }

    #[test]
    fn rope_preserves_norm() {
        // Rotation is orthogonal, so each head's L2 norm is invariant.
        let mut v = vec![0.5f32, -1.0, 2.0, 0.3];
        let before: f32 = v.iter().map(|x| x * x).sum();
        rope(&mut v, 1, 4, 7, 10000.0);
        let after: f32 = v.iter().map(|x| x * x).sum();
        assert!((before - after).abs() < 1e-4);
    }
}
