//! Dequantization and fused dot products for the four formats Ignis computes on.
//!
//! The matmul hot path never materializes a dequantized weight matrix. Instead
//! [`dot`] walks one weight row block-by-block, reconstructing 32 weights at a
//! time straight into the accumulation - the standard ggml trick that keeps the
//! working set in cache. The f32 row reducer is a hand-written NEON kernel on
//! Apple Silicon; the quantized reducers are tight loops the autovectorizer turns
//! into NEON/AVX under `-C target-cpu=native`.

use crate::f16::f16_to_f32;
use crate::tensor::DType;

/// `sum_i W[i] * x[i]` for one weight row stored in `dtype`, against activations `x`.
#[inline]
pub fn dot(dtype: DType, w_row: &[u8], x: &[f32]) -> f32 {
    match dtype {
        DType::F32 => dot_f32(w_row, x),
        DType::F16 => dot_f16(w_row, x),
        DType::Q8_0 => dot_q8_0(w_row, x),
        DType::Q4_0 => dot_q4_0(w_row, x),
    }
}

#[inline]
fn dot_f32(w: &[u8], x: &[f32]) -> f32 {
    let n = x.len();
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: `w` holds exactly `n * 4` bytes; `vld1q_f32` is an unaligned-safe
        // NEON load, so the cast-and-load is sound even though `w` is only 1-aligned.
        unsafe {
            return dot_f32_neon(w.as_ptr() as *const f32, x.as_ptr(), n);
        }
    }
    #[allow(unreachable_code)]
    {
        let mut s = 0.0f32;
        for (i, c) in w.chunks_exact(4).enumerate() {
            s += f32::from_le_bytes(c.try_into().unwrap()) * x[i];
        }
        s
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_f32_neon(w: *const f32, x: *const f32, n: usize) -> f32 {
    use std::arch::aarch64::*;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 8 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(w.add(i)), vld1q_f32(x.add(i)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(w.add(i + 4)), vld1q_f32(x.add(i + 4)));
        i += 8;
    }
    let mut s = vaddvq_f32(vaddq_f32(acc0, acc1));
    while i < n {
        s += *w.add(i) * *x.add(i);
        i += 1;
    }
    s
}

#[inline]
fn dot_f16(w: &[u8], x: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for (i, c) in w.chunks_exact(2).enumerate() {
        s += f16_to_f32(u16::from_le_bytes([c[0], c[1]])) * x[i];
    }
    s
}

/// Q8_0: blocks of 32 = one f16 scale `d` then 32 int8 quants. `w[i] = d * q[i]`.
#[inline]
fn dot_q8_0(w: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: `w` is `(x.len()/32) * 34` bytes; the kernel reads exactly that.
        unsafe {
            return dot_q8_0_neon(w, x);
        }
    }
    #[allow(unreachable_code)]
    dot_q8_0_scalar(w, x)
}

fn dot_q8_0_scalar(w: &[u8], x: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for (b, block) in w.chunks_exact(34).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let base = b * 32;
        let mut acc = 0.0f32;
        for j in 0..32 {
            acc += (block[2 + j] as i8 as f32) * x[base + j];
        }
        s += d * acc;
    }
    s
}

/// NEON Q8_0 dot: per 32-element block, widen the int8 quants int8->int16->int32->f32
/// and FMA against the activations, scaling by the block's f16 `d` at the end.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_q8_0_neon(w: &[u8], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let nblocks = x.len() / 32;
    let wptr = w.as_ptr();
    let xptr = x.as_ptr();
    let mut total = 0.0f32;
    for b in 0..nblocks {
        let block = wptr.add(b * 34);
        let d = f16_to_f32(u16::from_le_bytes([*block, *block.add(1)]));
        let qs = block.add(2) as *const i8;
        let xb = xptr.add(b * 32);

        let q_lo = vld1q_s8(qs); // quants 0..16
        let q_hi = vld1q_s8(qs.add(16)); // quants 16..32
        let q16 = [
            vmovl_s8(vget_low_s8(q_lo)),
            vmovl_s8(vget_high_s8(q_lo)),
            vmovl_s8(vget_low_s8(q_hi)),
            vmovl_s8(vget_high_s8(q_hi)),
        ];
        let mut acc = vdupq_n_f32(0.0);
        for (k, &qi) in q16.iter().enumerate() {
            let off = k * 8;
            let lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(qi)));
            let hi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(qi)));
            acc = vfmaq_f32(acc, lo, vld1q_f32(xb.add(off)));
            acc = vfmaq_f32(acc, hi, vld1q_f32(xb.add(off + 4)));
        }
        total += d * vaddvq_f32(acc);
    }
    total
}

/// Q4_0: blocks of 32 = one f16 scale `d` then 16 bytes. Low nibbles are the first
/// 16 weights, high nibbles the next 16, each with a zero-point of 8: `w = d*(q-8)`.
#[inline]
fn dot_q4_0(w: &[u8], x: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for (b, block) in w.chunks_exact(18).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let base = b * 32;
        let mut acc = 0.0f32;
        for j in 0..16 {
            let q = block[2 + j];
            let lo = (q & 0x0f) as i32 - 8;
            let hi = (q >> 4) as i32 - 8;
            acc += lo as f32 * x[base + j] + hi as f32 * x[base + j + 16];
        }
        s += d * acc;
    }
    s
}

/// Fully dequantize one row (length `out.len()`) - used for embedding lookups,
/// where we want the vector itself rather than a dot product.
pub fn dequant_row(dtype: DType, raw: &[u8], out: &mut [f32]) {
    match dtype {
        DType::F32 => {
            for (o, c) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *o = f32::from_le_bytes(c.try_into().unwrap());
            }
        }
        DType::F16 => {
            for (o, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *o = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        DType::Q8_0 => {
            for (b, block) in raw.chunks_exact(34).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                for j in 0..32 {
                    out[b * 32 + j] = block[2 + j] as i8 as f32 * d;
                }
            }
        }
        DType::Q4_0 => {
            for (b, block) in raw.chunks_exact(18).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                for j in 0..16 {
                    let q = block[2 + j];
                    out[b * 32 + j] = ((q & 0x0f) as i32 - 8) as f32 * d;
                    out[b * 32 + j + 16] = ((q >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_dot_matches_scalar() {
        let x: Vec<f32> = (0..37).map(|i| (i as f32 * 0.3).sin()).collect();
        let w: Vec<f32> = (0..37).map(|i| (i as f32 * 0.1).cos()).collect();
        let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let scalar: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((dot(DType::F32, &bytes, &x) - scalar).abs() < 1e-4);
    }

    #[test]
    fn q8_0_dequant_dot_consistent() {
        // One block: scale 0.5, quants 0..32 (wrapping to i8).
        let mut block = vec![0u8; 34];
        block[..2].copy_from_slice(&crate::f16::f32_to_f16(0.5).to_le_bytes());
        for j in 0..32 {
            block[2 + j] = (j as i8) as u8;
        }
        let x: Vec<f32> = (0..32).map(|i| i as f32).collect();
        let mut deq = vec![0.0; 32];
        dequant_row(DType::Q8_0, &block, &mut deq);
        let via_deq: f32 = deq.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((dot(DType::Q8_0, &block, &x) - via_deq).abs() < 1e-3);
    }

    #[test]
    fn q8_0_neon_matches_scalar() {
        // 4 blocks of pseudo-random quants and scales.
        let nblocks = 4;
        let mut w = vec![0u8; nblocks * 34];
        for b in 0..nblocks {
            let d = 0.01 + b as f32 * 0.013;
            w[b * 34..b * 34 + 2].copy_from_slice(&crate::f16::f32_to_f16(d).to_le_bytes());
            for j in 0..32 {
                w[b * 34 + 2 + j] = (((b * 7 + j * 3) as i32 % 256) - 128) as i8 as u8;
            }
        }
        let x: Vec<f32> = (0..nblocks * 32).map(|i| (i as f32 * 0.017).sin()).collect();
        let scalar = dot_q8_0_scalar(&w, &x);
        let actual = dot(DType::Q8_0, &w, &x);
        assert!((scalar - actual).abs() < 1e-3, "{scalar} vs {actual}");
    }

    #[test]
    fn q4_0_layout() {
        let mut block = vec![0u8; 18];
        block[..2].copy_from_slice(&crate::f16::f32_to_f16(1.0).to_le_bytes());
        block[2] = 0x80; // low nibble 0 -> -8, high nibble 8 -> 0
        let mut deq = vec![0.0; 32];
        dequant_row(DType::Q4_0, &block, &mut deq);
        assert_eq!(deq[0], -8.0); // low nibble of byte 0
        assert_eq!(deq[16], 0.0); // high nibble of byte 0
    }
}
