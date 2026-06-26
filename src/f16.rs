//! IEEE-754 half-precision (binary16) <-> single-precision conversion.
//!
//! GGUF stores `f16` scales (and whole `F16` tensors) all over the place, so this
//! gets called millions of times per token. Both directions are branch-light bit
//! manipulations rather than the textbook `powi` form, which would dominate the
//! embedding and lm_head passes.

/// Decode one binary16 value (as raw `u16` bits) into `f32`.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let h = h as u32;
    let sign = (h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let mant = h & 0x3ff;

    let bits = if exp == 0 {
        if mant == 0 {
            0 // signed zero
        } else {
            // Subnormal half: renormalize into an f32 normal.
            let mut e = -1i32;
            let mut m = mant;
            loop {
                e += 1;
                m <<= 1;
                if m & 0x400 != 0 {
                    break;
                }
            }
            let mant = (m & 0x3ff) << 13;
            let exp = (127 - 15 - e) as u32;
            (exp << 23) | mant
        }
    } else if exp == 0x1f {
        // Inf / NaN
        0x7f80_0000 | (mant << 13)
    } else {
        // Normal: rebias the exponent (15 -> 127) and left-align the mantissa.
        let exp = exp + (127 - 15);
        (exp << 23) | (mant << 13)
    };

    f32::from_bits(sign | bits)
}

/// Encode an `f32` into the nearest binary16 value (round-to-nearest-even).
/// Only used when we want to round-trip activations; weights stay decode-only.
#[inline]
pub fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let mut exp = ((x >> 23) & 0xff) as i32 - 127 + 15;
    let mant = x & 0x7f_ffff;

    if exp >= 0x1f {
        // Overflow -> Inf
        return sign | 0x7c00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign; // too small -> signed zero
        }
        // Subnormal: restore the implicit leading 1, then shift the mantissa down
        // into subnormal position with round-to-nearest (add half an LSB).
        let mant = mant | 0x80_0000;
        let shift = (14 - exp) as u32;
        let rounded = (mant + (1 << (shift - 1))) >> shift;
        return sign | rounded as u16;
    }

    let half = 0x0fff + ((mant >> 13) & 1);
    let rounded = mant + half;
    if rounded & 0x80_0000 != 0 {
        exp += 1; // mantissa carry bumped the exponent
    }
    sign | ((exp as u16) << 10) | ((rounded >> 13) as u16 & 0x3ff)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert!((f16_to_f32(0x4248) - 3.1406).abs() < 1e-3); // ~pi
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn roundtrip() {
        for &v in &[0.0f32, 1.0, -1.0, 0.5, 2.5, -3.25, 100.0, 0.125] {
            let back = f16_to_f32(f32_to_f16(v));
            assert!((back - v).abs() < 1e-2, "{v} -> {back}");
        }
    }
}
