//! Tensor dtypes and the block layouts of the ggml quantization formats.
//!
//! A "tensor" here is deliberately thin: a borrowed slice of the mmapped model
//! blob plus a dtype and a shape. We never own weight memory. Dequantization and
//! the fused dot products live in [`crate::quant`]; this module only knows the
//! byte geometry of each format.

use crate::gguf::TensorInfo;

/// The element formats Ignis can actually compute on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    /// 32-bit float, one element per "block".
    F32,
    /// 16-bit float, one element per block.
    F16,
    /// 8-bit, blocks of 32: one f16 scale + 32 int8 quants.
    Q8_0,
    /// 4-bit, blocks of 32: one f16 scale + 16 bytes (two nibbles each), zero-point 8.
    Q4_0,
}

impl DType {
    /// Map a raw ggml type id to a compute dtype, or `None` if we don't support it.
    pub fn from_ggml(id: u32) -> Option<DType> {
        match id {
            0 => Some(DType::F32),
            1 => Some(DType::F16),
            8 => Some(DType::Q8_0),
            2 => Some(DType::Q4_0),
            _ => None,
        }
    }

    /// (elements per block, bytes per block).
    pub fn block_layout(self) -> (usize, usize) {
        match self {
            DType::F32 => (1, 4),
            DType::F16 => (1, 2),
            DType::Q8_0 => (32, 34),
            DType::Q4_0 => (32, 18),
        }
    }
}

/// Block geometry for *any* known ggml type id - used so `info` can report sizes
/// for formats we can read but not (yet) compute on.
pub fn ggml_block_layout(id: u32) -> Result<(usize, usize), String> {
    Ok(match id {
        0 => (1, 4),    // F32
        1 => (1, 2),    // F16
        2 => (32, 18),  // Q4_0
        3 => (32, 20),  // Q4_1
        6 => (32, 22),  // Q5_0
        7 => (32, 24),  // Q5_1
        8 => (32, 34),  // Q8_0
        9 => (32, 36),  // Q8_1
        10 => (256, 84),  // Q2_K
        11 => (256, 110), // Q3_K
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        15 => (256, 292), // Q8_K
        other => return Err(format!("unknown ggml type id {other}")),
    })
}

/// Human-readable name for a ggml type id.
pub fn ggml_type_name(id: u32) -> &'static str {
    match id {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        _ => "?",
    }
}

/// A borrowed weight: raw bytes + dtype + shape (GGUF order, `shape[0]` = ne0).
///
/// For a linear layer of `in_features -> out_features`, ggml stores the weight
/// with `shape = [in_features, out_features]`: there are `out_features` rows, each
/// `in_features` long, laid out contiguously. `out[o] = dot(row_o, x)`.
#[derive(Clone)]
pub struct Tensor<'a> {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub raw: &'a [u8],
}

impl<'a> Tensor<'a> {
    /// Build a `Tensor` view from a GGUF descriptor, resolving its raw bytes.
    pub fn from_gguf(gguf: &'a crate::gguf::Gguf, info: &TensorInfo) -> Result<Self, String> {
        let dtype = DType::from_ggml(info.ggml_type).ok_or_else(|| {
            format!(
                "tensor {} uses unsupported dtype {} ({})",
                info.name,
                info.ggml_type,
                ggml_type_name(info.ggml_type)
            )
        })?;
        let raw = gguf.tensor_bytes(info)?;
        Ok(Tensor {
            name: info.name.clone(),
            dtype,
            shape: info.dims.iter().map(|&d| d as usize).collect(),
            raw,
        })
    }

    /// Length of the fastest-moving axis (the per-row length for a 2D weight).
    pub fn ne0(&self) -> usize {
        self.shape.first().copied().unwrap_or(0)
    }

    /// Number of rows (`shape[1]` for a 2D weight, else 1).
    pub fn rows(&self) -> usize {
        self.shape.get(1).copied().unwrap_or(1)
    }

    pub fn n_elements(&self) -> usize {
        self.shape.iter().product()
    }

    /// Raw bytes backing row `r` (length `ne0`, in this tensor's dtype).
    #[inline]
    pub fn row_bytes(&self, r: usize) -> &[u8] {
        let (block_elems, block_bytes) = self.dtype.block_layout();
        let row_blocks = self.ne0() / block_elems;
        let stride = row_blocks * block_bytes;
        &self.raw[r * stride..(r + 1) * stride]
    }
}
