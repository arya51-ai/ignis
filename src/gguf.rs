//! A reader for the GGUF model container format (version 2 and 3).
//!
//! The layout is: a fixed header, a flat list of typed key/value metadata, a list
//! of tensor descriptors (name, shape, dtype, byte offset), then - after padding to
//! `general.alignment` - the raw tensor blob. We memory-map the file and hand out
//! borrowed `&[u8]` slices into the blob so the weights are never copied.
//!
//! Spec: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

/// One metadata value. GGUF is dynamically typed, so we mirror its tagged union.
#[derive(Debug, Clone)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    /// Best-effort coercion to `u64` for the assorted integer metadata keys.
    pub fn as_u64(&self) -> Option<u64> {
        Some(match self {
            Value::U8(v) => *v as u64,
            Value::I8(v) => *v as u64,
            Value::U16(v) => *v as u64,
            Value::I16(v) => *v as u64,
            Value::U32(v) => *v as u64,
            Value::I32(v) => *v as u64,
            Value::U64(v) => *v,
            Value::I64(v) => *v as u64,
            Value::Bool(v) => *v as u64,
            _ => return None,
        })
    }

    pub fn as_f32(&self) -> Option<f32> {
        Some(match self {
            Value::F32(v) => *v,
            Value::F64(v) => *v as f32,
            _ => self.as_u64()? as f32,
        })
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(v) => Some(*v),
            other => other.as_u64().map(|v| v != 0),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }
}

/// Where a single tensor lives inside the blob, plus its declared shape/dtype.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// Dimensions in GGUF order: `dims[0]` is the fastest-moving axis (ne0).
    pub dims: Vec<u64>,
    /// Raw ggml type id (see `crate::tensor::DType`).
    pub ggml_type: u32,
    /// Byte offset relative to the start of the tensor blob.
    pub offset: u64,
}

pub struct Gguf {
    mmap: Mmap,
    pub version: u32,
    pub metadata: HashMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    index: HashMap<String, usize>,
    pub data_offset: usize,
    pub alignment: usize,
}

/// Little-endian cursor over the header region.
struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(b: &'a [u8]) -> Self {
        Reader { b, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or("offset overflow while reading GGUF header")?;
        let slice = self
            .b
            .get(self.pos..end)
            .ok_or("GGUF header truncated")?;
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i8(&mut self) -> Result<i8, String> {
        Ok(self.u8()? as i8)
    }
    fn i16(&mut self) -> Result<i16, String> {
        Ok(self.u16()? as i16)
    }
    fn i32(&mut self) -> Result<i32, String> {
        Ok(self.u32()? as i32)
    }
    fn i64(&mut self) -> Result<i64, String> {
        Ok(self.u64()? as i64)
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> Result<String, String> {
        let len = usize::try_from(self.u64()?).map_err(|_| "GGUF string length exceeds usize")?;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|e| format!("invalid UTF-8 in GGUF string: {e}"))
    }

    /// Read one value given its GGUF type tag.
    fn value(&mut self, type_id: u32) -> Result<Value, String> {
        Ok(match type_id {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.i8()?),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.i16()?),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.i32()?),
            6 => Value::F32(self.f32()?),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::String(self.string()?),
            9 => {
                let elem_type = self.u32()?;
                let count = self.u64()?;
                // Cap the count up front so a hostile file can't drive a near-
                // infinite loop (the per-element read would eventually hit EOF,
                // but only after a very long spin on a large file).
                if count > (1 << 28) {
                    return Err(format!("GGUF array count too large: {count}"));
                }
                let count = count as usize;
                let mut items = Vec::with_capacity(count.min(1 << 16));
                for _ in 0..count {
                    items.push(self.value(elem_type)?);
                }
                Value::Array(items)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.i64()?),
            12 => Value::F64(self.f64()?),
            other => return Err(format!("unknown GGUF metadata type id {other}")),
        })
    }
}

#[inline]
fn align_up(x: usize, align: usize) -> usize {
    (x + align - 1) / align * align
}

impl Gguf {
    /// Memory-map `path` and parse its header.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let file = File::open(path.as_ref()).map_err(|e| format!("open model: {e}"))?;
        // SAFETY: the model file is read-only for the lifetime of the process; we
        // never mutate it, and the OS keeps the mapping valid until `mmap` drops.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap model: {e}"))?;

        let mut r = Reader::new(&mmap);
        let magic = r.take(4)?;
        if magic != b"GGUF" {
            return Err(format!("not a GGUF file (magic = {magic:?})"));
        }
        let version = r.u32()?;
        if version != 2 && version != 3 {
            return Err(format!("unsupported GGUF version {version} (want 2 or 3)"));
        }
        let tensor_count = r.u64()? as usize;
        let kv_count = r.u64()? as usize;

        let mut metadata = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = r.string()?;
            let vtype = r.u32()?;
            let value = r.value(vtype)?;
            metadata.insert(key, value);
        }

        let mut tensors = Vec::with_capacity(tensor_count);
        let mut index = HashMap::with_capacity(tensor_count);
        for i in 0..tensor_count {
            let name = r.string()?;
            let n_dims = r.u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(r.u64()?);
            }
            let ggml_type = r.u32()?;
            let offset = r.u64()?;
            index.insert(name.clone(), i);
            tensors.push(TensorInfo {
                name,
                dims,
                ggml_type,
                offset,
            });
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32) as usize;
        // A zero or absurd alignment from a malformed file would panic align_up
        // (divide by zero) or overflow; fall back to the spec default.
        let alignment = if alignment == 0 || alignment > (1 << 20) {
            32
        } else {
            alignment
        };
        let data_offset = align_up(r.pos, alignment);

        Ok(Gguf {
            mmap,
            version,
            metadata,
            tensors,
            index,
            data_offset,
            alignment,
        })
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(Value::as_u64)
    }

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.get_u64(key).map(|v| v as u32)
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.get(key).and_then(Value::as_f32)
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.get(key).and_then(Value::as_bool)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(Value::as_str)
    }

    pub fn architecture(&self) -> &str {
        self.get_str("general.architecture").unwrap_or("unknown")
    }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    /// Borrow the raw bytes for one tensor out of the mmapped blob.
    pub fn tensor_bytes(&self, info: &TensorInfo) -> Result<&[u8], String> {
        // Checked element count: a crafted shape like [u64::MAX, 2] must not wrap
        // to a small size and hand back a too-short slice for unsafe kernels.
        let mut n_elems: u64 = 1;
        for &d in &info.dims {
            n_elems = n_elems
                .checked_mul(d)
                .ok_or_else(|| format!("tensor {} element count overflows", info.name))?;
        }
        let (block_elems, block_bytes) = crate::tensor::ggml_block_layout(info.ggml_type)?;
        if n_elems % block_elems as u64 != 0 {
            return Err(format!(
                "tensor {} has {} elements, not a multiple of block size {}",
                info.name, n_elems, block_elems
            ));
        }
        let n_bytes_u64 = (n_elems / block_elems as u64)
            .checked_mul(block_bytes as u64)
            .ok_or_else(|| format!("tensor {} byte size overflows", info.name))?;
        let n_bytes =
            usize::try_from(n_bytes_u64).map_err(|_| format!("tensor {} too large", info.name))?;
        let start = self
            .data_offset
            .checked_add(info.offset as usize)
            .ok_or_else(|| format!("tensor {} offset overflows", info.name))?;
        let end = start
            .checked_add(n_bytes)
            .ok_or_else(|| format!("tensor {} extent overflows", info.name))?;
        self.mmap
            .get(start..end)
            .ok_or_else(|| format!("tensor {} runs past end of file", info.name))
    }
}
