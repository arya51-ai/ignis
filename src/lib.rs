//! Ignis - a from-scratch LLM inference engine with a tensor-graph compiler.
//!
//! The pipeline, end to end:
//!   GGUF file -> [`gguf`] parse -> [`tensor`] views -> [`model`] builds a
//!   [`graph`] of ops -> [`compiler`] fuses + plans memory -> [`runtime`]
//!   executes against [`kernels`] -> [`sampler`] picks a token.
//!
//! Nothing here links a machine-learning framework: the transformer math, the
//! quantized kernels, the BPE tokenizer, and the graph compiler are all hand
//! written. See the module docs for the why behind each piece.

pub mod compiler;
pub mod f16;
pub mod gguf;
pub mod graph;
pub mod kernels;
pub mod model;
pub mod quant;
pub mod runtime;
pub mod sampler;
pub mod tensor;
pub mod tokenizer;
