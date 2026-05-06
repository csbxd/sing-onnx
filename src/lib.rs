//! Rust library support for common ONNX model inference workflows.
//!
//! The first supported family is OpenAI Whisper exported as ONNX and executed
//! through ONNX Runtime on CPU.

pub mod audio;
pub mod cache;
pub mod error;
pub mod models;

pub use error::{Result, SingOnnxError};
