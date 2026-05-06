use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum SingOnnxError {
    #[error("audio stream not found in {0}")]
    AudioStreamNotFound(PathBuf),

    #[error("unsupported model family `{0}`")]
    UnsupportedModelFamily(String),

    #[error("unknown whisper model `{0}`")]
    UnknownWhisperModel(String),

    #[error("unknown whisper task `{0}`")]
    UnknownWhisperTask(String),

    #[error("missing tokenizer token `{0}`")]
    MissingTokenizerToken(String),

    #[error("missing expected artifact `{path}` for model repository `{repo}`")]
    MissingArtifact { repo: String, path: String },

    #[error("model output `{0}` was empty")]
    EmptyModelOutput(String),

    #[error("invalid tensor shape for `{name}`: {shape:?}")]
    InvalidTensorShape { name: String, shape: Vec<i64> },

    #[error("ffmpeg error: {0}")]
    Ffmpeg(String),

    #[error("hugging face hub error: {0}")]
    HuggingFace(#[from] hf_hub::HFError),

    #[error("onnx runtime error: {0}")]
    Ort(#[from] ort::Error),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),
}

pub type Result<T> = std::result::Result<T, SingOnnxError>;

impl From<Box<dyn std::error::Error + Send + Sync>> for SingOnnxError {
    fn from(value: Box<dyn std::error::Error + Send + Sync>) -> Self {
        Self::Tokenizer(value.to_string())
    }
}
