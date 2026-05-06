use std::fs;
use std::path::{Path, PathBuf};

use hf_hub::HFClient;

use crate::cache::default_cache_dir;
use crate::error::{Result, SingOnnxError};

use super::registry::{WhisperModel, WhisperRepo};

#[derive(Debug, Clone)]
pub struct WhisperArtifacts {
    pub model: WhisperModel,
    pub repo: WhisperRepo,
    pub root: PathBuf,
    pub encoder_model: PathBuf,
    pub decoder_model: PathBuf,
    pub tokenizer: PathBuf,
    pub generation_config: PathBuf,
    pub config: PathBuf,
    pub preprocessor_config: PathBuf,
}

impl WhisperArtifacts {
    pub fn from_local_dir(model: WhisperModel, root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        let repo = model.repo();
        let artifacts = Self {
            model,
            repo,
            encoder_model: root.join("onnx/encoder_model.onnx"),
            decoder_model: root.join("onnx/decoder_model.onnx"),
            tokenizer: root.join("tokenizer.json"),
            generation_config: root.join("generation_config.json"),
            config: root.join("config.json"),
            preprocessor_config: root.join("preprocessor_config.json"),
            root,
        };
        artifacts.validate()?;
        Ok(artifacts)
    }

    pub fn validate(&self) -> Result<()> {
        for path in [
            &self.encoder_model,
            &self.decoder_model,
            &self.tokenizer,
            &self.generation_config,
            &self.config,
            &self.preprocessor_config,
        ] {
            if !path.exists() {
                return Err(SingOnnxError::MissingArtifact {
                    repo: self.repo.id(),
                    path: path.display().to_string(),
                });
            }
        }
        Ok(())
    }
}

pub fn pull_whisper_artifacts(
    model: WhisperModel,
    cache_dir: Option<&Path>,
) -> Result<WhisperArtifacts> {
    let cache_dir = cache_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(default_cache_dir);
    let repo = model.repo();
    let local_dir = cache_dir.join("models").join(repo.owner).join(repo.name);
    fs::create_dir_all(&local_dir)?;

    let client = HFClient::builder()
        .cache_dir(cache_dir.join("hf"))
        .build_sync()?;
    let hf_repo = client.model(repo.owner, repo.name);

    for file in model.required_artifacts() {
        tracing::info!(repo = %repo.id(), file, "downloading required whisper artifact");
        hf_repo
            .download_file()
            .filename((*file).to_owned())
            .local_dir(local_dir.clone())
            .send()?;
    }

    for file in model.optional_artifacts() {
        tracing::debug!(repo = %repo.id(), file, "downloading optional whisper artifact");
        if let Err(err) = hf_repo
            .download_file()
            .filename((*file).to_owned())
            .local_dir(local_dir.clone())
            .send()
        {
            tracing::debug!(repo = %repo.id(), file, error = %err, "optional whisper artifact unavailable");
        }
    }

    WhisperArtifacts::from_local_dir(model, local_dir)
}
