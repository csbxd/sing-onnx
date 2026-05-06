use std::path::{Path, PathBuf};
use std::str::FromStr;

use ort::session::Session;
use ort::value::Tensor;
use serde::Serialize;
use tokenizers::Tokenizer;

use crate::audio::{AudioBuffer, WHISPER_SAMPLE_RATE, decode_file_to_mono_16k};
use crate::cache::default_cache_dir;
use crate::error::{Result, SingOnnxError};

use super::artifacts::{WhisperArtifacts, pull_whisper_artifacts};
use super::features::{WHISPER_CHUNK_SAMPLES, WHISPER_FEATURE_FRAMES, log_mel_spectrogram};
use super::registry::WhisperModel;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum WhisperTask {
    #[default]
    Transcribe,
    Translate,
}

impl WhisperTask {
    pub fn token(self) -> &'static str {
        match self {
            Self::Transcribe => "<|transcribe|>",
            Self::Translate => "<|translate|>",
        }
    }
}

impl FromStr for WhisperTask {
    type Err = SingOnnxError;

    fn from_str(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "transcribe" => Ok(Self::Transcribe),
            "translate" => Ok(Self::Translate),
            _ => Err(SingOnnxError::UnknownWhisperTask(value.to_owned())),
        }
    }
}

#[derive(Debug, Clone)]
pub struct WhisperConfig {
    pub model: WhisperModel,
    pub cache_dir: PathBuf,
    pub language: Option<String>,
    pub task: WhisperTask,
    pub max_new_tokens: usize,
    pub no_timestamps: bool,
}

impl Default for WhisperConfig {
    fn default() -> Self {
        Self {
            model: WhisperModel::Tiny,
            cache_dir: default_cache_dir(),
            language: None,
            task: WhisperTask::Transcribe,
            max_new_tokens: 448,
            no_timestamps: true,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Transcription {
    pub text: String,
    pub chunks: Vec<TranscriptionChunk>,
    pub model: WhisperModel,
    pub language: Option<String>,
    pub task: WhisperTask,
}

#[derive(Debug, Clone, Serialize)]
pub struct TranscriptionChunk {
    pub start: f32,
    pub end: f32,
    pub text: String,
}

pub struct WhisperPipeline {
    config: WhisperConfig,
    tokenizer: Tokenizer,
    encoder: Session,
    decoder: Session,
    encoder_input_name: String,
    decoder_input_ids_name: String,
    decoder_hidden_states_name: String,
    sot_token_id: i64,
    eos_token_id: i64,
}

impl WhisperPipeline {
    pub fn load(config: WhisperConfig) -> Result<Self> {
        let artifacts = pull_whisper_artifacts(config.model, Some(&config.cache_dir))?;
        Self::from_artifacts(config, artifacts)
    }

    pub fn from_artifacts(config: WhisperConfig, artifacts: WhisperArtifacts) -> Result<Self> {
        artifacts.validate()?;
        let tokenizer = Tokenizer::from_file(&artifacts.tokenizer)
            .map_err(|err| SingOnnxError::Tokenizer(err.to_string()))?;
        let mut encoder_builder = Session::builder()?;
        let encoder = encoder_builder.commit_from_file(&artifacts.encoder_model)?;
        let mut decoder_builder = Session::builder()?;
        let decoder = decoder_builder.commit_from_file(&artifacts.decoder_model)?;

        let encoder_input_name = first_input_name(&encoder, &["input_features"])
            .unwrap_or_else(|| "input_features".to_owned());
        let decoder_input_ids_name =
            first_input_name(&decoder, &["input_ids"]).unwrap_or_else(|| "input_ids".to_owned());
        let decoder_hidden_states_name =
            first_input_name(&decoder, &["encoder_hidden_states", "encoder_outputs"])
                .unwrap_or_else(|| "encoder_hidden_states".to_owned());
        let sot_token_id = token_id(&tokenizer, "<|startoftranscript|>")?;
        let eos_token_id = token_id(&tokenizer, "<|endoftext|>")?;

        Ok(Self {
            config,
            tokenizer,
            encoder,
            decoder,
            encoder_input_name,
            decoder_input_ids_name,
            decoder_hidden_states_name,
            sot_token_id,
            eos_token_id,
        })
    }

    pub fn pull_model(model: WhisperModel, cache_dir: Option<&Path>) -> Result<WhisperArtifacts> {
        pull_whisper_artifacts(model, cache_dir)
    }

    pub fn transcribe_file(&mut self, path: impl AsRef<Path>) -> Result<Transcription> {
        let audio = decode_file_to_mono_16k(path)?;
        self.transcribe_audio(&audio)
    }

    pub fn transcribe_audio(&mut self, audio: &AudioBuffer) -> Result<Transcription> {
        let mut chunks = Vec::new();
        for (index, chunk) in audio.samples.chunks(WHISPER_CHUNK_SAMPLES).enumerate() {
            if chunk.is_empty() {
                continue;
            }
            let start = index as f32 * WHISPER_CHUNK_SAMPLES as f32 / WHISPER_SAMPLE_RATE as f32;
            let end = start + chunk.len() as f32 / WHISPER_SAMPLE_RATE as f32;
            let text = self.decode_chunk(chunk)?;
            if !text.trim().is_empty() {
                chunks.push(TranscriptionChunk {
                    start,
                    end,
                    text: text.trim().to_owned(),
                });
            }
        }

        let text = chunks
            .iter()
            .map(|chunk| chunk.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
            .trim()
            .to_owned();

        Ok(Transcription {
            text,
            chunks,
            model: self.config.model,
            language: self.config.language.clone(),
            task: self.config.task,
        })
    }

    fn decode_chunk(&mut self, samples: &[f32]) -> Result<String> {
        let features = log_mel_spectrogram(samples, self.config.model.mel_bins());
        let feature_shape = vec![
            1_i64,
            self.config.model.mel_bins() as i64,
            WHISPER_FEATURE_FRAMES as i64,
        ];
        let encoder_input = Tensor::<f32>::from_array((feature_shape, features))?;
        let (encoder_shape, encoder_data) = {
            let encoder_outputs = self.encoder.run(ort::inputs! {
                self.encoder_input_name.clone() => encoder_input
            })?;
            let (encoder_shape, encoder_data) = encoder_outputs[0].try_extract_tensor::<f32>()?;
            (encoder_shape.to_vec(), encoder_data.to_vec())
        };
        if encoder_data.is_empty() {
            return Err(SingOnnxError::EmptyModelOutput("encoder".to_owned()));
        }

        let mut token_ids = self.prompt_tokens()?;
        let prompt_len = token_ids.len();

        for _ in 0..self.config.max_new_tokens {
            let input_ids = Tensor::<i64>::from_array((
                vec![1_i64, token_ids.len() as i64],
                token_ids.clone(),
            ))?;
            let hidden = Tensor::<f32>::from_array((encoder_shape.clone(), encoder_data.clone()))?;
            let outputs = self.decoder.run(ort::inputs! {
                self.decoder_input_ids_name.clone() => input_ids,
                self.decoder_hidden_states_name.clone() => hidden
            })?;
            let next_token = argmax_next_token(&outputs[0], token_ids.len())?;
            token_ids.push(next_token);
            if next_token == self.eos_token_id {
                break;
            }
        }

        let generated = token_ids[prompt_len..]
            .iter()
            .filter_map(|id| u32::try_from(*id).ok())
            .collect::<Vec<_>>();
        self.tokenizer
            .decode(&generated, true)
            .map_err(|err| SingOnnxError::Tokenizer(err.to_string()))
    }

    fn prompt_tokens(&self) -> Result<Vec<i64>> {
        let mut tokens = vec![self.sot_token_id];
        if let Some(language) = self.config.language.as_deref()
            && !language.eq_ignore_ascii_case("auto")
        {
            tokens.push(token_id(&self.tokenizer, &format!("<|{}|>", language))?);
        }
        tokens.push(token_id(&self.tokenizer, self.config.task.token())?);
        if self.config.no_timestamps {
            tokens.push(token_id(&self.tokenizer, "<|notimestamps|>")?);
        }
        Ok(tokens)
    }
}

fn first_input_name(session: &Session, candidates: &[&str]) -> Option<String> {
    candidates.iter().find_map(|candidate| {
        session
            .inputs()
            .iter()
            .find(|input| input.name() == *candidate)
            .map(|input| input.name().to_owned())
    })
}

fn token_id(tokenizer: &Tokenizer, token: &str) -> Result<i64> {
    tokenizer
        .token_to_id(token)
        .map(i64::from)
        .ok_or_else(|| SingOnnxError::MissingTokenizerToken(token.to_owned()))
}

fn argmax_next_token(value: &ort::value::DynValue, input_len: usize) -> Result<i64> {
    let (shape, logits) = value.try_extract_tensor::<f32>()?;
    if logits.is_empty() {
        return Err(SingOnnxError::EmptyModelOutput("decoder logits".to_owned()));
    }
    let shape_vec = shape.to_vec();
    let vocab = *shape
        .last()
        .ok_or_else(|| SingOnnxError::InvalidTensorShape {
            name: "decoder logits".to_owned(),
            shape: shape_vec.clone(),
        })? as usize;
    if vocab == 0 {
        return Err(SingOnnxError::InvalidTensorShape {
            name: "decoder logits".to_owned(),
            shape: shape_vec,
        });
    }

    let seq_len = if shape.len() >= 2 {
        shape[shape.len() - 2].max(1) as usize
    } else {
        input_len.max(1)
    };
    let start = (seq_len - 1) * vocab;
    let end = start + vocab;
    let row = logits
        .get(start..end)
        .ok_or_else(|| SingOnnxError::InvalidTensorShape {
            name: "decoder logits".to_owned(),
            shape: shape.to_vec(),
        })?;

    let mut best_index = 0usize;
    let mut best_value = f32::NEG_INFINITY;
    for (index, value) in row.iter().enumerate() {
        if *value > best_value {
            best_index = index;
            best_value = *value;
        }
    }
    Ok(best_index as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn task_parsing_accepts_known_values() {
        assert_eq!(
            "transcribe".parse::<WhisperTask>().unwrap(),
            WhisperTask::Transcribe
        );
        assert_eq!(
            "translate".parse::<WhisperTask>().unwrap(),
            WhisperTask::Translate
        );
        assert!("summarize".parse::<WhisperTask>().is_err());
    }

    #[test]
    fn default_config_is_tiny_cpu_whisper() {
        let config = WhisperConfig::default();
        assert_eq!(config.model, WhisperModel::Tiny);
        assert_eq!(config.task, WhisperTask::Transcribe);
        assert!(config.no_timestamps);
    }
}
