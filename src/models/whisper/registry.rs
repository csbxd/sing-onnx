use std::fmt;
use std::str::FromStr;

use serde::Serialize;

use crate::error::SingOnnxError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum WhisperModel {
    Tiny,
    TinyEn,
    Base,
    BaseEn,
    Small,
    SmallEn,
    Medium,
    MediumEn,
    LargeV1,
    LargeV2,
    LargeV3,
    LargeV3Turbo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WhisperRepo {
    pub owner: &'static str,
    pub name: &'static str,
}

impl WhisperRepo {
    pub fn id(self) -> String {
        format!("{}/{}", self.owner, self.name)
    }
}

impl WhisperModel {
    pub const ALL: [Self; 12] = [
        Self::Tiny,
        Self::TinyEn,
        Self::Base,
        Self::BaseEn,
        Self::Small,
        Self::SmallEn,
        Self::Medium,
        Self::MediumEn,
        Self::LargeV1,
        Self::LargeV2,
        Self::LargeV3,
        Self::LargeV3Turbo,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tiny => "tiny",
            Self::TinyEn => "tiny.en",
            Self::Base => "base",
            Self::BaseEn => "base.en",
            Self::Small => "small",
            Self::SmallEn => "small.en",
            Self::Medium => "medium",
            Self::MediumEn => "medium.en",
            Self::LargeV1 => "large",
            Self::LargeV2 => "large-v2",
            Self::LargeV3 => "large-v3",
            Self::LargeV3Turbo => "large-v3-turbo",
        }
    }

    pub fn aliases(self) -> &'static [&'static str] {
        match self {
            Self::Tiny => &["tiny", "whisper-tiny"],
            Self::TinyEn => &["tiny.en", "tiny-en", "whisper-tiny.en"],
            Self::Base => &["base", "whisper-base"],
            Self::BaseEn => &["base.en", "base-en", "whisper-base.en"],
            Self::Small => &["small", "whisper-small"],
            Self::SmallEn => &["small.en", "small-en", "whisper-small.en"],
            Self::Medium => &["medium", "whisper-medium"],
            Self::MediumEn => &["medium.en", "medium-en", "whisper-medium.en"],
            Self::LargeV1 => &["large", "large-v1", "whisper-large"],
            Self::LargeV2 => &["large-v2", "whisper-large-v2"],
            Self::LargeV3 => &["large-v3", "whisper-large-v3"],
            Self::LargeV3Turbo => &["large-v3-turbo", "turbo", "whisper-large-v3-turbo"],
        }
    }

    pub fn repo(self) -> WhisperRepo {
        match self {
            Self::Tiny => WhisperRepo {
                owner: "onnx-community",
                name: "whisper-tiny",
            },
            Self::TinyEn => WhisperRepo {
                owner: "onnx-community",
                name: "whisper-tiny.en",
            },
            Self::Base => WhisperRepo {
                owner: "onnx-community",
                name: "whisper-base",
            },
            Self::BaseEn => WhisperRepo {
                owner: "onnx-community",
                name: "whisper-base.en",
            },
            Self::Small => WhisperRepo {
                owner: "onnx-community",
                name: "whisper-small",
            },
            Self::SmallEn => WhisperRepo {
                owner: "onnx-community",
                name: "whisper-small.en",
            },
            Self::Medium => WhisperRepo {
                owner: "onnx-community",
                name: "whisper-medium-ONNX",
            },
            Self::MediumEn => WhisperRepo {
                owner: "Xenova",
                name: "whisper-medium.en",
            },
            Self::LargeV1 => WhisperRepo {
                owner: "Xenova",
                name: "whisper-large",
            },
            Self::LargeV2 => WhisperRepo {
                owner: "onnx-community",
                name: "whisper-large-v2-ONNX",
            },
            Self::LargeV3 => WhisperRepo {
                owner: "onnx-community",
                name: "whisper-large-v3-ONNX",
            },
            Self::LargeV3Turbo => WhisperRepo {
                owner: "onnx-community",
                name: "whisper-large-v3-turbo",
            },
        }
    }

    pub fn mel_bins(self) -> usize {
        match self {
            Self::LargeV3 | Self::LargeV3Turbo => 128,
            _ => 80,
        }
    }

    pub fn required_artifacts(self) -> &'static [&'static str] {
        &[
            "onnx/encoder_model.onnx",
            "onnx/decoder_model.onnx",
            "tokenizer.json",
            "generation_config.json",
            "config.json",
            "preprocessor_config.json",
        ]
    }

    pub fn optional_artifacts(self) -> &'static [&'static str] {
        &[
            "onnx/encoder_model.onnx_data",
            "onnx/decoder_model.onnx_data",
            "added_tokens.json",
            "merges.txt",
            "normalizer.json",
            "special_tokens_map.json",
            "tokenizer_config.json",
            "vocab.json",
        ]
    }
}

impl fmt::Display for WhisperModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for WhisperModel {
    type Err = SingOnnxError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let normalized = value.trim().to_ascii_lowercase();
        Self::ALL
            .iter()
            .copied()
            .find(|model| model.aliases().iter().any(|alias| *alias == normalized))
            .ok_or(SingOnnxError::UnknownWhisperModel(value.to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_canonical_models() {
        for model in WhisperModel::ALL {
            assert_eq!(model.as_str().parse::<WhisperModel>().unwrap(), model);
        }
    }

    #[test]
    fn maps_large_v3_models_to_128_mels() {
        assert_eq!(WhisperModel::LargeV3.mel_bins(), 128);
        assert_eq!(WhisperModel::LargeV3Turbo.mel_bins(), 128);
        assert_eq!(WhisperModel::Small.mel_bins(), 80);
    }

    #[test]
    fn has_required_onnx_artifacts() {
        for model in WhisperModel::ALL {
            assert!(
                model
                    .required_artifacts()
                    .contains(&"onnx/encoder_model.onnx")
            );
            assert!(
                model
                    .required_artifacts()
                    .contains(&"onnx/decoder_model.onnx")
            );
        }
    }
}
