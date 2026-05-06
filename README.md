# sing-onnx

Rust library and CLI for common ONNX model inference workflows powered by ONNX Runtime.

The first release supports CPU Whisper inference for the OpenAI model family:
`tiny`, `tiny.en`, `base`, `base.en`, `small`, `small.en`, `medium`, `medium.en`,
`large`, `large-v2`, `large-v3`, and `large-v3-turbo`.

## Requirements

- Rust 1.88 or newer.
- FFmpeg development libraries discoverable through `pkg-config`.
- Network access to Hugging Face for first-time model downloads.

## CLI

```bash
sing-onnx models list
sing-onnx models pull whisper --model tiny
sing-onnx whisper transcribe audio.mp3 --model tiny --language auto --format text
sing-onnx whisper transcribe audio.wav --model large-v3 --language zh --format json
```

Audio decoding and resampling are performed through FFmpeg bindings and converted to
16 kHz mono samples for Whisper.

## Library

```rust
use sing_onnx::models::whisper::{WhisperConfig, WhisperModel, WhisperPipeline};

let mut pipeline = WhisperPipeline::load(WhisperConfig {
    model: WhisperModel::Tiny,
    ..WhisperConfig::default()
})?;
let transcription = pipeline.transcribe_file("audio.mp3")?;
println!("{}", transcription.text);
# Ok::<(), sing_onnx::SingOnnxError>(())
```
