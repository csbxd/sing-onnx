use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use sing_onnx::audio::ensure_supported_input;
use sing_onnx::error::{Result, SingOnnxError};
use sing_onnx::models::whisper::{WhisperConfig, WhisperModel, WhisperPipeline, WhisperTask};
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(name = "sing-onnx")]
#[command(about = "Common ONNX model runners powered by ONNX Runtime")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    Models {
        #[command(subcommand)]
        command: ModelsCommand,
    },
    Whisper {
        #[command(subcommand)]
        command: WhisperCommand,
    },
}

#[derive(Debug, Subcommand)]
enum ModelsCommand {
    List,
    Pull(PullArgs),
}

#[derive(Debug, Args)]
struct PullArgs {
    family: String,
    #[arg(long, value_parser = parse_whisper_model)]
    model: WhisperModel,
    #[arg(long)]
    cache_dir: Option<PathBuf>,
}

#[derive(Debug, Subcommand)]
enum WhisperCommand {
    Transcribe(TranscribeArgs),
}

#[derive(Debug, Args)]
struct TranscribeArgs {
    audio: PathBuf,
    #[arg(long, value_parser = parse_whisper_model, default_value = "tiny")]
    model: WhisperModel,
    #[arg(long, default_value = "auto")]
    language: String,
    #[arg(long, value_enum, default_value_t = CliTask::Transcribe)]
    task: CliTask,
    #[arg(long, value_enum, default_value_t = OutputFormat::Text)]
    format: OutputFormat,
    #[arg(long, default_value_t = 448)]
    max_new_tokens: usize,
    #[arg(long)]
    cache_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliTask {
    Transcribe,
    Translate,
}

impl From<CliTask> for WhisperTask {
    fn from(value: CliTask) -> Self {
        match value {
            CliTask::Transcribe => Self::Transcribe,
            CliTask::Translate => Self::Translate,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum OutputFormat {
    Text,
    Json,
}

fn main() {
    init_tracing();
    if let Err(err) = run() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Models { command } => match command {
            ModelsCommand::List => list_models(),
            ModelsCommand::Pull(args) => pull_model(args),
        },
        Commands::Whisper { command } => match command {
            WhisperCommand::Transcribe(args) => transcribe(args),
        },
    }
}

fn list_models() -> Result<()> {
    println!("{:<20} {:<34} mels", "model", "huggingface-repo");
    for model in WhisperModel::ALL {
        let repo = model.repo();
        println!(
            "{:<20} {:<34} {}",
            model.as_str(),
            repo.id(),
            model.mel_bins()
        );
    }
    Ok(())
}

fn pull_model(args: PullArgs) -> Result<()> {
    if !args.family.eq_ignore_ascii_case("whisper") {
        return Err(SingOnnxError::UnsupportedModelFamily(args.family));
    }
    let artifacts = WhisperPipeline::pull_model(args.model, args.cache_dir.as_deref())?;
    println!(
        "downloaded {} from {} to {}",
        args.model,
        artifacts.repo.id(),
        artifacts.root.display()
    );
    Ok(())
}

fn transcribe(args: TranscribeArgs) -> Result<()> {
    let audio = ensure_supported_input(&args.audio)?;
    let mut config = WhisperConfig {
        model: args.model,
        max_new_tokens: args.max_new_tokens,
        task: args.task.into(),
        language: if args.language.eq_ignore_ascii_case("auto") {
            None
        } else {
            Some(args.language)
        },
        ..WhisperConfig::default()
    };
    if let Some(cache_dir) = args.cache_dir {
        config.cache_dir = cache_dir;
    }

    let mut pipeline = WhisperPipeline::load(config)?;
    let result = pipeline.transcribe_file(audio)?;
    match args.format {
        OutputFormat::Text => println!("{}", result.text),
        OutputFormat::Json => println!("{}", serde_json::to_string_pretty(&result)?),
    }
    Ok(())
}

fn parse_whisper_model(value: &str) -> std::result::Result<WhisperModel, String> {
    value.parse::<WhisperModel>().map_err(|err| err.to_string())
}

fn init_tracing() {
    let env_filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
    tracing_subscriber::fmt()
        .with_env_filter(env_filter)
        .with_target(false)
        .init();
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn cli_definition_is_valid() {
        Cli::command().debug_assert();
    }

    #[test]
    fn parses_whisper_model_alias() {
        assert_eq!(
            parse_whisper_model("large-v3-turbo").unwrap(),
            WhisperModel::LargeV3Turbo
        );
    }
}
