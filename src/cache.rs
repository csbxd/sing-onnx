use std::path::PathBuf;

use directories::ProjectDirs;

pub fn default_cache_dir() -> PathBuf {
    ProjectDirs::from("io", "csbxd", "sing-onnx")
        .map(|dirs| dirs.cache_dir().to_path_buf())
        .unwrap_or_else(|| PathBuf::from(".sing-onnx-cache"))
}
