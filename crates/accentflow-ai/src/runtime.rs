use std::path::Path;
use std::sync::OnceLock;

use ort::environment::Environment;
use thiserror::Error;

use crate::models::ort_dll_path;

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error("ONNX Runtime DLL not found at {0}. Download the Phase 2 model pack first.")]
    DllMissing(String),
    #[error("ONNX Runtime initialization failed: {0}")]
    InitFailed(String),
}

/// Initializes the single unified ONNX Runtime (`ort` `load-dynamic`) from our explicit app-local
/// `models/runtime/onnxruntime.dll` path — completely immune to Windows System32 DLL hijacking.
pub fn ensure_ort_initialized(models_dir: &Path) -> Result<Environment, RuntimeError> {
    let dll = ort_dll_path(models_dir);
    if !dll.exists() {
        return Err(RuntimeError::DllMissing(dll.to_string_lossy().to_string()));
    }

    let res = ORT_ENV.get_or_init(|| {
        let env = ort::init_from(&dll)
            .map_err(|e| e.to_string())?
            .with_name("accentflow-ort")
            .build()
            .map_err(|e| e.to_string())?;
        Ok(env)
    });

    match res {
        Ok(env) => Ok(env.clone()),
        Err(msg) => Err(RuntimeError::InitFailed(msg.clone())),
    }
}
