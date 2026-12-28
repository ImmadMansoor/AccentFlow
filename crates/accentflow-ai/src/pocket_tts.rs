use std::collections::{HashMap, HashSet};
use std::f32::consts::PI;
use std::fs;
use std::path::Path;

use ndarray::{Array2, Array3, ArrayD, IxDyn};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::{DynValue, Tensor};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use safetensors::{Dtype, SafeTensors};
use sentencepiece_rust::SentencePieceProcessor;
use serde::Deserialize;
use thiserror::Error;

use crate::models::{lookup_audited_voice, pocket_voices_dir};
use crate::text_norm::normalize_for_tts;

pub const POCKET_TTS_SAMPLE_RATE: u32 = 24_000;
const TOKENS_PER_SEC_ESTIMATE: f32 = 3.0;
const GEN_SECONDS_PADDING: f32 = 2.0;
const ONSET_FADE_SAMPLES: usize = 120; // 5 ms @ 24 kHz

#[derive(Debug, Error)]
pub enum PocketTtsError {
    #[error("Filesystem error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Bundle JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Voice '{0}' is not in AccentFlow's audited commercial-safe allowlist")]
    VoiceNotAllowed(String),
    #[error("SentencePiece error: {0}")]
    Tokenizer(String),
    #[error("Safetensors error: {0}")]
    Safetensors(String),
    #[error("ONNX inference error: {0}")]
    Ort(String),
}

#[derive(Debug, Clone, Deserialize)]
struct StateEntry {
    #[allow(dead_code)]
    index: usize,
    input_name: String,
    #[allow(dead_code)]
    output_name: String,
    module: String,
    key: String,
    dtype: String,
    shape: Vec<usize>,
    fill: String,
}

#[derive(Debug, Clone, Deserialize)]
struct BundleMetadata {
    sample_rate: u32,
    frame_rate: f32,
    #[allow(dead_code)]
    samples_per_frame: usize,
    latent_dim: usize,
    conditioning_dim: usize,
    #[serde(default = "default_max_tokens")]
    max_token_per_chunk: usize,
    #[serde(default)]
    pad_with_spaces_for_short_inputs: bool,
    #[serde(default)]
    remove_semicolons: bool,
    #[serde(default)]
    model_recommended_frames_after_eos: Option<usize>,
    tokenizer_file: String,
    flow_lm_state_manifest: Vec<StateEntry>,
    mimi_state_manifest: Vec<StateEntry>,
}

fn default_max_tokens() -> usize {
    50
}

#[derive(Debug, Clone)]
enum StateTensor {
    F32(ArrayD<f32>),
    I64(ArrayD<i64>),
    Bool(ArrayD<bool>),
}

impl StateTensor {
    fn from_manifest(entry: &StateEntry) -> Self {
        let shape = IxDyn(&entry.shape);
        match entry.dtype.as_str() {
            "int64" => {
                let v = if entry.fill == "ones" { 1_i64 } else { 0_i64 };
                Self::I64(ArrayD::from_elem(shape, v))
            }
            "bool" => {
                let v = entry.fill == "ones";
                Self::Bool(ArrayD::from_elem(shape, v))
            }
            _ => {
                let v = match entry.fill.as_str() {
                    "nan" => f32::NAN,
                    "ones" => 1.0_f32,
                    _ => 0.0_f32,
                };
                Self::F32(ArrayD::from_elem(shape, v))
            }
        }
    }

    fn to_dyn_value(&self) -> Result<DynValue, PocketTtsError> {
        match self {
            Self::F32(arr) => {
                let shape: Vec<i64> = arr.shape().iter().map(|&d| d as i64).collect();
                let data: Vec<f32> = arr.iter().copied().collect();
                Tensor::from_array((shape, data))
                    .map(|t| t.into_dyn())
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))
            }
            Self::I64(arr) => {
                let shape: Vec<i64> = arr.shape().iter().map(|&d| d as i64).collect();
                let data: Vec<i64> = arr.iter().copied().collect();
                Tensor::from_array((shape, data))
                    .map(|t| t.into_dyn())
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))
            }
            Self::Bool(arr) => {
                let shape: Vec<i64> = arr.shape().iter().map(|&d| d as i64).collect();
                let data: Vec<bool> = arr.iter().copied().collect();
                Tensor::from_array((shape, data))
                    .map(|t| t.into_dyn())
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))
            }
        }
    }

    #[allow(dead_code)]
    fn extract_from_ort(val: &DynValue, dtype: &str) -> Result<Self, PocketTtsError> {
        match dtype {
            "int64" => {
                let (shape, data) = val
                    .try_extract_tensor::<i64>()
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
                let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
                let arr = ArrayD::from_shape_vec(IxDyn(&dims), data.to_vec())
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
                Ok(Self::I64(arr))
            }
            "bool" => {
                let (shape, data) = val
                    .try_extract_tensor::<bool>()
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
                let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
                let arr = ArrayD::from_shape_vec(IxDyn(&dims), data.to_vec())
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
                Ok(Self::Bool(arr))
            }
            _ => {
                let (shape, data) = val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
                let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
                let arr = ArrayD::from_shape_vec(IxDyn(&dims), data.to_vec())
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
                Ok(Self::F32(arr))
            }
        }
    }
}

/// Pure-Rust Kyutai Pocket TTS (`english_2026-04` INT8 ONNX) engine.
/// - ZERO voice cloning encoder (`mimi_encoder` physically absent)
/// - ZERO GPL `espeak-ng` (pure-Rust `sentencepiece_rust` + `text_norm`)
/// - Strictly audited commercial-safe CC0 / CC-BY-4.0 voice allowlist
/// - Capped at `intra_op_num_threads <= 4` to avoid x86 matmul thread oversubscription
pub struct PocketTtsEngine {
    meta: BundleMetadata,
    tokenizer: SentencePieceProcessor,
    text_conditioner: Session,
    flow_lm_main: Session,
    flow_lm_flow: Session,
    mimi_decoder: Session,
    voices_dir: std::path::PathBuf,
    voice_state_cache: HashMap<String, HashMap<String, StateTensor>>,
    temperature: f32,
    lsd_steps: usize,
}

impl PocketTtsEngine {
    pub fn load(env: &Environment, models_dir: &Path) -> Result<Self, PocketTtsError> {
        Self::load_with_overrides(env, models_dir, None, None)
    }

    /// Loads Pocket TTS with optional file-path overrides for `flow_lm_flow` and `mimi_decoder`
    /// so offline precision benchmarks can test scratch FP32 graphs without modifying installed models.
    pub fn load_with_overrides(
        env: &Environment,
        models_dir: &Path,
        flow_lm_flow_path: Option<&Path>,
        mimi_decoder_path: Option<&Path>,
    ) -> Result<Self, PocketTtsError> {
        let bundle_dir = crate::models::pocket_tts_dir(models_dir);
        let meta_str = fs::read_to_string(bundle_dir.join("bundle.json"))?;
        let meta: BundleMetadata = serde_json::from_str(&meta_str)?;

        let tokenizer = SentencePieceProcessor::open(bundle_dir.join(&meta.tokenizer_file))
            .map_err(|e| PocketTtsError::Tokenizer(e.to_string()))?;

        // Architecture v3.0 Rule: cap intra_op_num_threads <= 4 for autoregressive matmuls
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 4))
            .unwrap_or(4);

        let build_sess_path = |path: &Path| -> Result<Session, PocketTtsError> {
            Session::builder(env)
                .map_err(|e| PocketTtsError::Ort(e.to_string()))?
                .with_intra_threads(threads)
                .map_err(|e| PocketTtsError::Ort(e.to_string()))?
                .with_inter_threads(1)
                .map_err(|e| PocketTtsError::Ort(e.to_string()))?
                .commit_from_file(path)
                .map_err(|e| PocketTtsError::Ort(e.to_string()))
        };

        let text_conditioner = build_sess_path(&bundle_dir.join("text_conditioner.onnx"))?;
        let flow_lm_main = build_sess_path(&bundle_dir.join("flow_lm_main_int8.onnx"))?;
        let flow_default = bundle_dir.join("flow_lm_flow_int8.onnx");
        let mimi_default = bundle_dir.join("mimi_decoder_int8.onnx");
        let flow_lm_flow = build_sess_path(flow_lm_flow_path.unwrap_or(&flow_default))?;
        let mimi_decoder = build_sess_path(mimi_decoder_path.unwrap_or(&mimi_default))?;

        Ok(Self {
            meta,
            tokenizer,
            text_conditioner,
            flow_lm_main,
            flow_lm_flow,
            mimi_decoder,
            voices_dir: pocket_voices_dir(models_dir),
            voice_state_cache: HashMap::new(),
            temperature: 0.7,
            lsd_steps: 1,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.meta.sample_rate
    }

    /// Synthesizes normalized English text into 24,000 Hz mono float32 PCM using an audited voice.
    /// Studio default uses batch size 12 for maximum throughput.
    pub fn synthesize(
        &mut self,
        raw_text: &str,
        voice_id: &str,
        glossary: &[(String, String)],
    ) -> Result<(Vec<f32>, String), PocketTtsError> {
        let mut full_audio = Vec::new();
        let normalized =
            self.synthesize_streaming(raw_text, voice_id, glossary, 12, |chunk_24k| {
                full_audio.extend_from_slice(chunk_24k);
            })?;
        Ok((full_audio, normalized))
    }

    /// Stateful streaming synthesis (Fix C Experiment 3):
    /// Decodes Mimi audio incrementally in bounded latent batches (`mimi_batch_frames`, e.g. 4 frames
    /// = ~320 ms for live low-latency first audio, or 12 frames = ~960 ms for Studio) *during* the
    /// Flow-LM autoregressive loop while preserving exact zero-copy `mimi_state_vals` across batches.
    pub fn synthesize_streaming<F>(
        &mut self,
        raw_text: &str,
        voice_id: &str,
        glossary: &[(String, String)],
        mimi_batch_frames: usize,
        mut on_pcm_chunk: F,
    ) -> Result<String, PocketTtsError>
    where
        F: FnMut(&[f32]),
    {
        if lookup_audited_voice(voice_id).is_none() {
            return Err(PocketTtsError::VoiceNotAllowed(voice_id.to_string()));
        }

        let normalized = normalize_for_tts(raw_text, glossary);
        if normalized.trim().is_empty() {
            return Ok(normalized);
        }

        let base_voice_state = self.load_voice_state(voice_id)?;
        let chunks = self.split_into_chunks(&normalized)?;
        let batch_n = mimi_batch_frames.clamp(1, 24);

        for chunk in chunks {
            if chunk.trim().is_empty() {
                continue;
            }
            self.synthesize_chunk_streaming(
                &base_voice_state,
                &chunk,
                batch_n,
                None,
                &mut on_pcm_chunk,
            )?;
        }

        Ok(normalized)
    }

    /// Deterministic seeded variant of `synthesize_streaming` strictly for offline A/B benchmarking.
    /// Production callers must continue using `synthesize_streaming`.
    pub fn synthesize_streaming_with_seed<F>(
        &mut self,
        raw_text: &str,
        voice_id: &str,
        glossary: &[(String, String)],
        mimi_batch_frames: usize,
        seed: u64,
        mut on_pcm_chunk: F,
    ) -> Result<String, PocketTtsError>
    where
        F: FnMut(&[f32]),
    {
        if lookup_audited_voice(voice_id).is_none() {
            return Err(PocketTtsError::VoiceNotAllowed(voice_id.to_string()));
        }
        let normalized = normalize_for_tts(raw_text, glossary);
        if normalized.trim().is_empty() {
            return Ok(normalized);
        }
        let base_voice_state = self.load_voice_state(voice_id)?;
        let chunks = self.split_into_chunks(&normalized)?;
        let batch_n = mimi_batch_frames.clamp(1, 24);
        let mut seeded_rng = StdRng::seed_from_u64(seed);
        for chunk in chunks {
            if chunk.trim().is_empty() {
                continue;
            }
            self.synthesize_chunk_streaming(
                &base_voice_state,
                &chunk,
                batch_n,
                Some(&mut seeded_rng),
                &mut on_pcm_chunk,
            )?;
        }
        Ok(normalized)
    }

    /// Generates raw Flow-LM latent frames for a single text chunk (useful for comparing
    /// different Mimi streaming batch sizes against the exact same latent sequence).
    pub fn generate_chunk_latents(
        &mut self,
        raw_text: &str,
        voice_id: &str,
        glossary: &[(String, String)],
    ) -> Result<(Vec<Vec<f32>>, String), PocketTtsError> {
        if lookup_audited_voice(voice_id).is_none() {
            return Err(PocketTtsError::VoiceNotAllowed(voice_id.to_string()));
        }
        let normalized = normalize_for_tts(raw_text, glossary);
        if normalized.trim().is_empty() {
            return Ok((Vec::new(), normalized));
        }
        let base_voice_state = self.load_voice_state(voice_id)?;
        let chunks = self.split_into_chunks(&normalized)?;
        let mut all_latents = Vec::new();
        for chunk in chunks {
            if chunk.trim().is_empty() {
                continue;
            }
            self.run_flow_lm_for_chunk(&base_voice_state, &chunk, None, |lat| {
                all_latents.push(lat);
                Ok(())
            })?;
        }
        Ok((all_latents, normalized))
    }

    /// Deterministic seeded variant of `generate_chunk_latents` strictly for offline A/B benchmarking.
    /// Returns per-chunk latent sequences so callers preserve exact chunk-level Mimi state resets.
    pub fn generate_latents_chunked_with_seed(
        &mut self,
        raw_text: &str,
        voice_id: &str,
        glossary: &[(String, String)],
        seed: u64,
    ) -> Result<(Vec<Vec<Vec<f32>>>, String), PocketTtsError> {
        if lookup_audited_voice(voice_id).is_none() {
            return Err(PocketTtsError::VoiceNotAllowed(voice_id.to_string()));
        }
        let normalized = normalize_for_tts(raw_text, glossary);
        if normalized.trim().is_empty() {
            return Ok((Vec::new(), normalized));
        }
        let base_voice_state = self.load_voice_state(voice_id)?;
        let chunks = self.split_into_chunks(&normalized)?;
        let mut seeded_rng = StdRng::seed_from_u64(seed);
        let mut all_chunks = Vec::new();
        for chunk in chunks {
            if chunk.trim().is_empty() {
                continue;
            }
            let mut chunk_latents = Vec::new();
            self.run_flow_lm_for_chunk(
                &base_voice_state,
                &chunk,
                Some(&mut seeded_rng),
                |lat| {
                    chunk_latents.push(lat);
                    Ok(())
                },
            )?;
            all_chunks.push(chunk_latents);
        }
        Ok((all_chunks, normalized))
    }

    /// Decodes a pre-generated latent sequence through stateful Mimi in batches of `mimi_batch_frames`,
    /// emitting PCM incrementally via `on_pcm_chunk`.
    pub fn decode_latents_streaming<F>(
        &mut self,
        latents: &[Vec<f32>],
        mimi_batch_frames: usize,
        mut on_pcm_chunk: F,
    ) -> Result<(), PocketTtsError>
    where
        F: FnMut(&[f32]),
    {
        if latents.is_empty() {
            return Ok(());
        }
        let batch_n = mimi_batch_frames.clamp(1, 24);
        let mut mimi_state_vals = self.init_mimi_state()?;
        let mut first_emitted = true;
        for batch in latents.chunks(batch_n) {
            let mut pcm = self.run_mimi_batch(batch, &mut mimi_state_vals)?;
            if first_emitted {
                apply_onset_fade_in(&mut pcm);
                first_emitted = false;
            }
            if !pcm.is_empty() {
                on_pcm_chunk(&pcm);
            }
        }
        Ok(())
    }

    fn load_voice_state(
        &mut self,
        voice_id: &str,
    ) -> Result<HashMap<String, StateTensor>, PocketTtsError> {
        if let Some(cached) = self.voice_state_cache.get(voice_id) {
            return Ok(cached.clone());
        }

        let path = self.voices_dir.join(format!("{voice_id}.safetensors"));
        let bytes = fs::read(&path)?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| PocketTtsError::Safetensors(e.to_string()))?;

        // Organize tensors by module -> key
        let mut parsed: HashMap<String, HashMap<String, (Vec<usize>, StateTensor)>> =
            HashMap::new();
        for name in st.names() {
            let Some((module, key)) = name.split_once('/') else {
                continue;
            };
            let view = st
                .tensor(name)
                .map_err(|e| PocketTtsError::Safetensors(e.to_string()))?;
            let shape = view.shape().to_vec();
            let tensor = safetensor_view_to_state(&view)?;
            parsed
                .entry(module.to_string())
                .or_default()
                .insert(key.to_string(), (shape, tensor));
        }

        let mut state = init_state_map(&self.meta.flow_lm_state_manifest);
        for entry in &self.meta.flow_lm_state_manifest {
            let Some(mod_map) = parsed.get(&entry.module) else {
                continue;
            };
            let maybe_src = mod_map.get(&entry.key).map(|(_, t)| t.clone()).or_else(|| {
                if entry.key == "step" {
                    derive_step_tensor(mod_map)
                } else {
                    None
                }
            });
            if let Some(src) = maybe_src {
                let adapted = adapt_state_tensor(&src, entry);
                state.insert(entry.input_name.clone(), adapted);
            }
        }

        self.voice_state_cache
            .insert(voice_id.to_string(), state.clone());
        Ok(state)
    }

    fn prepare_prompt(&self, text: &str) -> (String, usize) {
        let mut s = text.trim().replace(['\n', '\r'], " ");
        while s.contains("  ") {
            s = s.replace("  ", " ");
        }
        if self.meta.remove_semicolons {
            s = s.replace(';', ",");
        }
        let word_count = s.split_whitespace().count();
        let guess = if word_count <= 4 { 3 } else { 1 };
        if self.meta.pad_with_spaces_for_short_inputs && word_count < 5 {
            s = format!("        {s}");
        }
        (s, guess)
    }

    /// Splits text into <= `max_token_per_chunk` (50) sentence/clause chunks so CALM never loops.
    fn split_into_chunks(&self, text: &str) -> Result<Vec<String>, PocketTtsError> {
        let (prepared, _) = self.prepare_prompt(text);
        let tokens = self
            .tokenizer
            .encode(&prepared)
            .map_err(|e| PocketTtsError::Tokenizer(e.to_string()))?;

        if tokens.len() <= self.meta.max_token_per_chunk {
            return Ok(vec![prepared]);
        }

        // Split on sentence punctuation first, then fallback to clause punctuation, then words
        let mut pieces = Vec::new();
        let mut cur = String::new();
        for ch in prepared.chars() {
            cur.push(ch);
            if matches!(ch, '.' | '!' | '?') {
                let t = cur.trim().to_string();
                if !t.is_empty() {
                    pieces.push(t);
                }
                cur.clear();
            }
        }
        if !cur.trim().is_empty() {
            pieces.push(cur.trim().to_string());
        }

        // Sub-split any sentence still > max_token_per_chunk
        let mut refined = Vec::new();
        let limit = self.meta.max_token_per_chunk.max(12);
        for p in pieces {
            let ids = self
                .tokenizer
                .encode(&p)
                .map_err(|e| PocketTtsError::Tokenizer(e.to_string()))?;
            if ids.len() <= limit {
                refined.push(p);
                continue;
            }
            // Split by comma/colon/dash or word count
            let words: Vec<&str> = p.split_whitespace().collect();
            let mut acc = String::new();
            for w in words {
                let cand = if acc.is_empty() {
                    w.to_string()
                } else {
                    format!("{acc} {w}")
                };
                let c_ids = self
                    .tokenizer
                    .encode(&cand)
                    .map_err(|e| PocketTtsError::Tokenizer(e.to_string()))?;
                if c_ids.len() > limit && !acc.is_empty() {
                    refined.push(acc);
                    acc = w.to_string();
                } else {
                    acc = cand;
                }
            }
            if !acc.is_empty() {
                refined.push(acc);
            }
        }

        // Pack small consecutive pieces up to `limit`
        let mut chunks = Vec::new();
        let mut current = String::new();
        let mut current_toks = 0usize;
        for seg in refined {
            let count = self
                .tokenizer
                .encode(&seg)
                .map(|v| v.len())
                .unwrap_or(10);
            if current.is_empty() {
                current = seg;
                current_toks = count;
            } else if current_toks + count <= limit {
                current.push(' ');
                current.push_str(&seg);
                current_toks += count;
            } else {
                chunks.push(current);
                current = seg;
                current_toks = count;
            }
        }
        if !current.is_empty() {
            chunks.push(current);
        }
        Ok(chunks)
    }

    fn init_mimi_state(&self) -> Result<HashMap<String, DynValue>, PocketTtsError> {
        let mut mimi_state_vals: HashMap<String, DynValue> =
            HashMap::with_capacity(self.meta.mimi_state_manifest.len());
        for entry in &self.meta.mimi_state_manifest {
            mimi_state_vals.insert(
                entry.input_name.clone(),
                StateTensor::from_manifest(entry).to_dyn_value()?,
            );
        }
        Ok(mimi_state_vals)
    }

    fn run_mimi_batch(
        &mut self,
        batch: &[Vec<f32>],
        mimi_state_vals: &mut HashMap<String, DynValue>,
    ) -> Result<Vec<f32>, PocketTtsError> {
        let frames_n = batch.len();
        let latent_dim = self.meta.latent_dim;
        let mut flat = Vec::with_capacity(frames_n * latent_dim);
        for frame in batch {
            flat.extend_from_slice(frame);
        }

        let mut inputs: Vec<(String, DynValue)> =
            Vec::with_capacity(self.meta.mimi_state_manifest.len() + 1);
        let lat_val = Tensor::from_array((vec![1_i64, frames_n as i64, latent_dim as i64], flat))
            .map_err(|e| PocketTtsError::Ort(e.to_string()))?
            .into_dyn();
        inputs.push(("latent".into(), lat_val));
        for entry in &self.meta.mimi_state_manifest {
            if let Some(st_val) = mimi_state_vals.remove(&entry.input_name) {
                inputs.push((entry.input_name.clone(), st_val));
            }
        }

        let mut outputs = self
            .mimi_decoder
            .run(inputs)
            .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
        let (_, pcm) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
        let chunk_out: Vec<f32> = pcm
            .iter()
            .map(|&s| if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 })
            .collect();

        for entry in &self.meta.mimi_state_manifest {
            if let Some(next_val) = outputs.remove(&entry.output_name) {
                mimi_state_vals.insert(entry.input_name.clone(), next_val);
            }
        }
        Ok(chunk_out)
    }

    fn synthesize_chunk_streaming<F>(
        &mut self,
        initial_voice_state: &HashMap<String, StateTensor>,
        chunk_text: &str,
        mimi_batch_frames: usize,
        mut seeded_rng: Option<&mut StdRng>,
        on_pcm_chunk: &mut F,
    ) -> Result<(), PocketTtsError>
    where
        F: FnMut(&[f32]),
    {
        let mut mimi_state_vals = self.init_mimi_state()?;
        let mut pending: Vec<Vec<f32>> = Vec::with_capacity(mimi_batch_frames);
        let mut first_emitted = true;

        // Run Flow-LM step-by-step and flush Mimi immediately every `mimi_batch_frames` latents!
        // Note: We run the Flow-LM steps directly here so `self.mimi_decoder` can borrow `&mut self` cleanly.
        let (prepared, guess) = self.prepare_prompt(chunk_text);
        let frames_after_eos = self
            .meta
            .model_recommended_frames_after_eos
            .unwrap_or(guess + 2);

        let token_ids: Vec<i64> = self
            .tokenizer
            .encode(&prepared)
            .map_err(|e| PocketTtsError::Tokenizer(e.to_string()))?
            .into_iter()
            .map(|id| id as i64)
            .collect();
        if token_ids.is_empty() {
            return Ok(());
        }

        let (text_emb_data, text_emb_shape) = {
            let tok_tensor =
                Tensor::from_array((vec![1_i64, token_ids.len() as i64], token_ids.clone()))
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
            let out = self
                .text_conditioner
                .run(ort::inputs!["token_ids" => tok_tensor])
                .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
            let (shape, data) = out[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
            let mut dims: Vec<i64> = shape.iter().copied().collect();
            if dims.len() == 2 {
                dims.insert(0, 1);
            }
            (data.to_vec(), dims)
        };

        let latent_dim = self.meta.latent_dim;
        let cond_dim = self.meta.conditioning_dim;

        let mut flow_state_vals: HashMap<String, DynValue> =
            HashMap::with_capacity(self.meta.flow_lm_state_manifest.len());
        for entry in &self.meta.flow_lm_state_manifest {
            let v = initial_voice_state
                .get(&entry.input_name)
                .ok_or_else(|| {
                    PocketTtsError::Ort(format!("Missing flow state {}", entry.input_name))
                })?
                .to_dyn_value()?;
            flow_state_vals.insert(entry.input_name.clone(), v);
        }

        {
            let mut inputs: Vec<(String, DynValue)> =
                Vec::with_capacity(self.meta.flow_lm_state_manifest.len() + 2);
            let empty_seq =
                Tensor::from_array((vec![1_i64, 0, latent_dim as i64], Vec::<f32>::new()))
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?
                    .into_dyn();
            let txt_val = Tensor::from_array((text_emb_shape, text_emb_data))
                .map_err(|e| PocketTtsError::Ort(e.to_string()))?
                .into_dyn();
            inputs.push(("sequence".into(), empty_seq));
            inputs.push(("text_embeddings".into(), txt_val));
            for entry in &self.meta.flow_lm_state_manifest {
                if let Some(st_val) = flow_state_vals.remove(&entry.input_name) {
                    inputs.push((entry.input_name.clone(), st_val));
                }
            }
            let mut outputs = self
                .flow_lm_main
                .run(inputs)
                .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
            for entry in &self.meta.flow_lm_state_manifest {
                if let Some(next_val) = outputs.remove(&entry.output_name) {
                    flow_state_vals.insert(entry.input_name.clone(), next_val);
                }
            }
        }

        let max_gen_sec = (token_ids.len() as f32 / TOKENS_PER_SEC_ESTIMATE) + GEN_SECONDS_PADDING;
        let frame_limit = ((max_gen_sec * self.meta.frame_rate).ceil() as usize).clamp(16, 400);
        let dt = 1.0_f32 / (self.lsd_steps as f32);
        let std_dev = self.temperature.max(0.0).sqrt();
        let mut thread_rng = if seeded_rng.is_none() {
            Some(rand::rng())
        } else {
            None
        };

        let mut curr_latent = vec![f32::NAN; latent_dim];
        let mut eos_step: Option<usize> = None;

        for step in 0..frame_limit {
            let (cond_data, cond_shape, eos_logit) = {
                let mut inputs: Vec<(String, DynValue)> =
                    Vec::with_capacity(self.meta.flow_lm_state_manifest.len() + 2);
                let seq_val =
                    Tensor::from_array((vec![1_i64, 1, latent_dim as i64], curr_latent.clone()))
                        .map_err(|e| PocketTtsError::Ort(e.to_string()))?
                        .into_dyn();
                let empty_txt =
                    Tensor::from_array((vec![1_i64, 0, cond_dim as i64], Vec::<f32>::new()))
                        .map_err(|e| PocketTtsError::Ort(e.to_string()))?
                        .into_dyn();
                inputs.push(("sequence".into(), seq_val));
                inputs.push(("text_embeddings".into(), empty_txt));
                for entry in &self.meta.flow_lm_state_manifest {
                    if let Some(st_val) = flow_state_vals.remove(&entry.input_name) {
                        inputs.push((entry.input_name.clone(), st_val));
                    }
                }
                let mut outputs = self
                    .flow_lm_main
                    .run(inputs)
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;

                let (c_shape, c_data) = outputs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
                let (_e_shape, e_data) = outputs[1]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
                let eos = e_data.first().copied().unwrap_or(-10.0);
                let c_dims: Vec<i64> = c_shape.iter().copied().collect();
                let c_vec = c_data.to_vec();

                for entry in &self.meta.flow_lm_state_manifest {
                    if let Some(next_val) = outputs.remove(&entry.output_name) {
                        flow_state_vals.insert(entry.input_name.clone(), next_val);
                    }
                }
                (c_vec, c_dims, eos)
            };

            if eos_logit > -4.0 && eos_step.is_none() {
                eos_step = Some(step);
            }
            if let Some(es) = eos_step {
                if step >= es + frames_after_eos {
                    break;
                }
            }

            let mut x = vec![0.0_f32; latent_dim];
            if std_dev > 0.0 {
                let mut i = 0;
                while i < latent_dim {
                    let (u1_raw, u2): (f32, f32) = if let Some(sr) = seeded_rng.as_deref_mut() {
                        (sr.random::<f32>(), sr.random::<f32>())
                    } else {
                        let tr = thread_rng.as_mut().unwrap();
                        (tr.random::<f32>(), tr.random::<f32>())
                    };
                    let u1 = u1_raw.clamp(1e-7, 1.0 - 1e-7);
                    let r = (-2.0 * u1.ln()).sqrt() * std_dev;
                    let theta = 2.0 * PI * u2;
                    x[i] = r * theta.cos();
                    if i + 1 < latent_dim {
                        x[i + 1] = r * theta.sin();
                    }
                    i += 2;
                }
            }

            for j in 0..self.lsd_steps {
                let s_val = (j as f32) / (self.lsd_steps as f32);
                let t_val = s_val + dt;
                let c_t = Tensor::from_array((cond_shape.clone(), cond_data.clone()))
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
                let s_t = Tensor::from_array((vec![1_i64, 1], vec![s_val]))
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
                let t_t = Tensor::from_array((vec![1_i64, 1], vec![t_val]))
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
                let x_t = Tensor::from_array((vec![1_i64, latent_dim as i64], x.clone()))
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;

                let f_out = self
                    .flow_lm_flow
                    .run(ort::inputs![
                        "c" => c_t,
                        "s" => s_t,
                        "t" => t_t,
                        "x" => x_t,
                    ])
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
                let (_, flow_data) = f_out[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
                for k in 0..latent_dim {
                    x[k] += flow_data[k] * dt;
                }
            }

            curr_latent = x.clone();
            pending.push(x);

            // Emit stateful Mimi PCM as soon as a bounded batch of latents is ready!
            if pending.len() >= mimi_batch_frames {
                let mut pcm = self.run_mimi_batch(&pending, &mut mimi_state_vals)?;
                pending.clear();
                if first_emitted {
                    apply_onset_fade_in(&mut pcm);
                    first_emitted = false;
                }
                if !pcm.is_empty() {
                    on_pcm_chunk(&pcm);
                }
            }
        }

        // Flush final partial latent batch once at EOS
        if !pending.is_empty() {
            let mut pcm = self.run_mimi_batch(&pending, &mut mimi_state_vals)?;
            pending.clear();
            if first_emitted {
                apply_onset_fade_in(&mut pcm);
            }
            if !pcm.is_empty() {
                on_pcm_chunk(&pcm);
            }
        }

        Ok(())
    }

    fn run_flow_lm_for_chunk<F>(
        &mut self,
        initial_voice_state: &HashMap<String, StateTensor>,
        chunk_text: &str,
        mut seeded_rng: Option<&mut StdRng>,
        mut on_latent: F,
    ) -> Result<(), PocketTtsError>
    where
        F: FnMut(Vec<f32>) -> Result<(), PocketTtsError>,
    {
        let (prepared, guess) = self.prepare_prompt(chunk_text);
        let frames_after_eos = self
            .meta
            .model_recommended_frames_after_eos
            .unwrap_or(guess + 2);

        let token_ids: Vec<i64> = self
            .tokenizer
            .encode(&prepared)
            .map_err(|e| PocketTtsError::Tokenizer(e.to_string()))?
            .into_iter()
            .map(|id| id as i64)
            .collect();
        if token_ids.is_empty() {
            return Ok(());
        }

        let (text_emb_data, text_emb_shape) = {
            let tok_tensor =
                Tensor::from_array((vec![1_i64, token_ids.len() as i64], token_ids.clone()))
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
            let out = self
                .text_conditioner
                .run(ort::inputs!["token_ids" => tok_tensor])
                .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
            let (shape, data) = out[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
            let mut dims: Vec<i64> = shape.iter().copied().collect();
            if dims.len() == 2 {
                dims.insert(0, 1);
            }
            (data.to_vec(), dims)
        };

        let latent_dim = self.meta.latent_dim;
        let cond_dim = self.meta.conditioning_dim;

        let mut flow_state_vals: HashMap<String, DynValue> =
            HashMap::with_capacity(self.meta.flow_lm_state_manifest.len());
        for entry in &self.meta.flow_lm_state_manifest {
            let v = initial_voice_state
                .get(&entry.input_name)
                .ok_or_else(|| {
                    PocketTtsError::Ort(format!("Missing flow state {}", entry.input_name))
                })?
                .to_dyn_value()?;
            flow_state_vals.insert(entry.input_name.clone(), v);
        }

        {
            let mut inputs: Vec<(String, DynValue)> =
                Vec::with_capacity(self.meta.flow_lm_state_manifest.len() + 2);
            let empty_seq =
                Tensor::from_array((vec![1_i64, 0, latent_dim as i64], Vec::<f32>::new()))
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?
                    .into_dyn();
            let txt_val = Tensor::from_array((text_emb_shape, text_emb_data))
                .map_err(|e| PocketTtsError::Ort(e.to_string()))?
                .into_dyn();
            inputs.push(("sequence".into(), empty_seq));
            inputs.push(("text_embeddings".into(), txt_val));
            for entry in &self.meta.flow_lm_state_manifest {
                if let Some(st_val) = flow_state_vals.remove(&entry.input_name) {
                    inputs.push((entry.input_name.clone(), st_val));
                }
            }
            let mut outputs = self
                .flow_lm_main
                .run(inputs)
                .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
            for entry in &self.meta.flow_lm_state_manifest {
                if let Some(next_val) = outputs.remove(&entry.output_name) {
                    flow_state_vals.insert(entry.input_name.clone(), next_val);
                }
            }
        }

        let max_gen_sec = (token_ids.len() as f32 / TOKENS_PER_SEC_ESTIMATE) + GEN_SECONDS_PADDING;
        let frame_limit = ((max_gen_sec * self.meta.frame_rate).ceil() as usize).clamp(16, 400);
        let dt = 1.0_f32 / (self.lsd_steps as f32);
        let std_dev = self.temperature.max(0.0).sqrt();
        let mut thread_rng = if seeded_rng.is_none() {
            Some(rand::rng())
        } else {
            None
        };

        let mut curr_latent = vec![f32::NAN; latent_dim];
        let mut eos_step: Option<usize> = None;

        for step in 0..frame_limit {
            let (cond_data, cond_shape, eos_logit) = {
                let mut inputs: Vec<(String, DynValue)> =
                    Vec::with_capacity(self.meta.flow_lm_state_manifest.len() + 2);
                let seq_val =
                    Tensor::from_array((vec![1_i64, 1, latent_dim as i64], curr_latent.clone()))
                        .map_err(|e| PocketTtsError::Ort(e.to_string()))?
                        .into_dyn();
                let empty_txt =
                    Tensor::from_array((vec![1_i64, 0, cond_dim as i64], Vec::<f32>::new()))
                        .map_err(|e| PocketTtsError::Ort(e.to_string()))?
                        .into_dyn();
                inputs.push(("sequence".into(), seq_val));
                inputs.push(("text_embeddings".into(), empty_txt));
                for entry in &self.meta.flow_lm_state_manifest {
                    if let Some(st_val) = flow_state_vals.remove(&entry.input_name) {
                        inputs.push((entry.input_name.clone(), st_val));
                    }
                }
                let mut outputs = self
                    .flow_lm_main
                    .run(inputs)
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;

                let (c_shape, c_data) = outputs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
                let (_e_shape, e_data) = outputs[1]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
                let eos = e_data.first().copied().unwrap_or(-10.0);
                let c_dims: Vec<i64> = c_shape.iter().copied().collect();
                let c_vec = c_data.to_vec();

                for entry in &self.meta.flow_lm_state_manifest {
                    if let Some(next_val) = outputs.remove(&entry.output_name) {
                        flow_state_vals.insert(entry.input_name.clone(), next_val);
                    }
                }
                (c_vec, c_dims, eos)
            };

            if eos_logit > -4.0 && eos_step.is_none() {
                eos_step = Some(step);
            }
            if let Some(es) = eos_step {
                if step >= es + frames_after_eos {
                    break;
                }
            }

            let mut x = vec![0.0_f32; latent_dim];
            if std_dev > 0.0 {
                let mut i = 0;
                while i < latent_dim {
                    let (u1_raw, u2): (f32, f32) = if let Some(sr) = seeded_rng.as_deref_mut() {
                        (sr.random::<f32>(), sr.random::<f32>())
                    } else {
                        let tr = thread_rng.as_mut().unwrap();
                        (tr.random::<f32>(), tr.random::<f32>())
                    };
                    let u1 = u1_raw.clamp(1e-7, 1.0 - 1e-7);
                    let r = (-2.0 * u1.ln()).sqrt() * std_dev;
                    let theta = 2.0 * PI * u2;
                    x[i] = r * theta.cos();
                    if i + 1 < latent_dim {
                        x[i + 1] = r * theta.sin();
                    }
                    i += 2;
                }
            }

            for j in 0..self.lsd_steps {
                let s_val = (j as f32) / (self.lsd_steps as f32);
                let t_val = s_val + dt;
                let c_t = Tensor::from_array((cond_shape.clone(), cond_data.clone()))
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
                let s_t = Tensor::from_array((vec![1_i64, 1], vec![s_val]))
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
                let t_t = Tensor::from_array((vec![1_i64, 1], vec![t_val]))
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
                let x_t = Tensor::from_array((vec![1_i64, latent_dim as i64], x.clone()))
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;

                let f_out = self
                    .flow_lm_flow
                    .run(ort::inputs![
                        "c" => c_t,
                        "s" => s_t,
                        "t" => t_t,
                        "x" => x_t,
                    ])
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
                let (_, flow_data) = f_out[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| PocketTtsError::Ort(e.to_string()))?;
                for k in 0..latent_dim {
                    x[k] += flow_data[k] * dt;
                }
            }

            curr_latent = x.clone();
            on_latent(x)?;
        }

        Ok(())
    }
}

fn init_state_map(manifest: &[StateEntry]) -> HashMap<String, StateTensor> {
    let mut map = HashMap::with_capacity(manifest.len());
    for entry in manifest {
        map.insert(entry.input_name.clone(), StateTensor::from_manifest(entry));
    }
    map
}

fn safetensor_view_to_state(view: &safetensors::tensor::TensorView<'_>) -> Result<StateTensor, PocketTtsError> {
    let shape = IxDyn(view.shape());
    let raw = view.data();
    match view.dtype() {
        Dtype::F32 => {
            let mut vals = Vec::with_capacity(raw.len() / 4);
            for chunk in raw.chunks_exact(4) {
                vals.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(StateTensor::F32(
                ArrayD::from_shape_vec(shape, vals)
                    .map_err(|e| PocketTtsError::Safetensors(e.to_string()))?,
            ))
        }
        Dtype::BF16 => {
            let mut vals = Vec::with_capacity(raw.len() / 2);
            for chunk in raw.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]) as u32;
                vals.push(f32::from_bits(bits << 16));
            }
            Ok(StateTensor::F32(
                ArrayD::from_shape_vec(shape, vals)
                    .map_err(|e| PocketTtsError::Safetensors(e.to_string()))?,
            ))
        }
        Dtype::F16 => {
            let mut vals = Vec::with_capacity(raw.len() / 2);
            for chunk in raw.chunks_exact(2) {
                vals.push(f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
            Ok(StateTensor::F32(
                ArrayD::from_shape_vec(shape, vals)
                    .map_err(|e| PocketTtsError::Safetensors(e.to_string()))?,
            ))
        }
        Dtype::I64 => {
            let mut vals = Vec::with_capacity(raw.len() / 8);
            for chunk in raw.chunks_exact(8) {
                vals.push(i64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]));
            }
            Ok(StateTensor::I64(
                ArrayD::from_shape_vec(shape, vals)
                    .map_err(|e| PocketTtsError::Safetensors(e.to_string()))?,
            ))
        }
        Dtype::I32 => {
            let mut vals = Vec::with_capacity(raw.len() / 4);
            for chunk in raw.chunks_exact(4) {
                vals.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as i64);
            }
            Ok(StateTensor::I64(
                ArrayD::from_shape_vec(shape, vals)
                    .map_err(|e| PocketTtsError::Safetensors(e.to_string()))?,
            ))
        }
        Dtype::BOOL => {
            let vals: Vec<bool> = raw.iter().map(|&b| b != 0).collect();
            Ok(StateTensor::Bool(
                ArrayD::from_shape_vec(shape, vals)
                    .map_err(|e| PocketTtsError::Safetensors(e.to_string()))?,
            ))
        }
        other => Err(PocketTtsError::Safetensors(format!(
            "Unsupported safetensors dtype: {other:?}"
        ))),
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x3FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign << 31);
        }
        let val = (frac as f32) * 2.0_f32.powi(-24);
        return if sign == 1 { -val } else { val };
    } else if exp == 31 {
        return if frac == 0 {
            if sign == 1 { f32::NEG_INFINITY } else { f32::INFINITY }
        } else {
            f32::NAN
        };
    }
    let f32_exp = (exp - 15 + 127) as u32;
    f32::from_bits((sign << 31) | (f32_exp << 23) | (frac << 13))
}

fn derive_step_tensor(
    mod_map: &HashMap<String, (Vec<usize>, StateTensor)>,
) -> Option<StateTensor> {
    if let Some((_, t)) = mod_map.get("step") {
        return Some(t.clone());
    }
    if let Some((_, t)) = mod_map.get("offset") {
        if !mod_map.contains_key("end_offset") {
            return Some(t.clone());
        }
    }
    if let Some((shape, _)) = mod_map.get("current_end") {
        let len = shape.first().copied().unwrap_or(0) as i64;
        return Some(StateTensor::I64(ArrayD::from_elem(IxDyn(&[1]), len)));
    }
    None
}

/// Mirrors `_adapt_state_tensor` in `pocket_tts_onnx.py` (exact shape copy/reshape/slice fill).
fn adapt_state_tensor(src: &StateTensor, entry: &StateEntry) -> StateTensor {
    let mut target = StateTensor::from_manifest(entry);
    let target_shape = &entry.shape;

    match (&mut target, src) {
        (StateTensor::F32(dst), StateTensor::F32(s)) => {
            if s.shape() == target_shape.as_slice() {
                *dst = s.clone();
            } else if s.len() == dst.len() {
                if let Ok(r) = s.clone().into_shape_with_order(IxDyn(target_shape)) {
                    *dst = r;
                }
            } else if s.ndim() == dst.ndim() && s.len() > 0 && dst.len() > 0 {
                copy_overlapping_f32(dst, s);
            }
        }
        (StateTensor::I64(dst), StateTensor::I64(s)) => {
            if s.shape() == target_shape.as_slice() {
                *dst = s.clone();
            } else if s.len() == dst.len() {
                if let Ok(r) = s.clone().into_shape_with_order(IxDyn(target_shape)) {
                    *dst = r;
                }
            }
        }
        (StateTensor::Bool(dst), StateTensor::Bool(s)) => {
            if s.shape() == target_shape.as_slice() {
                *dst = s.clone();
            } else if s.len() == dst.len() {
                if let Ok(r) = s.clone().into_shape_with_order(IxDyn(target_shape)) {
                    *dst = r;
                }
            }
        }
        _ => {}
    }

    target
}

fn copy_overlapping_f32(dst: &mut ArrayD<f32>, src: &ArrayD<f32>) {
    let ndim = dst.ndim();
    let limits: Vec<usize> = (0..ndim)
        .map(|d| dst.shape()[d].min(src.shape()[d]))
        .collect();
    if limits.contains(&0) {
        return;
    }

    // Iterate over overlapping coordinates cleanly for arbitrary rank (e.g. 5D KV cache [2, 1, T, 16, 64])
    let mut idx = vec![0usize; ndim];
    loop {
        dst[IxDyn(&idx)] = src[IxDyn(&idx)];
        let mut dim = ndim;
        while dim > 0 {
            dim -= 1;
            idx[dim] += 1;
            if idx[dim] < limits[dim] {
                break;
            }
            idx[dim] = 0;
            if dim == 0 {
                return;
            }
        }
    }
}

fn apply_onset_fade_in(pcm: &mut [f32]) {
    let n = pcm.len().min(ONSET_FADE_SAMPLES);
    for (i, s) in pcm.iter_mut().take(n).enumerate() {
        let w = 0.5 * (1.0 - (PI * i as f32 / n as f32).cos());
        *s *= w;
    }
}

// Keep unused imports clean for ndarray helpers
#[allow(dead_code)]
fn _keep_ndarray_types(_: Option<Array2<f32>>, _: Option<Array3<f32>>, _: Option<HashSet<usize>>) {}
