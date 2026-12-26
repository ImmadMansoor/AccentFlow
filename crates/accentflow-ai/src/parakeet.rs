use std::collections::HashSet;
use std::fs;
use std::path::Path;

use accentflow_protocol::{TranscriptSegment, TranscriptWord};
use ndarray::{Array1, Array2, Array3};
use ort::session::Session;
use ort::value::TensorRef;
use ort::environment::Environment;
use serde::Deserialize;
use thiserror::Error;

use crate::media::ASR_SAMPLE_RATE;
use crate::vad::SpeechChunk;

/// TDT duration bins for NVIDIA Parakeet-TDT 0.6B v2.
const TDT_DURATIONS: [usize; 5] = [0, 1, 2, 3, 4];
const MAX_SYMBOLS_PER_STEP: usize = 10;
const LOW_CONFIDENCE_THRESHOLD: f32 = 0.72;

#[derive(Debug, Error)]
pub enum ParakeetError {
    #[error("Filesystem error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Config JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("ONNX inference error: {0}")]
    Ort(String),
    #[error("Invalid vocab.txt: {0}")]
    Vocab(String),
}

#[derive(Debug, Deserialize)]
struct ParakeetConfig {
    #[serde(default = "default_subsampling")]
    subsampling_factor: usize,
    #[serde(default = "default_dec_layers")]
    decoder_layers: usize,
    #[serde(default = "default_dec_hidden")]
    decoder_hidden_size: usize,
}

fn default_subsampling() -> usize {
    8
}
fn default_dec_layers() -> usize {
    2
}
fn default_dec_hidden() -> usize {
    640
}

#[derive(Debug, Clone)]
pub struct ParakeetVocab {
    pub tokens: Vec<String>,
    pub blank_id: usize,
}

impl ParakeetVocab {
    pub fn parse(content: &str) -> Result<Self, ParakeetError> {
        let mut entries: Vec<(usize, String)> = Vec::new();
        for (line_idx, raw_line) in content.lines().enumerate() {
            let line = raw_line.trim_end_matches('\r');
            if line.is_empty() {
                continue;
            }
            if let Some((tok, id_str)) = line.rsplit_once(' ') {
                if let Ok(id) = id_str.trim().parse::<usize>() {
                    entries.push((id, tok.to_string()));
                    continue;
                }
            }
            entries.push((line_idx, line.to_string()));
        }

        if entries.is_empty() {
            return Err(ParakeetError::Vocab("vocab.txt is empty".into()));
        }
        let max_id = entries.iter().map(|(id, _)| *id).max().unwrap_or(0);
        let mut tokens = vec![String::new(); max_id + 1];
        for (id, tok) in entries {
            tokens[id] = tok;
        }
        let blank_id = tokens
            .iter()
            .position(|t| t == "<blk>")
            .unwrap_or(tokens.len() - 1);

        Ok(Self { tokens, blank_id })
    }
}

#[derive(Debug, Clone)]
struct EmittedToken {
    token_id: usize,
    start_frame: usize,
    duration_frames: usize,
    confidence: f32,
}

/// Pure-Rust `ort` runner for NVIDIA Parakeet-TDT 0.6B v2 INT8 (`nemo128` + `encoder` + `decoder_joint`).
/// ZERO `parakeet-rs`, ZERO `onig_sys`/LLVM, ZERO `esaxx-rs`!
pub struct ParakeetTdtEngine {
    preprocessor: Session,
    encoder: Session,
    decoder_joint: Session,
    vocab: ParakeetVocab,
    config: ParakeetConfig,
    frame_sec: f32,
}

impl ParakeetTdtEngine {
    pub fn load(env: &Environment, model_dir: &Path) -> Result<Self, ParakeetError> {
        let cfg_str = fs::read_to_string(model_dir.join("config.json"))?;
        let config: ParakeetConfig = serde_json::from_str(&cfg_str)?;

        let vocab_str = fs::read_to_string(model_dir.join("vocab.txt"))?;
        let vocab = ParakeetVocab::parse(&vocab_str)?;

        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 6))
            .unwrap_or(4);

        let preprocessor = Session::builder(env)
            .map_err(|e| ParakeetError::Ort(e.to_string()))?
            .with_intra_threads(2)
            .map_err(|e| ParakeetError::Ort(e.to_string()))?
            .commit_from_file(model_dir.join("nemo128.onnx"))
            .map_err(|e| ParakeetError::Ort(e.to_string()))?;

        let encoder = Session::builder(env)
            .map_err(|e| ParakeetError::Ort(e.to_string()))?
            .with_intra_threads(threads)
            .map_err(|e| ParakeetError::Ort(e.to_string()))?
            .commit_from_file(model_dir.join("encoder-model.int8.onnx"))
            .map_err(|e| ParakeetError::Ort(e.to_string()))?;

        let decoder_joint = Session::builder(env)
            .map_err(|e| ParakeetError::Ort(e.to_string()))?
            .with_intra_threads(2)
            .map_err(|e| ParakeetError::Ort(e.to_string()))?
            .commit_from_file(model_dir.join("decoder_joint-model.int8.onnx"))
            .map_err(|e| ParakeetError::Ort(e.to_string()))?;

        // NeMo mel hop = 160 samples @ 16 kHz (0.010 s) * subsampling_factor (8) = 0.080 s/frame
        let frame_sec = (160.0 / ASR_SAMPLE_RATE as f32) * (config.subsampling_factor as f32);

        Ok(Self {
            preprocessor,
            encoder,
            decoder_joint,
            vocab,
            config,
            frame_sec,
        })
    }

    /// Transcribes a single `<= 20 s` VAD speech chunk and returns a stitched `TranscriptSegment`
    /// with global word timestamps and per-word confidence + Indian-English/tech glossary flags.
    pub fn transcribe_chunk(
        &mut self,
        segment_id: usize,
        chunk: &SpeechChunk,
        audio_16k: &[f32],
        glossary_watchwords: &HashSet<String>,
    ) -> Result<Option<TranscriptSegment>, ParakeetError> {
        let slice = &audio_16k[chunk.start_sample..chunk.end_sample];
        if slice.len() < 400 {
            return Ok(None);
        }

        // 1. Preprocessor: waveforms [1, N] + waveforms_lens [1] -> features [1, 128, T_mel], features_lens [1]
        let wav_arr = Array2::from_shape_vec((1, slice.len()), slice.to_vec())
            .map_err(|e| ParakeetError::Ort(e.to_string()))?;
        let wav_len = Array1::from_vec(vec![slice.len() as i64]);

        let (features_vec, feat_dims, feat_len) = {
            let wav_t = TensorRef::from_array_view(wav_arr.view())
                .map_err(|e| ParakeetError::Ort(e.to_string()))?;
            let len_t = TensorRef::from_array_view(wav_len.view())
                .map_err(|e| ParakeetError::Ort(e.to_string()))?;

            let pre_in0 = self
                .preprocessor
                .inputs()
                .first()
                .map(|i| i.name().to_string())
                .unwrap_or_else(|| "waveforms".into());
            let pre_in1 = self
                .preprocessor
                .inputs()
                .get(1)
                .map(|i| i.name().to_string())
                .unwrap_or_else(|| "waveforms_lens".into());

            let pre_out = self
                .preprocessor
                .run(ort::inputs![pre_in0.as_str() => wav_t, pre_in1.as_str() => len_t])
                .map_err(|e| ParakeetError::Ort(e.to_string()))?;

            let (shape, data) = pre_out[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| ParakeetError::Ort(e.to_string()))?;
            let (_lshape, ldata) = pre_out[1]
                .try_extract_tensor::<i64>()
                .map_err(|e| ParakeetError::Ort(e.to_string()))?;
            let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            (data.to_vec(), dims, ldata[0])
        };

        if feat_dims.len() != 3 || feat_len <= 0 {
            return Ok(None);
        }

        // 2. Encoder: audio_signal [1, 128, T_mel] + length [1] -> outputs [1, 1024, T_enc], encoded_lengths [1]
        let feat_arr = Array3::from_shape_vec((feat_dims[0], feat_dims[1], feat_dims[2]), features_vec)
            .map_err(|e| ParakeetError::Ort(e.to_string()))?;
        let feat_len_arr = Array1::from_vec(vec![feat_len]);

        let (enc_data, enc_dims, enc_len) = {
            let sig_t = TensorRef::from_array_view(feat_arr.view())
                .map_err(|e| ParakeetError::Ort(e.to_string()))?;
            let len_t = TensorRef::from_array_view(feat_len_arr.view())
                .map_err(|e| ParakeetError::Ort(e.to_string()))?;

            let enc_in0 = self
                .encoder
                .inputs()
                .first()
                .map(|i| i.name().to_string())
                .unwrap_or_else(|| "audio_signal".into());
            let enc_in1 = self
                .encoder
                .inputs()
                .get(1)
                .map(|i| i.name().to_string())
                .unwrap_or_else(|| "length".into());

            let enc_out = self
                .encoder
                .run(ort::inputs![enc_in0.as_str() => sig_t, enc_in1.as_str() => len_t])
                .map_err(|e| ParakeetError::Ort(e.to_string()))?;

            let (shape, data) = enc_out[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| ParakeetError::Ort(e.to_string()))?;
            let (_lshape, ldata) = enc_out[1]
                .try_extract_tensor::<i64>()
                .map_err(|e| ParakeetError::Ort(e.to_string()))?;
            let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            (data.to_vec(), dims, ldata[0] as usize)
        };

        if enc_dims.len() != 3 || enc_len == 0 {
            return Ok(None);
        }

        // enc_dims is [1, hidden_dim (1024), T_enc]
        let hidden_dim = enc_dims[1];
        let total_t = enc_dims[2];
        let valid_t = enc_len.min(total_t);

        // 3. Greedy TDT Decode Loop
        let emitted = self.tdt_greedy_decode(&enc_data, hidden_dim, total_t, valid_t)?;
        if emitted.is_empty() {
            return Ok(None);
        }

        // 4. Reconstruct words with global timestamps & confidence/glossary flagging
        let words = reconstruct_words(
            &emitted,
            &self.vocab,
            chunk.start_sec,
            self.frame_sec,
            glossary_watchwords,
        );
        if words.is_empty() {
            return Ok(None);
        }

        let text = words
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let avg_confidence =
            words.iter().map(|w| w.confidence).sum::<f32>() / (words.len() as f32);
        let flagged_count = words.iter().filter(|w| w.flagged).count();
        let seg_start = words.first().map(|w| w.start_sec).unwrap_or(chunk.start_sec);
        let seg_end = words.last().map(|w| w.end_sec).unwrap_or(chunk.end_sec);

        Ok(Some(TranscriptSegment {
            id: segment_id,
            start_sec: seg_start,
            end_sec: seg_end,
            original_text: text.clone(),
            text,
            avg_confidence,
            flagged_count,
            words,
        }))
    }

    fn tdt_greedy_decode(
        &mut self,
        enc_data: &[f32],
        hidden_dim: usize,
        total_t: usize,
        valid_t: usize,
    ) -> Result<Vec<EmittedToken>, ParakeetError> {
        let dec_layers = self.config.decoder_layers;
        let dec_hidden = self.config.decoder_hidden_size;
        let vocab_size = self.vocab.tokens.len();
        let blank_id = self.vocab.blank_id;

        let in_names: Vec<String> = self
            .decoder_joint
            .inputs()
            .iter()
            .map(|i| i.name().to_string())
            .collect();

        let n_enc = in_names
            .first()
            .cloned()
            .unwrap_or_else(|| "encoder_outputs".into());
        let n_tgt = in_names
            .get(1)
            .cloned()
            .unwrap_or_else(|| "targets".into());
        let n_tlen = in_names
            .get(2)
            .cloned()
            .unwrap_or_else(|| "target_length".into());
        let n_s1 = in_names
            .get(3)
            .cloned()
            .unwrap_or_else(|| "input_states_1".into());
        let n_s2 = in_names
            .get(4)
            .cloned()
            .unwrap_or_else(|| "input_states_2".into());

        let mut state1 = Array3::<f32>::zeros((dec_layers, 1, dec_hidden));
        let mut state2 = Array3::<f32>::zeros((dec_layers, 1, dec_hidden));
        let mut enc_frame = Array3::<f32>::zeros((1, hidden_dim, 1));
        let mut target_arr = Array2::<i32>::from_elem((1, 1), blank_id as i32);
        let target_len_arr = Array1::<i32>::from_vec(vec![1_i32]);

        let mut emitted = Vec::new();
        let mut t = 0usize;
        let mut symbols_at_t = 0usize;

        while t < valid_t {
            // Extract encoder slice at time step t: enc_data is [1, hidden_dim, total_t]
            for h in 0..hidden_dim {
                enc_frame[[0, h, 0]] = enc_data[h * total_t + t];
            }

            let enc_t = TensorRef::from_array_view(enc_frame.view())
                .map_err(|e| ParakeetError::Ort(e.to_string()))?;
            let tgt_t = TensorRef::from_array_view(target_arr.view())
                .map_err(|e| ParakeetError::Ort(e.to_string()))?;
            let tlen_t = TensorRef::from_array_view(target_len_arr.view())
                .map_err(|e| ParakeetError::Ort(e.to_string()))?;
            let s1_t = TensorRef::from_array_view(state1.view())
                .map_err(|e| ParakeetError::Ort(e.to_string()))?;
            let s2_t = TensorRef::from_array_view(state2.view())
                .map_err(|e| ParakeetError::Ort(e.to_string()))?;

            let outputs = self
                .decoder_joint
                .run(ort::inputs![
                    n_enc.as_str() => enc_t,
                    n_tgt.as_str() => tgt_t,
                    n_tlen.as_str() => tlen_t,
                    n_s1.as_str() => s1_t,
                    n_s2.as_str() => s2_t,
                ])
                .map_err(|e| ParakeetError::Ort(e.to_string()))?;

            let (_out_shape, logits) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| ParakeetError::Ort(e.to_string()))?;

            if logits.len() < vocab_size {
                return Err(ParakeetError::Ort(format!(
                    "Unexpected decoder logits size {} < vocab {}",
                    logits.len(),
                    vocab_size
                )));
            }

            let token_logits = &logits[..vocab_size];
            let (best_tok, confidence) = argmax_and_softmax_prob(token_logits);

            // Duration head logits sit right after vocab logits (5 bins: [0, 1, 2, 3, 4])
            let dur_logits = &logits[vocab_size..];
            let dur_idx = if !dur_logits.is_empty() {
                argmax_index(dur_logits).min(TDT_DURATIONS.len() - 1)
            } else {
                1
            };
            let dur_step = TDT_DURATIONS[dur_idx];

            if best_tok != blank_id {
                // Commit new LSTM states & last non-blank token
                let out_s1_idx = if outputs.len() >= 4 { 2 } else { 1 };
                let out_s2_idx = if outputs.len() >= 4 { 3 } else { 2 };

                if let Ok((_, s1_data)) = outputs[out_s1_idx].try_extract_tensor::<f32>() {
                    if s1_data.len() == state1.len() {
                        state1.as_slice_mut().unwrap().copy_from_slice(s1_data);
                    }
                }
                if let Ok((_, s2_data)) = outputs[out_s2_idx].try_extract_tensor::<f32>() {
                    if s2_data.len() == state2.len() {
                        state2.as_slice_mut().unwrap().copy_from_slice(s2_data);
                    }
                }
                target_arr[[0, 0]] = best_tok as i32;

                emitted.push(EmittedToken {
                    token_id: best_tok,
                    start_frame: t,
                    duration_frames: dur_step.max(1),
                    confidence,
                });

                if dur_step == 0 {
                    symbols_at_t += 1;
                    if symbols_at_t >= MAX_SYMBOLS_PER_STEP {
                        t += 1;
                        symbols_at_t = 0;
                    }
                } else {
                    t += dur_step;
                    symbols_at_t = 0;
                }
            } else {
                t += dur_step.max(1);
                symbols_at_t = 0;
            }
        }

        Ok(emitted)
    }
}

fn argmax_index(slice: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in slice.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx
}

fn argmax_and_softmax_prob(slice: &[f32]) -> (usize, f32) {
    let best_idx = argmax_index(slice);
    let max_v = slice[best_idx];
    let mut denom = 0.0_f32;
    for &v in slice {
        denom += (v - max_v).exp();
    }
    let prob = if denom > 0.0 { 1.0 / denom } else { 0.0 };
    (best_idx, prob.clamp(0.0, 1.0))
}

/// Default Indian-English & technical glossary watchwords highlighted for 1-click user verification.
pub fn default_watchwords() -> HashSet<String> {
    [
        "lakh",
        "lakhs",
        "crore",
        "crores",
        "upi",
        "api",
        "sql",
        "k8s",
        "kubernetes",
        "bengaluru",
        "hyderabad",
        "mumbai",
        "rupees",
        "achha",
        "dekho",
        "basically",
        "actually",
    ]
    .into_iter()
    .map(String::from)
    .collect()
}

fn reconstruct_words(
    emitted: &[EmittedToken],
    vocab: &ParakeetVocab,
    chunk_offset_sec: f32,
    frame_sec: f32,
    watchwords: &HashSet<String>,
) -> Vec<TranscriptWord> {
    let mut words: Vec<TranscriptWord> = Vec::new();

    let mut cur_text = String::new();
    let mut cur_start = 0.0_f32;
    let mut cur_end = 0.0_f32;
    let mut cur_conf_sum = 0.0_f32;
    let mut cur_tok_count = 0usize;

    let flush = |words: &mut Vec<TranscriptWord>,
                 text: &mut String,
                 start: f32,
                 end: f32,
                 conf_sum: f32,
                 count: usize| {
        let trimmed = text.trim().to_string();
        if trimmed.is_empty() || count == 0 {
            text.clear();
            return;
        }
        let conf = (conf_sum / count as f32).clamp(0.0, 1.0);
        let clean_lower: String = trimmed
            .chars()
            .filter(|c| c.is_alphanumeric())
            .collect::<String>()
            .to_lowercase();

        let (flagged, flag_reason) = if conf < LOW_CONFIDENCE_THRESHOLD {
            (
                true,
                Some(format!("Low ASR confidence ({:.0}%)", conf * 100.0)),
            )
        } else if watchwords.contains(&clean_lower) {
            (true, Some("Indian-English / Tech Glossary Check".into()))
        } else {
            (false, None)
        };

        words.push(TranscriptWord {
            text: trimmed,
            start_sec: start,
            end_sec: end.max(start + 0.04),
            confidence: conf,
            flagged,
            flag_reason,
        });
        text.clear();
    };

    for tok in emitted {
        let piece = vocab
            .tokens
            .get(tok.token_id)
            .map(String::as_str)
            .unwrap_or("");
        if piece.is_empty() || piece == "<unk>" || piece == "<blk>" {
            continue;
        }

        let t_start = chunk_offset_sec + (tok.start_frame as f32 * frame_sec);
        let t_end =
            chunk_offset_sec + ((tok.start_frame + tok.duration_frames) as f32 * frame_sec);

        let starts_word = piece.starts_with('\u{2581}') || piece.starts_with(' ');
        let clean_piece = piece.trim_start_matches('\u{2581}').trim_start_matches(' ');

        if starts_word && !cur_text.is_empty() {
            flush(
                &mut words,
                &mut cur_text,
                cur_start,
                cur_end,
                cur_conf_sum,
                cur_tok_count,
            );
            cur_conf_sum = 0.0;
            cur_tok_count = 0;
        }

        if cur_text.is_empty() {
            cur_start = t_start;
        }
        cur_text.push_str(clean_piece);
        cur_end = t_end;
        cur_conf_sum += tok.confidence;
        cur_tok_count += 1;
    }

    flush(
        &mut words,
        &mut cur_text,
        cur_start,
        cur_end,
        cur_conf_sum,
        cur_tok_count,
    );

    words
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_parakeet_vocab_and_finds_blank_1024() {
        let sample = "<unk> 0\n\u{2581}Hello 1\n\u{2581}UPI 2\n<blk> 3\n";
        let vocab = ParakeetVocab::parse(sample).unwrap();
        assert_eq!(vocab.blank_id, 3);
        assert_eq!(vocab.tokens[1], "\u{2581}Hello");
    }

    #[test]
    fn reconstructs_words_with_global_timestamps_and_flags() {
        let sample = "<unk> 0\n\u{2581}Hello 1\n\u{2581}U 2\nPI 3\n<blk> 4\n";
        let vocab = ParakeetVocab::parse(sample).unwrap();
        let emitted = vec![
            EmittedToken {
                token_id: 1,
                start_frame: 0,
                duration_frames: 2,
                confidence: 0.95,
            },
            EmittedToken {
                token_id: 2,
                start_frame: 2,
                duration_frames: 1,
                confidence: 0.90,
            },
            EmittedToken {
                token_id: 3,
                start_frame: 3,
                duration_frames: 2,
                confidence: 0.88,
            },
        ];
        let words = reconstruct_words(&emitted, &vocab, 10.0, 0.08, &default_watchwords());
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].text, "Hello");
        assert!((words[0].start_sec - 10.0).abs() < 0.001);
        assert!(!words[0].flagged);
        assert_eq!(words[1].text, "UPI");
        assert!(words[1].flagged);
    }
}
