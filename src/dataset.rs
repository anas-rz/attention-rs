//! AutoTransformer Data Standard (`ATDS` v1): a universal, language-agnostic `.safetensors` +
//! `manifest.json` dataset format for training, testing, and fine-tuning attention models in Rust
//! (or exporting from Python / Google Colab).
//!
//! # Directory layout
//!
//! ```text
//! my_dataset/
//!   manifest.json          # schema version, modality, shapes, split filenames, label names
//!   train.safetensors      # standardized tensor keys for the modality
//!   val.safetensors        # optional validation split
//!   test.safetensors       # optional test split
//! ```
//!
//! # Standardized tensor keys by modality
//!
//! | Modality | Required input tensor(s) | Target tensor | Optional |
//! |---|---|---|---|
//! | `text` | `input_ids`: `(N, seq)` `U32` | `targets`: `(N, seq)` `U32` (LM) or `labels`: `(N,)` `U32` (cls) | `attention_mask`: `(N, seq)` `U8` |
//! | `image` | `pixels`: `(N, C, H, W)` `F32` | `labels`: `(N,)` `U32` or `targets`: `(N, out)` `F32` | — |
//! | `audio` | `spectrograms`: `(N, n_mels, frames)` `F32` | `labels`: `(N,)` `U32` or `targets`: `(N, out)` `F32` | — |
//! | `video` | `frames`: `(N, T, C, H, W)` `F32` | `labels`: `(N,)` `U32` | — |
//! | `multimodal` | `stream_a`: `(N, seq_a, dim_a)` `F32` + `stream_b`: `(N, seq_b, dim_b)` `F32` | `labels`: `(N,)` `U32` or `targets`: `(N, out)` `F32` | `mask_a`, `mask_b`: `U8` |

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Result, Tensor, bail};
use safetensors::SafeTensors;
use serde_json::{Map, Value, json};

pub const ATDS_SCHEMA_VERSION: &str = "atds-v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Modality {
    Text,
    Image,
    Audio,
    Video,
    Multimodal,
}

impl Modality {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Image => "image",
            Self::Audio => "audio",
            Self::Video => "video",
            Self::Multimodal => "multimodal",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "text" => Ok(Self::Text),
            "image" | "vision" => Ok(Self::Image),
            "audio" => Ok(Self::Audio),
            "video" => Ok(Self::Video),
            "multimodal" | "mmdit" => Ok(Self::Multimodal),
            other => bail!("unknown ATDS modality '{other}'"),
        }
    }
}

/// Metadata written to `manifest.json` inside an ATDS v1 dataset directory.
#[derive(Debug, Clone)]
pub struct DataManifest {
    pub schema: String,
    pub name: String,
    pub modality: Modality,
    pub task: String,
    pub num_classes: Option<usize>,
    pub vocab_size: Option<usize>,
    pub splits: HashMap<String, String>,
    pub extra: Map<String, Value>,
}

impl DataManifest {
    pub fn new(name: impl Into<String>, modality: Modality, task: impl Into<String>) -> Self {
        let mut splits = HashMap::new();
        splits.insert("train".into(), "train.safetensors".into());
        Self {
            schema: ATDS_SCHEMA_VERSION.into(),
            name: name.into(),
            modality,
            task: task.into(),
            num_classes: None,
            vocab_size: None,
            splits,
            extra: Map::new(),
        }
    }

    pub fn to_json_value(&self) -> Value {
        let splits_map: Map<String, Value> = self
            .splits
            .iter()
            .map(|(k, v)| (k.clone(), Value::String(v.clone())))
            .collect();
        let mut obj = Map::new();
        obj.insert("schema".into(), json!(self.schema));
        obj.insert("name".into(), json!(self.name));
        obj.insert("modality".into(), json!(self.modality.as_str()));
        obj.insert("task".into(), json!(self.task));
        if let Some(c) = self.num_classes {
            obj.insert("num_classes".into(), json!(c));
        }
        if let Some(v) = self.vocab_size {
            obj.insert("vocab_size".into(), json!(v));
        }
        obj.insert("splits".into(), Value::Object(splits_map));
        if !self.extra.is_empty() {
            obj.insert("extra".into(), Value::Object(self.extra.clone()));
        }
        Value::Object(obj)
    }

    pub fn from_json_str(raw: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(raw)
            .map_err(|e| candle_core::Error::Msg(format!("invalid ATDS manifest JSON: {e}")))?;
        let obj = v
            .as_object()
            .ok_or_else(|| candle_core::Error::Msg("ATDS manifest must be a JSON object".into()))?;
        let schema = obj
            .get("schema")
            .and_then(Value::as_str)
            .unwrap_or(ATDS_SCHEMA_VERSION)
            .to_string();
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("unnamed")
            .to_string();
        let modality_str = obj
            .get("modality")
            .and_then(Value::as_str)
            .ok_or_else(|| candle_core::Error::Msg("ATDS manifest missing 'modality'".into()))?;
        let modality = Modality::parse(modality_str)?;
        let task = obj
            .get("task")
            .and_then(Value::as_str)
            .unwrap_or("classification")
            .to_string();
        let num_classes = obj
            .get("num_classes")
            .and_then(Value::as_u64)
            .map(|x| x as usize);
        let vocab_size = obj
            .get("vocab_size")
            .and_then(Value::as_u64)
            .map(|x| x as usize);
        let mut splits = HashMap::new();
        if let Some(sp) = obj.get("splits").and_then(Value::as_object) {
            for (k, val) in sp {
                if let Some(fname) = val.as_str() {
                    splits.insert(k.clone(), fname.to_string());
                }
            }
        }
        if splits.is_empty() {
            splits.insert("train".into(), "train.safetensors".into());
        }
        let extra = obj
            .get("extra")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        Ok(Self {
            schema,
            name,
            modality,
            task,
            num_classes,
            vocab_size,
            splits,
            extra,
        })
    }

    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let path = dir.as_ref().join("manifest.json");
        let raw = std::fs::read_to_string(&path).map_err(|e| {
            candle_core::Error::Msg(format!("failed to read {}: {e}", path.display()))
        })?;
        Self::from_json_str(&raw)
    }

    pub fn save(&self, dir: impl AsRef<Path>) -> Result<PathBuf> {
        std::fs::create_dir_all(dir.as_ref())
            .map_err(|e| candle_core::Error::Msg(format!("failed to create dataset dir: {e}")))?;
        let path = dir.as_ref().join("manifest.json");
        let pretty = serde_json::to_string_pretty(&self.to_json_value())
            .map_err(|e| candle_core::Error::Msg(format!("manifest serialize error: {e}")))?;
        std::fs::write(&path, pretty)
            .map_err(|e| candle_core::Error::Msg(format!("failed to write manifest: {e}")))?;
        Ok(path)
    }
}

/// One loaded batch from an ATDS split.
#[derive(Debug, Clone)]
pub struct Batch {
    pub tensors: HashMap<String, Tensor>,
}

impl Batch {
    pub fn get(&self, key: &str) -> Result<&Tensor> {
        self.tensors
            .get(key)
            .ok_or_else(|| candle_core::Error::Msg(format!("ATDS batch missing key '{key}'")))
    }

    pub fn get_opt(&self, key: &str) -> Option<&Tensor> {
        self.tensors.get(key)
    }
}

/// An in-memory split of tensors (loaded from `.safetensors` or constructed synthetically).
#[derive(Debug, Clone)]
pub struct DatasetSplit {
    pub modality: Modality,
    pub tensors: HashMap<String, Tensor>,
    pub num_samples: usize,
}

impl DatasetSplit {
    pub fn new(modality: Modality, tensors: HashMap<String, Tensor>) -> Result<Self> {
        if tensors.is_empty() {
            bail!("ATDS DatasetSplit cannot be empty");
        }
        let mut expected_n = None;
        for (k, t) in &tensors {
            if t.rank() == 0 {
                bail!("ATDS tensor '{k}' must have batch dimension (rank >= 1)");
            }
            let n = t.dim(0)?;
            match expected_n {
                None => expected_n = Some(n),
                Some(prev) if prev != n => {
                    bail!("ATDS tensor '{k}' has {n} samples, expected {prev}");
                }
                _ => {}
            }
        }
        let num_samples = expected_n.unwrap_or(0);
        if num_samples == 0 {
            bail!("ATDS DatasetSplit must contain at least 1 sample");
        }
        Ok(Self {
            modality,
            tensors,
            num_samples,
        })
    }

    /// Save this split as a standard `.safetensors` file (always stored on CPU).
    pub fn save_safetensors(&self, path: impl AsRef<Path>) -> Result<()> {
        if let Some(parent) = path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .map_err(|e| candle_core::Error::Msg(format!("create_dir_all failed: {e}")))?;
        }
        let mut cpu_tensors = HashMap::with_capacity(self.tensors.len());
        for (k, t) in &self.tensors {
            cpu_tensors.insert(k.clone(), t.to_device(&Device::Cpu)?.contiguous()?);
        }
        let mut meta = HashMap::new();
        meta.insert("schema".into(), ATDS_SCHEMA_VERSION.into());
        meta.insert("modality".into(), self.modality.as_str().into());
        safetensors::serialize_to_file(&cpu_tensors, Some(meta), path.as_ref())
            .map_err(|e| candle_core::Error::Msg(format!("safetensors save failed: {e}")))?;
        Ok(())
    }

    /// Load a `.safetensors` split onto `device` (or CPU for fast slicing).
    pub fn load_safetensors(
        modality: Modality,
        path: impl AsRef<Path>,
        device: &Device,
    ) -> Result<Self> {
        let bytes = std::fs::read(path.as_ref()).map_err(|e| {
            candle_core::Error::Msg(format!("failed to read {}: {e}", path.as_ref().display()))
        })?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| candle_core::Error::Msg(format!("invalid safetensors file: {e}")))?;
        let mut tensors = HashMap::new();
        for name in st.names() {
            let view = st
                .tensor(name)
                .map_err(|e| candle_core::Error::Msg(format!("tensor '{name}' error: {e}")))?;
            let dtype = match view.dtype() {
                safetensors::Dtype::F32 => DType::F32,
                safetensors::Dtype::F16 => DType::F16,
                safetensors::Dtype::BF16 => DType::BF16,
                safetensors::Dtype::F64 => DType::F64,
                safetensors::Dtype::U8 => DType::U8,
                safetensors::Dtype::U32 => DType::U32,
                safetensors::Dtype::I64 => DType::I64,
                other => bail!("unsupported ATDS tensor dtype {other:?} for '{name}'"),
            };
            let t = Tensor::from_raw_buffer(view.data(), dtype, view.shape(), device)?;
            tensors.insert((*name).to_string(), t);
        }
        Self::new(modality, tensors)
    }

    /// Load a named split (`"train"`, `"val"`, `"test"`) from an ATDS directory.
    pub fn load_from_dir(
        dir: impl AsRef<Path>,
        split_name: &str,
        device: &Device,
    ) -> Result<(DataManifest, Self)> {
        let manifest = DataManifest::load(dir.as_ref())?;
        let fname = manifest.splits.get(split_name).ok_or_else(|| {
            candle_core::Error::Msg(format!(
                "ATDS dataset '{}' has no split '{split_name}'",
                manifest.name
            ))
        })?;
        let split = Self::load_safetensors(manifest.modality, dir.as_ref().join(fname), device)?;
        Ok((manifest, split))
    }

    /// Gather a batch for the requested sample indices onto `device`.
    pub fn gather_batch(&self, indices: &[u32], device: &Device) -> Result<Batch> {
        let idx = Tensor::from_slice(indices, indices.len(), &Device::Cpu)?;
        let mut out = HashMap::with_capacity(self.tensors.len());
        for (k, t) in &self.tensors {
            let idx_dev = idx.to_device(t.device())?;
            let sliced = t.index_select(&idx_dev, 0)?.to_device(device)?;
            out.insert(k.clone(), sliced);
        }
        Ok(Batch { tensors: out })
    }

    /// Create deterministic batches (optionally shuffled using a lightweight LCG PRNG).
    pub fn batches(
        &self,
        batch_size: usize,
        shuffle: bool,
        seed: u64,
        device: &Device,
    ) -> Result<Vec<Batch>> {
        if batch_size == 0 {
            bail!("batch_size must be > 0");
        }
        let mut order: Vec<u32> = (0..self.num_samples as u32).collect();
        if shuffle && order.len() > 1 {
            let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            for i in (1..order.len()).rev() {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let j = ((state >> 33) as usize) % (i + 1);
                order.swap(i, j);
            }
        }
        let mut batches = Vec::with_capacity(order.len().div_ceil(batch_size));
        for chunk in order.chunks(batch_size) {
            batches.push(self.gather_batch(chunk, device)?);
        }
        Ok(batches)
    }

    /// Generate a learnable synthetic ATDS dataset for instant smoke-testing or Colab demos.
    pub fn synthetic_text_lm(
        num_samples: usize,
        seq_len: usize,
        vocab_size: usize,
    ) -> Result<Self> {
        if seq_len == 0 || vocab_size < 4 {
            bail!("synthetic_text_lm requires seq_len > 0 and vocab_size >= 4");
        }
        let mut inp = Vec::with_capacity(num_samples * seq_len);
        let mut tgt = Vec::with_capacity(num_samples * seq_len);
        for s in 0..num_samples {
            let offset = (s * 3) % vocab_size;
            for t in 0..seq_len {
                let tok = ((offset + t) % vocab_size) as u32;
                let next = ((offset + t + 1) % vocab_size) as u32;
                inp.push(tok);
                tgt.push(next);
            }
        }
        let mut tensors = HashMap::new();
        tensors.insert(
            "input_ids".into(),
            Tensor::from_vec(inp, (num_samples, seq_len), &Device::Cpu)?,
        );
        tensors.insert(
            "targets".into(),
            Tensor::from_vec(tgt, (num_samples, seq_len), &Device::Cpu)?,
        );
        Self::new(Modality::Text, tensors)
    }

    /// Generate a learnable synthetic image classification dataset `(N, C, H, W)`.
    pub fn synthetic_image_cls(
        num_samples: usize,
        channels: usize,
        height: usize,
        width: usize,
        num_classes: usize,
    ) -> Result<Self> {
        let mut pix = Vec::with_capacity(num_samples * channels * height * width);
        let mut labels = Vec::with_capacity(num_samples);
        for s in 0..num_samples {
            let cls = s % num_classes;
            labels.push(cls as u32);
            let bias = (cls as f32) - (num_classes as f32) * 0.5;
            for c in 0..channels {
                for y in 0..height {
                    for x in 0..width {
                        let pat = ((x + y + c + cls) % 5) as f32 * 0.1;
                        pix.push(bias * 0.6 + pat);
                    }
                }
            }
        }
        let mut tensors = HashMap::new();
        tensors.insert(
            "pixels".into(),
            Tensor::from_vec(pix, (num_samples, channels, height, width), &Device::Cpu)?,
        );
        tensors.insert(
            "labels".into(),
            Tensor::from_vec(labels, num_samples, &Device::Cpu)?,
        );
        Self::new(Modality::Image, tensors)
    }

    /// Generate a learnable synthetic audio mel-spectrogram classification dataset `(N, n_mels, frames)`.
    pub fn synthetic_audio_cls(
        num_samples: usize,
        n_mels: usize,
        frames: usize,
        num_classes: usize,
    ) -> Result<Self> {
        let mut specs = Vec::with_capacity(num_samples * n_mels * frames);
        let mut labels = Vec::with_capacity(num_samples);
        for s in 0..num_samples {
            let cls = s % num_classes;
            labels.push(cls as u32);
            let band_center = (cls * n_mels) / num_classes.max(1);
            for m in 0..n_mels {
                let energy = if m.abs_diff(band_center) <= 2 {
                    1.2f32
                } else {
                    -0.3f32
                };
                for f in 0..frames {
                    let wave = ((f + cls) as f32 * 0.3).sin() * 0.15;
                    specs.push(energy + wave);
                }
            }
        }
        let mut tensors = HashMap::new();
        tensors.insert(
            "spectrograms".into(),
            Tensor::from_vec(specs, (num_samples, n_mels, frames), &Device::Cpu)?,
        );
        tensors.insert(
            "labels".into(),
            Tensor::from_vec(labels, num_samples, &Device::Cpu)?,
        );
        Self::new(Modality::Audio, tensors)
    }

    /// Generate a learnable synthetic video classification dataset `(N, T, C, H, W)`.
    pub fn synthetic_video_cls(
        num_samples: usize,
        frames: usize,
        channels: usize,
        height: usize,
        width: usize,
        num_classes: usize,
    ) -> Result<Self> {
        let mut data = Vec::with_capacity(num_samples * frames * channels * height * width);
        let mut labels = Vec::with_capacity(num_samples);
        for s in 0..num_samples {
            let cls = s % num_classes;
            labels.push(cls as u32);
            let sign = if cls.is_multiple_of(2) {
                1.0f32
            } else {
                -1.0f32
            };
            for t in 0..frames {
                let ramp = sign * ((t + 1) as f32 / frames as f32) + (cls as f32) * 0.35;
                for c in 0..channels {
                    for y in 0..height {
                        for x in 0..width {
                            data.push(ramp + ((x + y + c) % 3) as f32 * 0.05);
                        }
                    }
                }
            }
        }
        let mut tensors = HashMap::new();
        tensors.insert(
            "frames".into(),
            Tensor::from_vec(
                data,
                (num_samples, frames, channels, height, width),
                &Device::Cpu,
            )?,
        );
        tensors.insert(
            "labels".into(),
            Tensor::from_vec(labels, num_samples, &Device::Cpu)?,
        );
        Self::new(Modality::Video, tensors)
    }

    /// Generate a learnable synthetic dual-stream multimodal dataset (`stream_a` + `stream_b` → `labels`).
    pub fn synthetic_multimodal_cls(
        num_samples: usize,
        seq_a: usize,
        dim_a: usize,
        seq_b: usize,
        dim_b: usize,
        num_classes: usize,
    ) -> Result<Self> {
        let mut a = Vec::with_capacity(num_samples * seq_a * dim_a);
        let mut b = Vec::with_capacity(num_samples * seq_b * dim_b);
        let mut labels = Vec::with_capacity(num_samples);
        for s in 0..num_samples {
            let cls = s % num_classes;
            labels.push(cls as u32);
            let bias = (cls as f32) - (num_classes as f32) * 0.5;
            for i in 0..(seq_a * dim_a) {
                a.push(bias * 0.7 + ((i + cls) % 7) as f32 * 0.05);
            }
            for i in 0..(seq_b * dim_b) {
                b.push(-bias * 0.5 + ((i + cls * 2) % 5) as f32 * 0.05);
            }
        }
        let mut tensors = HashMap::new();
        tensors.insert(
            "stream_a".into(),
            Tensor::from_vec(a, (num_samples, seq_a, dim_a), &Device::Cpu)?,
        );
        tensors.insert(
            "stream_b".into(),
            Tensor::from_vec(b, (num_samples, seq_b, dim_b), &Device::Cpu)?,
        );
        tensors.insert(
            "labels".into(),
            Tensor::from_vec(labels, num_samples, &Device::Cpu)?,
        );
        Self::new(Modality::Multimodal, tensors)
    }
}
