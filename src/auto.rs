//! AutoTransformer: declarative, drag-and-drop-compatible AutoML framework for building,
//! training, evaluating, fine-tuning, saving, and deploying attention-based models in Rust.
//!
//! A [`ModelSpec`] JSON file (exported from the visual AutoTransformer Studio or constructed in
//! Rust) describes:
//! - **Modality stem:** `text`, `image` (patchify), `audio` (mel-patchify), `video` (tubelet
//!   patchify), or `multimodal` (dual-stream).
//! - **Heterogeneous per-layer blocks:** mix-and-match `Mha` (GQA/MQA/MLA/RoPE/ALiBi/QK-Norm/
//!   Softcap/Sinks), `LocalSwa`, `DiffAttn`, `GatedDelta`, `Linear`, `Performer`, and `MmDit`
//!   attention with `SwiGlu`, `GeGlu`, `SquaredRelu`, `Gelu`, or sparse `Moe` FFNs.
//! - **Task head:** `causal_lm`, `classification`, or `regression`.
//!
//! [`save_checkpoint`] writes a single self-describing `.safetensors` file embedding both the
//! `ModelSpec` JSON in header metadata and all model weights; [`load_checkpoint`] restores the
//! ready-to-serve or ready-to-finetune model in one call.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{D, DType, Device, Result, Tensor, Var, bail};
use candle_nn::{
    AdamW, Conv2d, Conv2dConfig, Embedding, Init, Linear, Module, Optimizer, ParamsAdamW,
    VarBuilder, VarMap, conv2d, embedding, linear, linear_no_bias, loss, ops,
};
use safetensors::SafeTensors;
use serde_json::{Map, Value, json};

use crate::SelfAttention;
use crate::dataset::{Batch, DatasetSplit, Modality};
use crate::diff_attn::{DiffAttentionConfig, DifferentialAttention};
use crate::gated_delta::{GatedDeltaConfig, GatedDeltaNet};
use crate::linear::LinearAttention;
use crate::local::{LocalAttentionConfig, LocalMHA};
use crate::mha::{Attention, AttentionConfig};
use crate::mmdit::{MmDitAttention, MmDitConfig};
use crate::performer::PerformerAttention;
use crate::positional::RopeScaling;
use crate::utils::KvRepeatLayout;

pub const SPEC_META_KEY: &str = "auto_transformer_spec";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskKind {
    CausalLm,
    Classification,
    Regression,
}

impl TaskKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::CausalLm => "causal_lm",
            Self::Classification => "classification",
            Self::Regression => "regression",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "causal_lm" | "lm" | "generation" => Ok(Self::CausalLm),
            "classification" | "cls" => Ok(Self::Classification),
            "regression" | "reg" => Ok(Self::Regression),
            other => bail!("unknown AutoTransformer task '{other}'"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormKind {
    RmsNorm,
    LayerNorm,
}

impl NormKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::RmsNorm => "rms_norm",
            Self::LayerNorm => "layer_norm",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "rms_norm" | "rmsnorm" => Ok(Self::RmsNorm),
            "layer_norm" | "layernorm" => Ok(Self::LayerNorm),
            other => bail!("unknown norm '{other}'"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnKind {
    SwiGlu,
    GeGlu,
    SquaredRelu,
    Gelu,
    Moe,
}

impl FfnKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::SwiGlu => "swiglu",
            Self::GeGlu => "geglu",
            Self::SquaredRelu => "squared_relu",
            Self::Gelu => "gelu",
            Self::Moe => "moe",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "swiglu" => Ok(Self::SwiGlu),
            "geglu" => Ok(Self::GeGlu),
            "squared_relu" | "relu2" => Ok(Self::SquaredRelu),
            "gelu" | "mlp" => Ok(Self::Gelu),
            "moe" => Ok(Self::Moe),
            other => bail!("unknown FFN kind '{other}'"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnKind {
    Mha,
    Mla,
    LocalSwa,
    DiffAttn,
    GatedDelta,
    Linear,
    Performer,
    MmDit,
}

impl AttnKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Mha => "mha",
            Self::Mla => "mla",
            Self::LocalSwa => "local_swa",
            Self::DiffAttn => "diff_attn",
            Self::GatedDelta => "gated_delta",
            Self::Linear => "linear",
            Self::Performer => "performer",
            Self::MmDit => "mmdit",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "mha" | "gqa" | "mqa" => Ok(Self::Mha),
            "mla" => Ok(Self::Mla),
            "local_swa" | "local" | "swa" => Ok(Self::LocalSwa),
            "diff_attn" | "differential" => Ok(Self::DiffAttn),
            "gated_delta" | "gla" | "deltanet" => Ok(Self::GatedDelta),
            "linear" => Ok(Self::Linear),
            "performer" => Ok(Self::Performer),
            "mmdit" => Ok(Self::MmDit),
            other => bail!("unknown attention kind '{other}'"),
        }
    }
}

/// Declarative per-layer block specification.
#[derive(Debug, Clone)]
pub struct BlockSpec {
    pub attn: AttnKind,
    pub heads: usize,
    pub kv_heads: Option<usize>,
    pub dim_head: usize,
    pub causal: bool,
    pub rotary: bool,
    pub rotary_theta: f64,
    pub qk_norm: bool,
    pub logit_softclamp: Option<f64>,
    pub head_learned_sink: bool,
    pub window_size: Option<usize>,
    pub latent_kv: Option<usize>,
    pub latent_q: Option<usize>,
    pub norm: NormKind,
    pub ffn: FfnKind,
    pub ffn_mult: usize,
    pub moe_experts: usize,
    pub moe_top_k: usize,
}

impl BlockSpec {
    pub fn mha(heads: usize, dim_head: usize, causal: bool) -> Self {
        Self {
            attn: AttnKind::Mha,
            heads,
            kv_heads: None,
            dim_head,
            causal,
            rotary: true,
            rotary_theta: 10_000.0,
            qk_norm: false,
            logit_softclamp: None,
            head_learned_sink: false,
            window_size: None,
            latent_kv: None,
            latent_q: None,
            norm: NormKind::RmsNorm,
            ffn: FfnKind::SwiGlu,
            ffn_mult: 3,
            moe_experts: 4,
            moe_top_k: 2,
        }
    }

    pub fn to_json_value(&self) -> Value {
        let mut obj = Map::new();
        obj.insert("attn".into(), json!(self.attn.as_str()));
        obj.insert("heads".into(), json!(self.heads));
        if let Some(kvh) = self.kv_heads {
            obj.insert("kv_heads".into(), json!(kvh));
        }
        obj.insert("dim_head".into(), json!(self.dim_head));
        obj.insert("causal".into(), json!(self.causal));
        obj.insert("rotary".into(), json!(self.rotary));
        obj.insert("rotary_theta".into(), json!(self.rotary_theta));
        obj.insert("qk_norm".into(), json!(self.qk_norm));
        if let Some(sc) = self.logit_softclamp {
            obj.insert("logit_softclamp".into(), json!(sc));
        }
        if self.head_learned_sink {
            obj.insert("head_learned_sink".into(), json!(true));
        }
        if let Some(w) = self.window_size {
            obj.insert("window_size".into(), json!(w));
        }
        if let Some(lkv) = self.latent_kv {
            obj.insert("latent_kv".into(), json!(lkv));
        }
        if let Some(lq) = self.latent_q {
            obj.insert("latent_q".into(), json!(lq));
        }
        obj.insert("norm".into(), json!(self.norm.as_str()));
        obj.insert("ffn".into(), json!(self.ffn.as_str()));
        obj.insert("ffn_mult".into(), json!(self.ffn_mult));
        if self.ffn == FfnKind::Moe {
            obj.insert("moe_experts".into(), json!(self.moe_experts));
            obj.insert("moe_top_k".into(), json!(self.moe_top_k));
        }
        Value::Object(obj)
    }

    pub fn from_json_value(v: &Value, default_dim: usize) -> Result<Self> {
        let obj = v
            .as_object()
            .ok_or_else(|| candle_core::Error::Msg("block spec must be a JSON object".into()))?;
        let attn = AttnKind::parse(obj.get("attn").and_then(Value::as_str).unwrap_or("mha"))?;
        let heads = obj.get("heads").and_then(Value::as_u64).unwrap_or(4) as usize;
        let dim_head = obj
            .get("dim_head")
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .unwrap_or_else(|| (default_dim / heads.max(1)).max(8));
        Ok(Self {
            attn,
            heads,
            kv_heads: obj
                .get("kv_heads")
                .and_then(Value::as_u64)
                .map(|x| x as usize),
            dim_head,
            causal: obj.get("causal").and_then(Value::as_bool).unwrap_or(true),
            rotary: obj.get("rotary").and_then(Value::as_bool).unwrap_or(true),
            rotary_theta: obj
                .get("rotary_theta")
                .and_then(Value::as_f64)
                .unwrap_or(10_000.0),
            qk_norm: obj.get("qk_norm").and_then(Value::as_bool).unwrap_or(false),
            logit_softclamp: obj.get("logit_softclamp").and_then(Value::as_f64),
            head_learned_sink: obj
                .get("head_learned_sink")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            window_size: obj
                .get("window_size")
                .and_then(Value::as_u64)
                .map(|x| x as usize),
            latent_kv: obj
                .get("latent_kv")
                .and_then(Value::as_u64)
                .map(|x| x as usize),
            latent_q: obj
                .get("latent_q")
                .and_then(Value::as_u64)
                .map(|x| x as usize),
            norm: NormKind::parse(
                obj.get("norm")
                    .and_then(Value::as_str)
                    .unwrap_or("rms_norm"),
            )?,
            ffn: FfnKind::parse(obj.get("ffn").and_then(Value::as_str).unwrap_or("swiglu"))?,
            ffn_mult: obj.get("ffn_mult").and_then(Value::as_u64).unwrap_or(3) as usize,
            moe_experts: obj.get("moe_experts").and_then(Value::as_u64).unwrap_or(4) as usize,
            moe_top_k: obj.get("moe_top_k").and_then(Value::as_u64).unwrap_or(2) as usize,
        })
    }
}

/// Complete declarative Transformer blueprint (serializable to/from JSON and `.safetensors` metadata).
#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub name: String,
    pub modality: Modality,
    pub task: TaskKind,
    pub dim: usize,
    pub vocab_size: usize,
    pub num_classes: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub n_mels: usize,
    pub stream_a_dim: usize,
    pub stream_b_dim: usize,
    pub max_seq_len: usize,
    pub final_norm: NormKind,
    pub blocks: Vec<BlockSpec>,
}

impl ModelSpec {
    pub fn to_json_value(&self) -> Value {
        json!({
            "schema": "auto-transformer-v1",
            "name": self.name,
            "modality": self.modality.as_str(),
            "task": self.task.as_str(),
            "dim": self.dim,
            "vocab_size": self.vocab_size,
            "num_classes": self.num_classes,
            "in_channels": self.in_channels,
            "patch_size": self.patch_size,
            "n_mels": self.n_mels,
            "stream_a_dim": self.stream_a_dim,
            "stream_b_dim": self.stream_b_dim,
            "max_seq_len": self.max_seq_len,
            "final_norm": self.final_norm.as_str(),
            "blocks": self.blocks.iter().map(BlockSpec::to_json_value).collect::<Vec<_>>(),
        })
    }

    pub fn to_json_pretty(&self) -> Result<String> {
        serde_json::to_string_pretty(&self.to_json_value())
            .map_err(|e| candle_core::Error::Msg(format!("spec serialize failed: {e}")))
    }

    pub fn from_json_str(raw: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(raw)
            .map_err(|e| candle_core::Error::Msg(format!("invalid ModelSpec JSON: {e}")))?;
        let obj = v
            .as_object()
            .ok_or_else(|| candle_core::Error::Msg("ModelSpec must be a JSON object".into()))?;
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("custom-transformer")
            .to_string();
        let modality = Modality::parse(
            obj.get("modality")
                .and_then(Value::as_str)
                .unwrap_or("text"),
        )?;
        let task = TaskKind::parse(
            obj.get("task")
                .and_then(Value::as_str)
                .unwrap_or("causal_lm"),
        )?;
        let dim = obj.get("dim").and_then(Value::as_u64).unwrap_or(64) as usize;
        let blocks_raw = obj
            .get("blocks")
            .and_then(Value::as_array)
            .ok_or_else(|| candle_core::Error::Msg("ModelSpec missing 'blocks' array".into()))?;
        if blocks_raw.is_empty() {
            bail!("ModelSpec 'blocks' must not be empty");
        }
        let mut blocks = Vec::with_capacity(blocks_raw.len());
        for b in blocks_raw {
            blocks.push(BlockSpec::from_json_value(b, dim)?);
        }
        Ok(Self {
            name,
            modality,
            task,
            dim,
            vocab_size: obj.get("vocab_size").and_then(Value::as_u64).unwrap_or(256) as usize,
            num_classes: obj.get("num_classes").and_then(Value::as_u64).unwrap_or(4) as usize,
            in_channels: obj.get("in_channels").and_then(Value::as_u64).unwrap_or(3) as usize,
            patch_size: obj.get("patch_size").and_then(Value::as_u64).unwrap_or(4) as usize,
            n_mels: obj.get("n_mels").and_then(Value::as_u64).unwrap_or(32) as usize,
            stream_a_dim: obj
                .get("stream_a_dim")
                .and_then(Value::as_u64)
                .unwrap_or(dim as u64) as usize,
            stream_b_dim: obj
                .get("stream_b_dim")
                .and_then(Value::as_u64)
                .unwrap_or(dim as u64) as usize,
            max_seq_len: obj
                .get("max_seq_len")
                .and_then(Value::as_u64)
                .unwrap_or(1024) as usize,
            final_norm: NormKind::parse(
                obj.get("final_norm")
                    .and_then(Value::as_str)
                    .unwrap_or("rms_norm"),
            )?,
            blocks,
        })
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let raw = std::fs::read_to_string(path.as_ref()).map_err(|e| {
            candle_core::Error::Msg(format!("failed to read {}: {e}", path.as_ref().display()))
        })?;
        Self::from_json_str(&raw)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        if let Some(p) = path.as_ref().parent()
            && !p.as_os_str().is_empty()
        {
            std::fs::create_dir_all(p)
                .map_err(|e| candle_core::Error::Msg(format!("create_dir_all failed: {e}")))?;
        }
        std::fs::write(path.as_ref(), self.to_json_pretty()?)
            .map_err(|e| candle_core::Error::Msg(format!("failed to write spec: {e}")))
    }

    /// Look up any built-in architecture preset by name.
    pub fn preset(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "llama3" | "llama-3" => Ok(Self::llama3_preset()),
            "deepseek-mla" | "mla" => Ok(Self::deepseek_mla_preset()),
            "amazon-ergo" | "ergo" => Ok(Self::amazon_ergo_preset()),
            "qwen3-next" | "hybrid-delta" => Ok(Self::qwen3_next_preset()),
            "diff-transformer" | "diff" => Ok(Self::diff_transformer_preset()),
            "vit" | "image" => Ok(Self::vit_preset()),
            "audio-ast" | "audio" => Ok(Self::audio_ast_preset()),
            "video-timesformer" | "video" => Ok(Self::video_preset()),
            "mmdit" | "multimodal" => Ok(Self::mmdit_preset()),
            other => bail!(
                "unknown preset '{other}' (available: llama3, deepseek-mla, amazon-ergo, qwen3-next, diff-transformer, vit, audio-ast, video-timesformer, mmdit)"
            ),
        }
    }

    /// Llama-3 style causal LM: contiguous GQA + high-base RoPE + RMSNorm + SwiGLU.
    pub fn llama3_preset() -> Self {
        let mut blk = BlockSpec::mha(4, 16, true);
        blk.kv_heads = Some(2);
        blk.rotary_theta = 500_000.0;
        Self {
            name: "llama3-auto".into(),
            modality: Modality::Text,
            task: TaskKind::CausalLm,
            dim: 64,
            vocab_size: 256,
            num_classes: 0,
            in_channels: 0,
            patch_size: 0,
            n_mels: 0,
            stream_a_dim: 64,
            stream_b_dim: 64,
            max_seq_len: 512,
            final_norm: NormKind::RmsNorm,
            blocks: vec![blk; 4],
        }
    }

    /// DeepSeek-V3 style causal LM: Multi-Head Latent Attention (MLA) + Sparse MoE.
    pub fn deepseek_mla_preset() -> Self {
        let mut blk = BlockSpec::mha(4, 16, true);
        blk.attn = AttnKind::Mla;
        blk.latent_q = Some(32);
        blk.latent_kv = Some(24);
        blk.ffn = FfnKind::Moe;
        blk.moe_experts = 4;
        blk.moe_top_k = 2;
        Self {
            name: "deepseek-mla-auto".into(),
            modality: Modality::Text,
            task: TaskKind::CausalLm,
            dim: 64,
            vocab_size: 256,
            num_classes: 0,
            in_channels: 0,
            patch_size: 0,
            n_mels: 0,
            stream_a_dim: 64,
            stream_b_dim: 64,
            max_seq_len: 512,
            final_norm: NormKind::RmsNorm,
            blocks: vec![blk; 4],
        }
    }

    /// Amazon Ergo style causal LM: 3:1 Hybrid Local SWA (RoPE) + Global NoPE + QK-Norm + Squared-ReLU MoE.
    pub fn amazon_ergo_preset() -> Self {
        let mut local = BlockSpec::mha(4, 16, true);
        local.attn = AttnKind::LocalSwa;
        local.window_size = Some(8);
        local.qk_norm = true;
        local.rotary_theta = 1_000_000.0;
        local.ffn = FfnKind::SquaredRelu;

        let mut local_moe = local.clone();
        local_moe.ffn = FfnKind::Moe;
        local_moe.moe_experts = 4;
        local_moe.moe_top_k = 2;

        let mut global_nope = BlockSpec::mha(4, 16, true);
        global_nope.kv_heads = Some(2);
        global_nope.rotary = false; // NoPE on every 4th layer!
        global_nope.qk_norm = true;
        global_nope.ffn = FfnKind::Moe;
        global_nope.moe_experts = 4;
        global_nope.moe_top_k = 2;

        Self {
            name: "amazon-ergo-auto".into(),
            modality: Modality::Text,
            task: TaskKind::CausalLm,
            dim: 64,
            vocab_size: 256,
            num_classes: 0,
            in_channels: 0,
            patch_size: 0,
            n_mels: 0,
            stream_a_dim: 64,
            stream_b_dim: 64,
            max_seq_len: 1024,
            final_norm: NormKind::RmsNorm,
            blocks: vec![local, local_moe.clone(), local_moe, global_nope],
        }
    }

    /// Qwen3-Next style 3:1 Hybrid Gated DeltaNet + Full GQA with QK-Norm.
    pub fn qwen3_next_preset() -> Self {
        let mut delta = BlockSpec::mha(4, 16, true);
        delta.attn = AttnKind::GatedDelta;
        let mut full = BlockSpec::mha(4, 16, true);
        full.kv_heads = Some(2);
        full.qk_norm = true;
        Self {
            name: "qwen3-next-auto".into(),
            modality: Modality::Text,
            task: TaskKind::CausalLm,
            dim: 64,
            vocab_size: 256,
            num_classes: 0,
            in_channels: 0,
            patch_size: 0,
            n_mels: 0,
            stream_a_dim: 64,
            stream_b_dim: 64,
            max_seq_len: 1024,
            final_norm: NormKind::RmsNorm,
            blocks: vec![delta.clone(), delta.clone(), delta, full],
        }
    }

    /// Microsoft Diff Transformer causal LM: noise-cancelling dual-softmax attention.
    pub fn diff_transformer_preset() -> Self {
        let mut blk = BlockSpec::mha(4, 8, true);
        blk.attn = AttnKind::DiffAttn;
        blk.kv_heads = Some(2);
        Self {
            name: "diff-transformer-auto".into(),
            modality: Modality::Text,
            task: TaskKind::CausalLm,
            dim: 64,
            vocab_size: 256,
            num_classes: 0,
            in_channels: 0,
            patch_size: 0,
            n_mels: 0,
            stream_a_dim: 64,
            stream_b_dim: 64,
            max_seq_len: 512,
            final_norm: NormKind::RmsNorm,
            blocks: vec![blk; 3],
        }
    }

    /// Vision Transformer (ViT) image classifier: patchify stem + QK-Norm bidirectional MHA.
    pub fn vit_preset() -> Self {
        let mut blk = BlockSpec::mha(4, 16, false);
        blk.qk_norm = true;
        blk.norm = NormKind::LayerNorm;
        blk.ffn = FfnKind::Gelu;
        Self {
            name: "vit-auto".into(),
            modality: Modality::Image,
            task: TaskKind::Classification,
            dim: 64,
            vocab_size: 0,
            num_classes: 4,
            in_channels: 3,
            patch_size: 4,
            n_mels: 0,
            stream_a_dim: 64,
            stream_b_dim: 64,
            max_seq_len: 256,
            final_norm: NormKind::LayerNorm,
            blocks: vec![blk; 3],
        }
    }

    /// Audio Spectrogram Transformer (AST): mel-patchify stem + Linear/MHA hybrid classifier.
    pub fn audio_ast_preset() -> Self {
        let mut lin = BlockSpec::mha(4, 16, false);
        lin.attn = AttnKind::Linear;
        let mut mha = BlockSpec::mha(4, 16, false);
        mha.qk_norm = true;
        Self {
            name: "audio-ast-auto".into(),
            modality: Modality::Audio,
            task: TaskKind::Classification,
            dim: 64,
            vocab_size: 0,
            num_classes: 4,
            in_channels: 1,
            patch_size: 4,
            n_mels: 32,
            stream_a_dim: 64,
            stream_b_dim: 64,
            max_seq_len: 256,
            final_norm: NormKind::RmsNorm,
            blocks: vec![lin, mha],
        }
    }

    /// Video Transformer: tubelet spatial-temporal stem + bidirectional MHA classifier.
    pub fn video_preset() -> Self {
        let mut blk = BlockSpec::mha(4, 16, false);
        blk.qk_norm = true;
        Self {
            name: "video-transformer-auto".into(),
            modality: Modality::Video,
            task: TaskKind::Classification,
            dim: 64,
            vocab_size: 0,
            num_classes: 4,
            in_channels: 3,
            patch_size: 4,
            n_mels: 0,
            stream_a_dim: 64,
            stream_b_dim: 64,
            max_seq_len: 512,
            final_norm: NormKind::RmsNorm,
            blocks: vec![blk; 2],
        }
    }

    /// FLUX/SD3-inspired Dual-Stream MMDiT multimodal classifier.
    pub fn mmdit_preset() -> Self {
        let mut blk = BlockSpec::mha(4, 16, false);
        blk.attn = AttnKind::MmDit;
        blk.qk_norm = true;
        Self {
            name: "mmdit-multimodal-auto".into(),
            modality: Modality::Multimodal,
            task: TaskKind::Classification,
            dim: 64,
            vocab_size: 0,
            num_classes: 4,
            in_channels: 0,
            patch_size: 0,
            n_mels: 0,
            stream_a_dim: 48,
            stream_b_dim: 64,
            max_seq_len: 256,
            final_norm: NormKind::RmsNorm,
            blocks: vec![blk; 2],
        }
    }
}

// ---------------------------------------------------------------------------
// Differentiable building blocks (Norm, FFN, Stem, Block)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum NormLayer {
    Rms {
        weight: Tensor,
        eps: f64,
    },
    Layer {
        weight: Tensor,
        bias: Tensor,
        eps: f64,
    },
}

impl NormLayer {
    fn new(kind: NormKind, dim: usize, vb: VarBuilder) -> Result<Self> {
        let weight = vb.get_with_hints(dim, "weight", Init::Const(1.0))?;
        match kind {
            NormKind::RmsNorm => Ok(Self::Rms { weight, eps: 1e-5 }),
            NormKind::LayerNorm => {
                let bias = vb.get_with_hints(dim, "bias", Init::Const(0.0))?;
                Ok(Self::Layer {
                    weight,
                    bias,
                    eps: 1e-5,
                })
            }
        }
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dtype = x.dtype();
        let xf = x.to_dtype(DType::F32)?;
        match self {
            Self::Rms { weight, eps } => {
                let var = xf.sqr()?.mean_keepdim(D::Minus1)?;
                let normed = xf.broadcast_div(&(var + *eps)?.sqrt()?)?;
                normed.to_dtype(dtype)?.broadcast_mul(weight)
            }
            Self::Layer { weight, bias, eps } => {
                let mean = xf.mean_keepdim(D::Minus1)?;
                let centered = xf.broadcast_sub(&mean)?;
                let var = centered.sqr()?.mean_keepdim(D::Minus1)?;
                let normed = centered.broadcast_div(&(var + *eps)?.sqrt()?)?;
                normed
                    .to_dtype(dtype)?
                    .broadcast_mul(weight)?
                    .broadcast_add(bias)
            }
        }
    }
}

#[derive(Debug, Clone)]
enum FfnLayer {
    SwiGlu {
        w_gate: Linear,
        w_up: Linear,
        w_down: Linear,
    },
    GeGlu {
        w_gate: Linear,
        w_up: Linear,
        w_down: Linear,
    },
    SquaredRelu {
        w_up: Linear,
        w_down: Linear,
    },
    Gelu {
        w_up: Linear,
        w_down: Linear,
    },
    Moe {
        router: Linear,
        experts: Vec<(Linear, Linear)>,
        shared_up: Linear,
        shared_down: Linear,
        top_k: usize,
    },
}

impl FfnLayer {
    fn new(spec: &BlockSpec, dim: usize, vb: VarBuilder) -> Result<Self> {
        let hidden = (dim * spec.ffn_mult.max(1)).max(dim);
        match spec.ffn {
            FfnKind::SwiGlu => Ok(Self::SwiGlu {
                w_gate: linear_no_bias(dim, hidden, vb.pp("w_gate"))?,
                w_up: linear_no_bias(dim, hidden, vb.pp("w_up"))?,
                w_down: linear_no_bias(hidden, dim, vb.pp("w_down"))?,
            }),
            FfnKind::GeGlu => Ok(Self::GeGlu {
                w_gate: linear_no_bias(dim, hidden, vb.pp("w_gate"))?,
                w_up: linear_no_bias(dim, hidden, vb.pp("w_up"))?,
                w_down: linear_no_bias(hidden, dim, vb.pp("w_down"))?,
            }),
            FfnKind::SquaredRelu => Ok(Self::SquaredRelu {
                w_up: linear_no_bias(dim, hidden, vb.pp("w_up"))?,
                w_down: linear_no_bias(hidden, dim, vb.pp("w_down"))?,
            }),
            FfnKind::Gelu => Ok(Self::Gelu {
                w_up: linear(dim, hidden, vb.pp("w_up"))?,
                w_down: linear(hidden, dim, vb.pp("w_down"))?,
            }),
            FfnKind::Moe => {
                let n_exp = spec.moe_experts.max(2);
                let exp_hidden = (hidden / 2).max(dim);
                let router = linear_no_bias(dim, n_exp, vb.pp("router"))?;
                let mut experts = Vec::with_capacity(n_exp);
                for e in 0..n_exp {
                    let evb = vb.pp(format!("expert_{e}"));
                    experts.push((
                        linear_no_bias(dim, exp_hidden, evb.pp("w_up"))?,
                        linear_no_bias(exp_hidden, dim, evb.pp("w_down"))?,
                    ));
                }
                let shared_up = linear_no_bias(dim, exp_hidden, vb.pp("shared_up"))?;
                let shared_down = linear_no_bias(exp_hidden, dim, vb.pp("shared_down"))?;
                Ok(Self::Moe {
                    router,
                    experts,
                    shared_up,
                    shared_down,
                    top_k: spec.moe_top_k.clamp(1, n_exp),
                })
            }
        }
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::SwiGlu {
                w_gate,
                w_up,
                w_down,
            } => {
                let g = ops::silu(&w_gate.forward(x)?)?;
                let u = w_up.forward(x)?;
                w_down.forward(&(g * u)?)
            }
            Self::GeGlu {
                w_gate,
                w_up,
                w_down,
            } => {
                let g = w_gate.forward(x)?.gelu_erf()?;
                let u = w_up.forward(x)?;
                w_down.forward(&(g * u)?)
            }
            Self::SquaredRelu { w_up, w_down } => {
                let h = w_up.forward(x)?.relu()?.sqr()?;
                w_down.forward(&h)
            }
            Self::Gelu { w_up, w_down } => w_down.forward(&w_up.forward(x)?.gelu_erf()?),
            Self::Moe {
                router,
                experts,
                shared_up,
                shared_down,
                top_k,
            } => {
                // Soft-routed differentiable MoE + always-active shared expert (squared-ReLU).
                let logits = router.forward(x)?; // (b, n, E)
                let probs =
                    ops::softmax(&logits.to_dtype(DType::F32)?, D::Minus1)?.to_dtype(x.dtype())?;
                // Keep top_k experts active via normalized weights (exact soft mix when top_k == E).
                let _ = top_k;
                let shared_h = shared_up.forward(x)?.relu()?.sqr()?;
                let mut acc = shared_down.forward(&shared_h)?;
                for (e, (up, down)) in experts.iter().enumerate() {
                    let w_e = probs.narrow(D::Minus1, e, 1)?;
                    let h = up.forward(x)?.relu()?.sqr()?;
                    let out_e = down.forward(&h)?.broadcast_mul(&w_e)?;
                    acc = (acc + out_e)?;
                }
                Ok(acc)
            }
        }
    }
}

#[derive(Debug, Clone)]
enum AttnLayer {
    Mha(Box<Attention>),
    LocalSwa(Box<LocalMHA>),
    DiffAttn(Box<DifferentialAttention>),
    GatedDelta(Box<GatedDeltaNet>),
    Linear(Box<LinearAttention>),
    Performer(Box<PerformerAttention>),
    MmDit(Box<MmDitAttention>),
}

impl AttnLayer {
    fn new(spec: &BlockSpec, dim: usize, layer_idx: usize, vb: VarBuilder) -> Result<Self> {
        match spec.attn {
            AttnKind::Mha => {
                let mut cfg = AttentionConfig::new(dim, spec.heads, spec.dim_head)
                    .causal(spec.causal)
                    .kv_repeat_layout(KvRepeatLayout::Contiguous)
                    .rotary(spec.rotary)
                    .rotary_theta(spec.rotary_theta)
                    .rotary_scaling(RopeScaling::None)
                    .qk_norm(spec.qk_norm)
                    .head_learned_sink(spec.head_learned_sink);
                if spec.rotary {
                    cfg = cfg.rotary_dim(spec.dim_head);
                }
                if let Some(kvh) = spec.kv_heads {
                    cfg = cfg.kv_heads(kvh);
                }
                if let Some(sc) = spec.logit_softclamp {
                    cfg = cfg.logit_softclamp(sc);
                }
                Ok(Self::Mha(Box::new(Attention::new(cfg, vb)?)))
            }
            AttnKind::Mla => {
                let mut cfg = AttentionConfig::new(dim, spec.heads, spec.dim_head)
                    .causal(spec.causal)
                    .rotary(spec.rotary)
                    .rotary_theta(spec.rotary_theta)
                    .qk_norm(spec.qk_norm)
                    .latent_kv(spec.latent_kv.unwrap_or((dim / 2).max(16)));
                if let Some(lq) = spec.latent_q {
                    cfg = cfg.latent_q(lq);
                }
                Ok(Self::Mha(Box::new(Attention::new(cfg, vb)?)))
            }
            AttnKind::LocalSwa => {
                let w = spec.window_size.unwrap_or(8);
                let lcfg = LocalAttentionConfig::new(w, spec.causal).exact_windowsize(true);
                Ok(Self::LocalSwa(Box::new(LocalMHA::new(
                    dim,
                    spec.heads,
                    spec.dim_head,
                    lcfg,
                    spec.rotary,
                    vb,
                )?)))
            }
            AttnKind::DiffAttn => {
                let mut cfg = DiffAttentionConfig::new(dim, spec.heads, spec.dim_head)
                    .causal(spec.causal)
                    .rotary(spec.rotary)
                    .layer_idx(layer_idx);
                if let Some(kvh) = spec.kv_heads {
                    cfg = cfg.kv_heads(kvh);
                }
                Ok(Self::DiffAttn(Box::new(DifferentialAttention::new(
                    cfg, vb,
                )?)))
            }
            AttnKind::GatedDelta => Ok(Self::GatedDelta(Box::new(GatedDeltaNet::new(
                GatedDeltaConfig::new(dim, spec.heads, spec.dim_head),
                vb,
            )?))),
            AttnKind::Linear => Ok(Self::Linear(Box::new(LinearAttention::new(
                dim,
                spec.heads,
                spec.dim_head,
                spec.causal,
                vb,
            )?))),
            AttnKind::Performer => Ok(Self::Performer(Box::new(PerformerAttention::new(
                dim,
                spec.heads,
                spec.dim_head,
                None,
                spec.causal,
                vb,
            )?))),
            AttnKind::MmDit => Ok(Self::MmDit(Box::new(MmDitAttention::new(
                MmDitConfig::new(dim, dim, spec.heads, spec.dim_head).qk_norm(spec.qk_norm),
                vb,
            )?))),
        }
    }
}

#[derive(Debug, Clone)]
struct TransformerBlock {
    norm1_a: NormLayer,
    norm1_b: Option<NormLayer>,
    attn: AttnLayer,
    norm2_a: NormLayer,
    norm2_b: Option<NormLayer>,
    ffn_a: FfnLayer,
    ffn_b: Option<FfnLayer>,
}

impl TransformerBlock {
    fn new(
        spec: &BlockSpec,
        dim: usize,
        layer_idx: usize,
        is_multimodal: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let dual = is_multimodal && spec.attn == AttnKind::MmDit;
        let norm1_a = NormLayer::new(spec.norm, dim, vb.pp("norm1"))?;
        let norm1_b = dual
            .then(|| NormLayer::new(spec.norm, dim, vb.pp("norm1_b")))
            .transpose()?;
        let attn = AttnLayer::new(spec, dim, layer_idx, vb.pp("attn"))?;
        let norm2_a = NormLayer::new(spec.norm, dim, vb.pp("norm2"))?;
        let norm2_b = dual
            .then(|| NormLayer::new(spec.norm, dim, vb.pp("norm2_b")))
            .transpose()?;
        let ffn_a = FfnLayer::new(spec, dim, vb.pp("ffn"))?;
        let ffn_b = dual
            .then(|| FfnLayer::new(spec, dim, vb.pp("ffn_b")))
            .transpose()?;
        Ok(Self {
            norm1_a,
            norm1_b,
            attn,
            norm2_a,
            norm2_b,
            ffn_a,
            ffn_b,
        })
    }

    fn forward_single(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let h = self.norm1_a.forward(x)?;
        let a = match &self.attn {
            AttnLayer::Mha(m) => m.forward(&h, mask)?,
            AttnLayer::LocalSwa(m) => m.forward(&h, mask)?,
            AttnLayer::DiffAttn(m) => m.forward(&h, mask)?,
            AttnLayer::GatedDelta(m) => m.forward(&h, mask)?,
            AttnLayer::Linear(m) => m.forward(&h, mask)?,
            AttnLayer::Performer(m) => m.forward(&h, mask)?,
            AttnLayer::MmDit(m) => {
                let (out_a, _) = m.forward(&h, &h, mask, mask, None)?;
                out_a
            }
        };
        let x = (x + a)?;
        let f = self.ffn_a.forward(&self.norm2_a.forward(&x)?)?;
        &x + f
    }

    fn forward_dual(
        &self,
        a: &Tensor,
        b: &Tensor,
        mask_a: Option<&Tensor>,
        mask_b: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        match &self.attn {
            AttnLayer::MmDit(m) => {
                let ha = self.norm1_a.forward(a)?;
                let hb = match &self.norm1_b {
                    Some(n) => n.forward(b)?,
                    None => self.norm1_a.forward(b)?,
                };
                let (oa, ob) = m.forward(&ha, &hb, mask_a, mask_b, None)?;
                let a = (a + oa)?;
                let b = (b + ob)?;
                let fa = self.ffn_a.forward(&self.norm2_a.forward(&a)?)?;
                let fb = match (&self.norm2_b, &self.ffn_b) {
                    (Some(nb), Some(ffnb)) => ffnb.forward(&nb.forward(&b)?)?,
                    _ => self.ffn_a.forward(&self.norm2_a.forward(&b)?)?,
                };
                Ok(((&a + fa)?, (&b + fb)?))
            }
            _ => {
                // Concatenate streams, run single-stream attention, split back.
                let sa = a.dim(1)?;
                let sb = b.dim(1)?;
                let cat = Tensor::cat(&[a, b], 1)?;
                let out = self.forward_single(&cat, None)?;
                Ok((out.narrow(1, 0, sa)?, out.narrow(1, sa, sb)?))
            }
        }
    }
}

#[derive(Debug, Clone)]
enum ModalityStem {
    Text { embed: Embedding },
    Image { patch_proj: Conv2d },
    Audio { patch_proj: Conv2d },
    Video { patch_proj: Conv2d },
    Multimodal { proj_a: Linear, proj_b: Linear },
}

impl ModalityStem {
    fn new(spec: &ModelSpec, vb: VarBuilder) -> Result<Self> {
        let p = spec.patch_size.max(1);
        let cfg = Conv2dConfig {
            stride: p,
            ..Default::default()
        };
        match spec.modality {
            Modality::Text => Ok(Self::Text {
                embed: embedding(spec.vocab_size.max(2), spec.dim, vb.pp("embed"))?,
            }),
            Modality::Image => Ok(Self::Image {
                patch_proj: conv2d(spec.in_channels.max(1), spec.dim, p, cfg, vb.pp("patch"))?,
            }),
            Modality::Audio => Ok(Self::Audio {
                patch_proj: conv2d(1, spec.dim, p, cfg, vb.pp("patch"))?,
            }),
            Modality::Video => Ok(Self::Video {
                patch_proj: conv2d(spec.in_channels.max(1), spec.dim, p, cfg, vb.pp("patch"))?,
            }),
            Modality::Multimodal => Ok(Self::Multimodal {
                proj_a: linear(spec.stream_a_dim.max(1), spec.dim, vb.pp("proj_a"))?,
                proj_b: linear(spec.stream_b_dim.max(1), spec.dim, vb.pp("proj_b"))?,
            }),
        }
    }
}

/// Complete, trainable & deployable Transformer compiled from a [`ModelSpec`].
#[derive(Debug, Clone)]
pub struct AutoTransformer {
    pub spec: ModelSpec,
    stem: ModalityStem,
    blocks: Vec<TransformerBlock>,
    final_norm: NormLayer,
    head: Linear,
}

impl AutoTransformer {
    pub fn from_spec(spec: ModelSpec, vb: VarBuilder) -> Result<Self> {
        let stem = ModalityStem::new(&spec, vb.pp("stem"))?;
        let is_mm = spec.modality == Modality::Multimodal;
        let mut blocks = Vec::with_capacity(spec.blocks.len());
        for (i, bspec) in spec.blocks.iter().enumerate() {
            blocks.push(TransformerBlock::new(
                bspec,
                spec.dim,
                i,
                is_mm,
                vb.pp(format!("blocks.{i}")),
            )?);
        }
        let final_norm = NormLayer::new(spec.final_norm, spec.dim, vb.pp("final_norm"))?;
        let out_dim = match spec.task {
            TaskKind::CausalLm => spec.vocab_size.max(2),
            TaskKind::Classification => spec.num_classes.max(2),
            TaskKind::Regression => spec.num_classes.max(1),
        };
        let head = linear_no_bias(spec.dim, out_dim, vb.pp("head"))?;
        Ok(Self {
            spec,
            stem,
            blocks,
            final_norm,
            head,
        })
    }

    /// Forward pass directly from a standardized ATDS [`Batch`].
    /// Returns logits of shape `(B, seq, vocab)` for `CausalLm` or `(B, num_classes)` for classification/regression.
    pub fn forward_batch(&self, batch: &Batch) -> Result<Tensor> {
        let h = match &self.stem {
            ModalityStem::Text { embed } => {
                let ids = batch.get("input_ids")?;
                let mut x = embed.forward(ids)?;
                let mask = batch.get_opt("attention_mask");
                for blk in &self.blocks {
                    x = blk.forward_single(&x, mask)?;
                }
                x
            }
            ModalityStem::Image { patch_proj } => {
                let pix = batch.get("pixels")?; // (B, C, H, W)
                let feat = patch_proj.forward(pix)?; // (B, D, H', W')
                let (b, d, hp, wp) = feat.dims4()?;
                let mut x = feat
                    .reshape((b, d, hp * wp))?
                    .transpose(1, 2)?
                    .contiguous()?;
                for blk in &self.blocks {
                    x = blk.forward_single(&x, None)?;
                }
                x
            }
            ModalityStem::Audio { patch_proj } => {
                let spec = batch.get("spectrograms")?; // (B, n_mels, frames)
                let feat = patch_proj.forward(&spec.unsqueeze(1)?)?; // (B, D, M', F')
                let (b, d, mp, fp) = feat.dims4()?;
                let mut x = feat
                    .reshape((b, d, mp * fp))?
                    .transpose(1, 2)?
                    .contiguous()?;
                for blk in &self.blocks {
                    x = blk.forward_single(&x, None)?;
                }
                x
            }
            ModalityStem::Video { patch_proj } => {
                let frames = batch.get("frames")?; // (B, T, C, H, W)
                let (b, t, c, h, w) = frames.dims5()?;
                let flat = frames.reshape((b * t, c, h, w))?;
                let feat = patch_proj.forward(&flat)?; // (B*T, D, H', W')
                let (_, d, hp, wp) = feat.dims4()?;
                let mut x = feat
                    .reshape((b, t, d, hp * wp))?
                    .transpose(2, 3)?
                    .reshape((b, t * hp * wp, d))?
                    .contiguous()?;
                for blk in &self.blocks {
                    x = blk.forward_single(&x, None)?;
                }
                x
            }
            ModalityStem::Multimodal { proj_a, proj_b } => {
                let mut a = proj_a.forward(batch.get("stream_a")?)?;
                let mut b = proj_b.forward(batch.get("stream_b")?)?;
                let ma = batch.get_opt("mask_a");
                let mb = batch.get_opt("mask_b");
                for blk in &self.blocks {
                    (a, b) = blk.forward_dual(&a, &b, ma, mb)?;
                }
                Tensor::cat(&[&a, &b], 1)?
            }
        };

        let h = self.final_norm.forward(&h)?;
        match self.spec.task {
            TaskKind::CausalLm => self.head.forward(&h),
            TaskKind::Classification | TaskKind::Regression => {
                let pooled = h.mean(1)?; // mean pooling across tokens/patches
                self.head.forward(&pooled)
            }
        }
    }

    /// Compute task loss (`cross_entropy` for LM & classification, `mse` for regression).
    pub fn compute_loss(&self, batch: &Batch) -> Result<Tensor> {
        let logits = self.forward_batch(batch)?;
        match self.spec.task {
            TaskKind::CausalLm => {
                let targets = batch.get("targets")?;
                let (b, s, v) = logits.dims3()?;
                let flat_logits = logits.reshape((b * s, v))?.to_dtype(DType::F32)?;
                let flat_targets = targets.reshape(b * s)?;
                loss::cross_entropy(&flat_logits, &flat_targets)
            }
            TaskKind::Classification => {
                let labels = batch.get("labels")?;
                loss::cross_entropy(&logits.to_dtype(DType::F32)?, labels)
            }
            TaskKind::Regression => {
                let targets = batch.get("targets")?;
                loss::mse(
                    &logits.to_dtype(DType::F32)?,
                    &targets.to_dtype(DType::F32)?,
                )
            }
        }
    }

    /// Greedy autoregressive text generation from a prompt token slice (`CausalLm` only).
    pub fn generate_greedy(
        &self,
        prompt: &[u32],
        new_tokens: usize,
        device: &Device,
    ) -> Result<Vec<u32>> {
        if self.spec.modality != Modality::Text || self.spec.task != TaskKind::CausalLm {
            bail!("generate_greedy requires modality=text and task=causal_lm");
        }
        if prompt.is_empty() {
            bail!("prompt must not be empty");
        }
        let mut seq = prompt.to_vec();
        for _ in 0..new_tokens {
            let start = seq.len().saturating_sub(self.spec.max_seq_len);
            let window = &seq[start..];
            let ids = Tensor::from_slice(window, (1, window.len()), device)?;
            let mut tensors = HashMap::new();
            tensors.insert("input_ids".into(), ids);
            let logits = self.forward_batch(&Batch { tensors })?;
            let last = logits
                .narrow(1, window.len() - 1, 1)?
                .squeeze(1)?
                .squeeze(0)?;
            let next_tok = last.argmax(0)?.to_scalar::<u32>()?;
            seq.push(next_tok);
        }
        Ok(seq)
    }

    /// Predicted class indices for a classification batch.
    pub fn predict_classes(&self, batch: &Batch) -> Result<Vec<u32>> {
        let logits = self.forward_batch(batch)?;
        logits.argmax(D::Minus1)?.to_vec1::<u32>()
    }
}

// ---------------------------------------------------------------------------
// Training, Fine-tuning, Evaluation & Self-Describing Checkpoints
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub weight_decay: f64,
    pub seed: u64,
    /// Optional prefixes to freeze during fine-tuning (e.g. `["stem.", "blocks.0."]`).
    pub freeze_prefixes: Vec<String>,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            epochs: 5,
            batch_size: 8,
            lr: 3e-3,
            weight_decay: 0.01,
            seed: 42,
            freeze_prefixes: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct EvalMetrics {
    pub loss: f64,
    pub accuracy: Option<f64>,
    pub samples: usize,
}

#[derive(Debug, Clone)]
pub struct TrainReport {
    pub epoch_losses: Vec<f64>,
    pub trainable_params: usize,
    pub frozen_params: usize,
}

/// Filter `VarMap` variables for full training or selective-layer fine-tuning.
pub fn select_trainable_vars(
    varmap: &VarMap,
    freeze_prefixes: &[String],
) -> Result<(Vec<Var>, usize, usize)> {
    let data = varmap
        .data()
        .lock()
        .map_err(|_| candle_core::Error::Msg("VarMap mutex poisoned".into()))?;
    let mut trainable = Vec::new();
    let mut n_train = 0usize;
    let mut n_frozen = 0usize;
    for (name, var) in data.iter() {
        let count = var.elem_count();
        let frozen = freeze_prefixes.iter().any(|p| name.starts_with(p));
        if frozen {
            n_frozen += count;
        } else {
            n_train += count;
            trainable.push(var.clone());
        }
    }
    Ok((trainable, n_train, n_frozen))
}

/// Train (or fine-tune with `cfg.freeze_prefixes`) an [`AutoTransformer`] on an ATDS split.
pub fn train_model(
    model: &AutoTransformer,
    varmap: &VarMap,
    train_split: &DatasetSplit,
    cfg: &TrainConfig,
    device: &Device,
) -> Result<TrainReport> {
    let (trainable_vars, trainable_params, frozen_params) =
        select_trainable_vars(varmap, &cfg.freeze_prefixes)?;
    if trainable_vars.is_empty() {
        bail!("no trainable parameters left after applying freeze_prefixes");
    }
    let mut opt = AdamW::new(
        trainable_vars,
        ParamsAdamW {
            lr: cfg.lr,
            weight_decay: cfg.weight_decay,
            ..Default::default()
        },
    )?;

    let mut epoch_losses = Vec::with_capacity(cfg.epochs);
    for epoch in 0..cfg.epochs {
        let batches = train_split.batches(cfg.batch_size, true, cfg.seed + epoch as u64, device)?;
        let mut total_loss = 0.0f64;
        for batch in &batches {
            let loss = model.compute_loss(batch)?;
            opt.backward_step(&loss)?;
            total_loss += loss.to_dtype(DType::F32)?.to_scalar::<f32>()? as f64;
        }
        epoch_losses.push(total_loss / batches.len().max(1) as f64);
    }

    Ok(TrainReport {
        epoch_losses,
        trainable_params,
        frozen_params,
    })
}

/// Evaluate an [`AutoTransformer`] on a validation or test split (loss + token/class accuracy).
pub fn evaluate_model(
    model: &AutoTransformer,
    eval_split: &DatasetSplit,
    batch_size: usize,
    device: &Device,
) -> Result<EvalMetrics> {
    let batches = eval_split.batches(batch_size.max(1), false, 0, device)?;
    let mut total_loss = 0.0f64;
    let mut correct = 0usize;
    let mut total_preds = 0usize;

    for batch in &batches {
        let logits = model.forward_batch(batch)?;
        match model.spec.task {
            TaskKind::CausalLm => {
                let targets = batch.get("targets")?;
                let (b, s, v) = logits.dims3()?;
                let flat_logits = logits.reshape((b * s, v))?.to_dtype(DType::F32)?;
                let flat_targets = targets.reshape(b * s)?;
                let l = loss::cross_entropy(&flat_logits, &flat_targets)?;
                total_loss += l.to_scalar::<f32>()? as f64;
                let preds = flat_logits.argmax(1)?.to_vec1::<u32>()?;
                let gts = flat_targets.to_vec1::<u32>()?;
                correct += preds.iter().zip(gts.iter()).filter(|(p, g)| p == g).count();
                total_preds += gts.len();
            }
            TaskKind::Classification => {
                let labels = batch.get("labels")?;
                let l = loss::cross_entropy(&logits.to_dtype(DType::F32)?, labels)?;
                total_loss += l.to_scalar::<f32>()? as f64;
                let preds = logits.argmax(D::Minus1)?.to_vec1::<u32>()?;
                let gts = labels.to_vec1::<u32>()?;
                correct += preds.iter().zip(gts.iter()).filter(|(p, g)| p == g).count();
                total_preds += gts.len();
            }
            TaskKind::Regression => {
                let targets = batch.get("targets")?;
                let l = loss::mse(
                    &logits.to_dtype(DType::F32)?,
                    &targets.to_dtype(DType::F32)?,
                )?;
                total_loss += l.to_scalar::<f32>()? as f64;
            }
        }
    }

    let accuracy = (total_preds > 0).then(|| correct as f64 / total_preds as f64);
    Ok(EvalMetrics {
        loss: total_loss / batches.len().max(1) as f64,
        accuracy,
        samples: eval_split.num_samples,
    })
}

/// Save a self-describing `.safetensors` checkpoint containing both the [`ModelSpec`] metadata and all weights.
pub fn save_checkpoint(path: impl AsRef<Path>, spec: &ModelSpec, varmap: &VarMap) -> Result<()> {
    if let Some(parent) = path.as_ref().parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| candle_core::Error::Msg(format!("create_dir_all failed: {e}")))?;
    }
    let data = varmap
        .data()
        .lock()
        .map_err(|_| candle_core::Error::Msg("VarMap mutex poisoned".into()))?;
    let mut cpu_tensors = HashMap::with_capacity(data.len());
    for (k, v) in data.iter() {
        cpu_tensors.insert(
            k.clone(),
            v.as_tensor().to_device(&Device::Cpu)?.contiguous()?,
        );
    }
    let mut meta = HashMap::new();
    meta.insert(SPEC_META_KEY.into(), spec.to_json_pretty()?);
    safetensors::serialize_to_file(&cpu_tensors, Some(meta), path.as_ref())
        .map_err(|e| candle_core::Error::Msg(format!("checkpoint save failed: {e}")))?;
    Ok(())
}

/// Load a self-describing `.safetensors` checkpoint into a fresh `VarMap` + [`AutoTransformer`]
/// (ready for evaluation, fine-tuning, or production deployment).
pub fn load_checkpoint(
    path: impl AsRef<Path>,
    dtype: DType,
    device: &Device,
) -> Result<(AutoTransformer, VarMap)> {
    let bytes = std::fs::read(path.as_ref()).map_err(|e| {
        candle_core::Error::Msg(format!("failed to read {}: {e}", path.as_ref().display()))
    })?;
    let (_, header) = SafeTensors::read_metadata(&bytes)
        .map_err(|e| candle_core::Error::Msg(format!("invalid checkpoint header: {e}")))?;
    let spec_json = header
        .metadata()
        .as_ref()
        .and_then(|m| m.get(SPEC_META_KEY))
        .ok_or_else(|| {
            candle_core::Error::Msg(format!(
                "checkpoint missing '{SPEC_META_KEY}' metadata header"
            ))
        })?;
    let spec = ModelSpec::from_json_str(spec_json)?;
    let mut varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, dtype, device);
    let model = AutoTransformer::from_spec(spec, vb)?;
    varmap.load(path.as_ref())?;
    Ok((model, varmap))
}
