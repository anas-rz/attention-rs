//! Load layers trained in PyTorch from a *bundle*: one safetensors file with the module's
//! `state_dict` (keys prefixed `model.`), optional extra tensors, and a JSON `config` in the
//! file's metadata. Bundles are written by the Python package `attention_rs_bridge`
//! (`save_bundle`), and the parity fixtures use the same format.
//!
//! The config names the module and its hyperparameters with the keys of the PyTorch builders, for
//! example `{"module": "mha", "dim": 512, "heads": 8, "dim_head": 64, "causal": true}`.
//! [`build_self_attention`] turns a config into the matching Rust layer; for whole models, keep a
//! layer's config inside your own config and build each layer from its prefix:
//!
//! ```no_run
//! use attention_rs::bundle::{Bundle, build_self_attention};
//! use candle_core::{DType, Device};
//!
//! # fn main() -> candle_core::Result<()> {
//! let bundle = Bundle::load("char_lm.safetensors", &Device::Cpu)?;
//! let vb = bundle.var_builder(DType::F32);
//! let attn_cfg = &bundle.config()["attention"];
//! let layer0 = build_self_attention(attn_cfg, vb.pp("blocks.0.attn"))?;
//! # Ok(())
//! # }
//! ```
//!
//! For a bundle that holds a single layer (its config *is* the layer config), use
//! [`Bundle::self_attention`].

use std::collections::HashMap;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use candle_core::{DType, Device, Result, Shape, Tensor, bail};
use candle_nn::VarBuilder;
use candle_nn::var_builder::SimpleBackend;
use serde_json::Value;

use crate::SelfAttention;
use crate::agent::AgentSelfAttention;
use crate::block_recurrent::{BlockRecurrentAttention, BlockRecurrentConfig};
use crate::fastformer::Fastformer;
use crate::flash::{Flash, FlashConfig, FlashNorm, Gau};
use crate::h_transformer::HAttention1D;
use crate::infini::InfiniAttention;
use crate::linear::LinearAttention;
use crate::linformer::LinformerAttention;
use crate::local::{LocalAttentionConfig, LocalMHA};
use crate::long_short::LongShortAttention;
use crate::memory_compressed::MemoryCompressedAttention;
use crate::memory_efficient::MemoryEfficientAttention;
use crate::mha::{Attention, AttentionConfig, RelPosBias};
use crate::nsa::{NsaConfig, SparseAttention};
use crate::nystrom::NystromAttention;
use crate::perceiver::PerceiverAttention;
use crate::performer::{PerformerAttention, Stabilizer};
use crate::reformer::{LshConfig, LshSelfAttention};
use crate::rela::ReLA;
use crate::routing::{RoutingAttention, RoutingConfig};
use crate::sinkhorn::{SinkhornConfig, SinkhornSelfAttention};
use crate::taylor::{TaylorConfig, TaylorSeriesLinearAttn};

/// The `format` value `attention_rs_bridge.save_bundle` writes into the metadata.
pub const FORMAT: &str = "attention-rs-bundle";

/// Modules [`build_self_attention`] builds. Keep in sync with `SEQUENCE_MODULES` in
/// `python/attention_rs_bridge/__init__.py`.
pub const SELF_ATTENTION_MODULES: &[&str] = &[
    "mha",
    "memory_efficient",
    "linear",
    "performer",
    "linformer",
    "nystrom",
    "local_mha",
    "fastformer",
    "memory_compressed",
    "rela",
    "gau",
    "flash",
    "long_short",
    "h_transformer",
    "agent",
    "taylor",
    "infini",
    "perceiver",
    "sinkhorn",
    "routing",
    "reformer",
    "nsa",
    "block_recurrent",
];

/// A boxed layer that can be shared across threads (e.g. by a server).
pub type DynSelfAttention = Box<dyn SelfAttention + Send + Sync>;

/// The contents of a bundle file.
#[derive(Debug, Clone)]
pub struct Bundle {
    config: Value,
    tensors: HashMap<String, Tensor>,
    device: Device,
}

impl Bundle {
    /// Read a bundle, placing its tensors on `device`.
    pub fn load(path: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)
            .map_err(|e| candle_core::Error::msg(format!("{}: {e}", path.display())))?;
        Self::from_bytes(&bytes, device)
    }

    /// Parse a bundle from memory.
    pub fn from_bytes(bytes: &[u8], device: &Device) -> Result<Self> {
        let (_, meta) = safetensors::SafeTensors::read_metadata(bytes)
            .map_err(|e| candle_core::Error::msg(format!("not a safetensors file: {e}")))?;
        let Some(config) = meta.metadata().as_ref().and_then(|m| m.get("config")) else {
            bail!("no `config` in the safetensors metadata (write bundles with save_bundle)");
        };
        let config = serde_json::from_str(config)
            .map_err(|e| candle_core::Error::msg(format!("bundle config is not JSON: {e}")))?;
        let tensors = candle_core::safetensors::load_buffer(bytes, device)?;
        Ok(Self {
            config,
            tensors,
            device: device.clone(),
        })
    }

    /// The JSON config stored with the weights.
    pub fn config(&self) -> &Value {
        &self.config
    }

    /// An extra (non-weight) tensor, such as a reference input saved with the model.
    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }

    /// A `VarBuilder` over the weights (`model.` stripped), converting them to `dtype`.
    pub fn var_builder(&self, dtype: DType) -> VarBuilder<'static> {
        let weights: HashMap<String, Tensor> = self
            .tensors
            .iter()
            .filter_map(|(k, v)| k.strip_prefix("model.").map(|k| (k.to_string(), v.clone())))
            .collect();
        VarBuilder::from_tensors(weights, dtype, &self.device)
    }

    /// Build the layer when the whole bundle is one layer (its config is the layer config), in f32.
    pub fn self_attention(&self) -> Result<DynSelfAttention> {
        self.self_attention_with_dtype(DType::F32)
    }

    /// Build the layer when the whole bundle is one layer, casting weights to `dtype`.
    pub fn self_attention_with_dtype(&self, dtype: DType) -> Result<DynSelfAttention> {
        build_self_attention(&self.config, self.var_builder(dtype))
    }
}

/// Shared [`candle_core::safetensors::MmapedSafetensors`] adapter so multiple [`VarBuilder`]s
/// derived from an [`MmapBundle`] reuse the same memory mapping without remapping the file.
struct SharedMmap(Arc<candle_core::safetensors::MmapedSafetensors>);

impl SimpleBackend for SharedMmap {
    fn get(
        &self,
        s: Shape,
        name: &str,
        h: candle_nn::Init,
        dtype: DType,
        dev: &Device,
    ) -> Result<Tensor> {
        SimpleBackend::get(self.0.as_ref(), s, name, h, dtype, dev)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
        SimpleBackend::get_unchecked(self.0.as_ref(), name, dtype, dev)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        SimpleBackend::contains_tensor(self.0.as_ref(), name)
    }
}

/// Read only the safetensors JSON header from `path` (first `8 + header_len` bytes) and parse the
/// embedded bundle `config` without loading the weight payload into heap memory.
fn read_bundle_config_from_header(path: &Path) -> Result<Value> {
    const MAX_HEADER_BYTES: usize = 100 * 1024 * 1024;
    let mut file = std::fs::File::open(path)
        .map_err(|e| candle_core::Error::msg(format!("{}: {e}", path.display())))?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|e| candle_core::Error::msg(format!("{}: {e}", path.display())))?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        bail!(
            "{}: invalid safetensors header length ({header_len})",
            path.display()
        );
    }
    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes)
        .map_err(|e| candle_core::Error::msg(format!("{}: {e}", path.display())))?;
    let header: Value = serde_json::from_slice(&header_bytes).map_err(|e| {
        candle_core::Error::msg(format!(
            "{}: invalid safetensors header: {e}",
            path.display()
        ))
    })?;
    let Some(config_str) = header
        .get("__metadata__")
        .and_then(|m| m.get("config"))
        .and_then(Value::as_str)
    else {
        bail!("no `config` in the safetensors metadata (write bundles with save_bundle)");
    };
    serde_json::from_str(config_str)
        .map_err(|e| candle_core::Error::msg(format!("bundle config is not JSON: {e}")))
}

/// Memory-mapped bundle for zero-copy, lazy tensor loading.
///
/// Unlike [`Bundle::load`], [`MmapBundle::open`] reads only the safetensors metadata header and
/// maps the file into virtual memory, loading individual tensors onto `device` only when requested.
#[derive(Clone)]
pub struct MmapBundle {
    config: Value,
    mmap: Arc<candle_core::safetensors::MmapedSafetensors>,
    device: Device,
}

impl std::fmt::Debug for MmapBundle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MmapBundle")
            .field("config", &self.config)
            .field("device", &self.device)
            .finish_non_exhaustive()
    }
}

impl MmapBundle {
    /// Open a bundle via `mmap`, reading only its header for the config.
    ///
    /// # Safety
    ///
    /// Inherited from `memmap2::MmapOptions::map`: the underlying file must not be truncated or
    /// modified concurrently while the [`MmapBundle`] (or any [`VarBuilder`] created from it) is
    /// alive.
    pub unsafe fn open(path: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let path = path.as_ref();
        let config = read_bundle_config_from_header(path)?;
        // SAFETY: Caller upholds the mmap file-immutability contract documented above.
        let mmap = unsafe { candle_core::safetensors::MmapedSafetensors::new(path)? };
        Ok(Self {
            config,
            mmap: Arc::new(mmap),
            device: device.clone(),
        })
    }

    /// The JSON config stored with the weights.
    pub fn config(&self) -> &Value {
        &self.config
    }

    /// Lazily load a single extra (non-weight) tensor onto the bundle's device.
    pub fn tensor(&self, name: &str) -> Result<Option<Tensor>> {
        if !self.mmap.contains_tensor(name) {
            return Ok(None);
        }
        self.mmap.load(name, &self.device).map(Some)
    }

    /// A lazy, memory-mapped `VarBuilder` over the weights (`model.` prefix), converting tensors
    /// to `dtype` on demand.
    pub fn var_builder(&self, dtype: DType) -> VarBuilder<'static> {
        let backend: Box<dyn SimpleBackend> = Box::new(SharedMmap(Arc::clone(&self.mmap)));
        VarBuilder::from_backend(backend, dtype, self.device.clone()).pp("model")
    }

    /// Build the layer when the whole bundle is one layer, in f32.
    pub fn self_attention(&self) -> Result<DynSelfAttention> {
        self.self_attention_with_dtype(DType::F32)
    }

    /// Build the layer when the whole bundle is one layer, casting weights to `dtype`.
    pub fn self_attention_with_dtype(&self, dtype: DType) -> Result<DynSelfAttention> {
        build_self_attention(&self.config, self.var_builder(dtype))
    }
}

/// Typed access to a layer config, with errors that name the missing key.
#[derive(Debug, Clone, Copy)]
pub struct LayerConfig<'a>(pub &'a Value);

impl LayerConfig<'_> {
    pub fn module(&self) -> Result<&str> {
        self.0
            .get("module")
            .and_then(Value::as_str)
            .ok_or_else(|| candle_core::Error::msg("config has no `module`"))
    }

    pub fn usize(&self, key: &str) -> Result<usize> {
        self.opt_usize(key)?
            .ok_or_else(|| candle_core::Error::msg(format!("config needs `{key}` (an integer)")))
    }

    pub fn opt_usize(&self, key: &str) -> Result<Option<usize>> {
        match self.0.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => v.as_u64().map(|v| Some(v as usize)).ok_or_else(|| {
                candle_core::Error::msg(format!("config `{key}` must be an integer"))
            }),
        }
    }

    /// Missing or `null` means `false`.
    pub fn bool(&self, key: &str) -> Result<bool> {
        match self.0.get(key) {
            None | Some(Value::Null) => Ok(false),
            Some(v) => v
                .as_bool()
                .ok_or_else(|| candle_core::Error::msg(format!("config `{key}` must be a bool"))),
        }
    }

    pub fn bool_or(&self, key: &str, default: bool) -> Result<bool> {
        match self.0.get(key) {
            None | Some(Value::Null) => Ok(default),
            Some(_) => self.bool(key),
        }
    }

    pub fn str(&self, key: &str) -> Result<&str> {
        self.0
            .get(key)
            .and_then(Value::as_str)
            .ok_or_else(|| candle_core::Error::msg(format!("config needs `{key}` (a string)")))
    }

    fn dim_head(&self) -> Result<usize> {
        match self.opt_usize("dim_head")? {
            Some(d) => Ok(d),
            None => Ok(self.usize("dim")? / self.usize("heads")?),
        }
    }
}

/// The `AttentionConfig` for an `"mha"` config: `dim`, `heads`, `dim_head`, `causal`, `kv_heads`,
/// `rotary_dim`, `alibi`, `rel_pos`, `dim_context` and the x-transformers options under `xt`.
pub fn attention_config(cfg: &Value) -> Result<AttentionConfig> {
    let c = LayerConfig(cfg);
    let mut a = AttentionConfig::new(c.usize("dim")?, c.usize("heads")?, c.dim_head()?)
        .causal(c.bool("causal")?);
    if let Some(kv) = c.opt_usize("kv_heads")? {
        a = a.kv_heads(kv);
    }
    if let Some(r) = c.opt_usize("rotary_dim")? {
        a = a.rotary_dim(r);
    }
    if c.bool("alibi")? {
        a = a.alibi(true);
    }
    if let Some(dc) = c.opt_usize("dim_context")? {
        a = a.dim_context(dc);
    }
    if let Some(rp) = cfg.get("rel_pos").filter(|v| !v.is_null()) {
        let r = LayerConfig(rp);
        a = a.rel_pos(match r.str("kind")? {
            "t5" => RelPosBias::T5 {
                num_buckets: r.usize("num_buckets")?,
                max_distance: r.usize("max_distance")?,
            },
            "dynamic" => RelPosBias::Dynamic {
                dim: r.usize("dim")?,
                depth: r.usize("depth")?,
                log_distance: r.bool("log_distance")?,
                norm: r.bool("norm")?,
            },
            other => bail!("unknown rel_pos kind `{other}` (expected t5 or dynamic)"),
        });
    }
    apply_xt_options(a, cfg.get("xt"))
}

/// x-transformers `Attention` kwargs (the `xt` object) on top of `cfg`. Unknown keys are an
/// error, so a config can't silently build less than it asks for.
fn apply_xt_options(mut cfg: AttentionConfig, xt: Option<&Value>) -> Result<AttentionConfig> {
    let Some(xt) = xt.and_then(Value::as_object) else {
        return Ok(cfg);
    };
    let num = |key: &str| -> Result<f64> {
        xt.get(key)
            .and_then(Value::as_f64)
            .ok_or_else(|| candle_core::Error::msg(format!("xt.{key} must be a number")))
    };
    let int = |key: &str| -> Result<usize> {
        xt.get(key)
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .ok_or_else(|| candle_core::Error::msg(format!("xt.{key} must be an integer")))
    };
    let flag = |key: &str| -> Result<bool> {
        xt.get(key)
            .and_then(Value::as_bool)
            .ok_or_else(|| candle_core::Error::msg(format!("xt.{key} must be a bool")))
    };
    for key in xt.keys() {
        let k = key.as_str();
        cfg = match k {
            "qk_norm" => cfg.qk_norm(flag(k)?),
            "qk_norm_groups" => cfg.qk_norm_groups(int(k)?),
            "qk_norm_scale" => cfg.qk_norm_scale(num(k)?),
            "qk_norm_dim_scale" => cfg.qk_norm_dim_scale(flag(k)?),
            "num_mem_kv" => cfg.num_mem_kv(int(k)?),
            "add_zero_kv" => cfg.add_zero_kv(flag(k)?),
            "pre_talking_heads" => cfg.pre_talking_heads(flag(k)?),
            "post_talking_heads" => cfg.post_talking_heads(flag(k)?),
            "sparse_topk" => cfg.sparse_topk(int(k)?),
            // x-transformers splits this into a flag and a value; the flag alone means 50.
            "softclamp_logits" if flag(k)? => {
                cfg.logit_softclamp(match xt.get("logit_softclamp_value") {
                    Some(_) => num("logit_softclamp_value")?,
                    None => 50.0,
                })
            }
            "softclamp_logits" | "logit_softclamp_value" => cfg,
            "head_scale" => cfg.head_scale(flag(k)?),
            "gate_values" => cfg.gate_values(flag(k)?),
            "output_gate" => cfg.output_gate(flag(k)?),
            "head_learned_sink" => cfg.head_learned_sink(flag(k)?),
            // Like softclamp: a flag plus a dimension.
            "use_latent_q" if flag(k)? => cfg.latent_q(int("dim_latent_q")?),
            "use_latent_kv" if flag(k)? => cfg.latent_kv(int("dim_latent_kv")?),
            "use_latent_q" | "use_latent_kv" | "dim_latent_q" | "dim_latent_kv" => cfg,
            "latent_rope_subheads" => cfg.latent_rope_subheads(int(k)?),
            other => bail!("x-transformers option `{other}` is not supported"),
        };
    }
    Ok(cfg)
}

/// The `LshConfig` for a `"reformer"` config.
pub fn lsh_config(cfg: &Value) -> Result<LshConfig> {
    let c = LayerConfig(cfg);
    let mut l = LshConfig::new(c.usize("dim")?, c.usize("heads")?, c.dim_head()?);
    l.bucket_size = c.usize("bucket_size")?;
    l.n_hashes = c.usize("n_hashes")?;
    l.causal = c.bool("causal")?;
    l.random_rotations_per_head = c.bool("rotations_per_head")?;
    l.attend_across_buckets = c.bool("attend_across_buckets")?;
    l.num_mem_kv = c.opt_usize("num_mem_kv")?.unwrap_or(0);
    l.one_value_head = c.bool("one_value_head")?;
    l.use_full_attn = c.bool("use_full_attn")?;
    l.rotary = c.bool("rotary")?;
    Ok(l)
}

fn flash_norm(c: &LayerConfig) -> Result<FlashNorm> {
    Ok(match c.str("norm")? {
        "layer" => FlashNorm::LayerNorm,
        "scale" => FlashNorm::ScaleNorm,
        other => bail!("unknown norm `{other}` (expected layer or scale)"),
    })
}

/// Infini-attention over consecutive segments of `segment_len`, from an empty memory, as the
/// PyTorch side's `forward` runs it.
struct Segmented {
    attn: InfiniAttention,
    segment_len: usize,
}

impl SelfAttention for Segmented {
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        if mask.is_some() {
            bail!("masking is not supported for Infini-attention");
        }
        Ok(self.attn.forward_segments(x, self.segment_len, None)?.0)
    }
}

/// Build the Rust layer for a sequence-module config (one of [`SELF_ATTENTION_MODULES`]) from the
/// weights under `vb`. It computes what `attention_rs_bridge.SelfAttention(config)` computes in
/// PyTorch.
///
/// Notes on a few modules:
/// * `performer`: causal key stabilisation follows performer-pytorch (`"causal_key_stabilizer":
///   "per_sequence"`, the default here) unless the config says `"none"`.
/// * `reformer`: the LSH rotations come from a fixed seed; PyTorch draws new ones on every call.
/// * `infini`: runs segments of `segment_len` (default: the whole input as one segment).
/// * `sinkhorn`, `routing`: `n` is the sequence length the module was built for.
pub fn build_self_attention(cfg: &Value, vb: VarBuilder) -> Result<DynSelfAttention> {
    let c = LayerConfig(cfg);
    let module = c.module()?;
    let dim = c.usize("dim")?;
    // GAU and FLASH are single-headed and take no `heads`.
    let heads = if matches!(module, "gau" | "flash") {
        1
    } else {
        c.usize("heads")?
    };
    let causal = c.bool("causal")?;
    Ok(match module {
        "mha" => {
            if c.opt_usize("dim_context")?.is_some() {
                bail!(
                    "`dim_context` makes this cross-attention: build `Attention` from `attention_config`"
                );
            }
            Box::new(Attention::new(attention_config(cfg)?, vb)?)
        }
        "memory_efficient" => Box::new(MemoryEfficientAttention::new(
            dim,
            heads,
            c.dim_head()?,
            causal,
            c.usize("q_bucket_size")?,
            c.usize("k_bucket_size")?,
            vb,
        )?),
        "linear" => Box::new(LinearAttention::new(dim, heads, c.dim_head()?, causal, vb)?),
        "performer" => {
            let mut p = PerformerAttention::new(
                dim,
                heads,
                c.dim_head()?,
                c.opt_usize("nb_features")?,
                causal,
                vb,
            )?;
            let stabilizer = match cfg.get("causal_key_stabilizer").and_then(Value::as_str) {
                None | Some("per_sequence") => Stabilizer::PerSequence,
                Some("none") => Stabilizer::None,
                Some(other) => bail!("unknown causal_key_stabilizer `{other}`"),
            };
            p.fast_attention_mut().set_causal_key_stabilizer(stabilizer);
            Box::new(p)
        }
        "linformer" => Box::new(LinformerAttention::new(
            dim,
            c.usize("seq_len")?,
            c.usize("k")?,
            heads,
            c.dim_head()?,
            c.bool("share_kv")?,
            vb,
        )?),
        "nystrom" => Box::new(NystromAttention::new(
            dim,
            heads,
            c.dim_head()?,
            c.usize("num_landmarks")?,
            c.usize("pinv_iterations")?,
            c.bool("residual")?,
            c.usize("residual_conv_kernel")?,
            vb,
        )?),
        "local_mha" => {
            let local = LocalAttentionConfig::new(c.usize("window_size")?, causal)
                .exact_windowsize(c.bool("exact_windowsize")?);
            Box::new(LocalMHA::new(dim, heads, c.dim_head()?, local, true, vb)?)
        }
        "fastformer" => Box::new(Fastformer::new(
            dim,
            heads,
            c.dim_head()?,
            c.bool("rotary")?,
            vb,
        )?),
        "memory_compressed" => Box::new(MemoryCompressedAttention::new(
            dim,
            heads,
            causal,
            c.usize("compression_factor")?,
            vb,
        )?),
        "rela" => Box::new(ReLA::new(
            dim,
            heads,
            c.dim_head()?,
            causal,
            c.usize("num_memory_kv")?,
            c.bool("relu_squared")?,
            vb,
        )?),
        "gau" => Box::new(Gau::new(
            dim,
            c.usize("query_key_dim")?,
            2.0,
            c.bool("add_residual")?,
            causal,
            c.bool("laplace")?,
            flash_norm(&c)?,
            vb,
        )?),
        "flash" => {
            let mut f = FlashConfig::new(dim, c.usize("group_size")?, c.usize("query_key_dim")?);
            f.causal = causal;
            f.rotary_dim = c.opt_usize("rotary_dim")?;
            f.norm = flash_norm(&c)?;
            f.shift_tokens = c.bool("shift_tokens")?;
            f.laplace_attn_fn = c.bool("laplace")?;
            f.reduce_group_non_causal_attn = c.bool("reduce_group")?;
            Box::new(Flash::new(f, vb)?)
        }
        "long_short" => Box::new(LongShortAttention::new(
            dim,
            heads,
            c.dim_head()?,
            causal,
            c.usize("window_size")?,
            c.usize("segment_size")?,
            c.usize("r")?,
            vb,
        )?),
        "h_transformer" => Box::new(HAttention1D::new(
            dim,
            heads,
            c.dim_head()?,
            c.usize("block_size")?,
            c.bool("rotary")?,
            vb,
        )?),
        "agent" => Box::new(AgentSelfAttention::new(
            dim,
            c.usize("num_agent_tokens")?,
            heads,
            c.dim_head()?,
            c.bool("talking_heads")?,
            c.bool("gate")?,
            vb,
        )?),
        "taylor" => {
            let mut t = TaylorConfig::new(dim, heads, c.dim_head()?);
            t.causal = causal;
            t.one_headed_kv = c.bool("one_headed_kv")?;
            t.rotary_emb = c.bool("rotary_emb")?;
            t.gate_value_heads = c.bool("gate_value_heads")?;
            t.prenorm = c.bool("prenorm")?;
            t.shift_tokens = c.bool("shift_tokens")?;
            t.remove_even_power_dups = c.bool("remove_even_power_dups")?;
            Box::new(TaylorSeriesLinearAttn::new(t, vb)?)
        }
        "infini" => {
            let attn = InfiniAttention::new(
                dim,
                heads,
                c.dim_head()?,
                c.bool("use_mem_delta_rule")?,
                c.bool("learned_delta_update")?,
                vb,
            )?;
            let segment_len = c.opt_usize("segment_len")?.unwrap_or(usize::MAX);
            Box::new(Segmented { attn, segment_len })
        }
        "perceiver" => {
            if c.opt_usize("dim_context")?.is_some() {
                bail!(
                    "`dim_context` makes this cross-attention: build `PerceiverAttention` directly"
                );
            }
            if c.bool("inverted")? {
                bail!(
                    "inverted attention is a per-call option: build `PerceiverAttention` directly"
                );
            }
            Box::new(PerceiverAttention::new(
                dim,
                None,
                heads,
                c.dim_head()?,
                c.bool("queries_contribute_kv")?,
                c.bool("prenorm")?,
                vb,
            )?)
        }
        "sinkhorn" => {
            let mut s = SinkhornConfig::new(
                dim,
                heads,
                c.dim_head()?,
                c.usize("bucket_size")?,
                c.usize("n")?,
            );
            s.kv_bucket_size = c.opt_usize("kv_bucket_size")?;
            s.causal = causal;
            s.n_sortcut = c.opt_usize("n_sortcut")?.unwrap_or(0);
            s.use_simple_sort_net = c.bool("simple_sort_net")?;
            s.n_local_attn_heads = c.opt_usize("n_local_attn_heads")?.unwrap_or(0);
            s.n_top_buckets = c.opt_usize("n_top_buckets")?.unwrap_or(1);
            Box::new(SinkhornSelfAttention::new(s, vb)?)
        }
        "routing" => {
            let mut r = RoutingConfig::new(
                dim,
                heads,
                c.dim_head()?,
                c.usize("n")?,
                c.usize("window_size")?,
            );
            r.causal = causal;
            r.local_attn_heads = c.opt_usize("local_attn_heads")?.unwrap_or(0);
            r.local_attn_window_size = c.opt_usize("local_attn_window_size")?;
            r.local_attn_radius_blocks = c.opt_usize("local_attn_radius_blocks")?.unwrap_or(1);
            r.num_mem_kv = c.opt_usize("num_mem_kv")?.unwrap_or(0);
            r.shared_qk = c.bool("shared_qk")?;
            r.rotary = c.bool("rotary")?;
            Box::new(RoutingAttention::new(r, vb)?)
        }
        "reformer" => Box::new(LshSelfAttention::new(lsh_config(cfg)?, vb)?),
        "nsa" => {
            let mut n = NsaConfig::new(
                dim,
                c.dim_head()?,
                heads,
                c.usize("sliding_window_size")?,
                c.usize("compress_block_size")?,
                c.usize("compress_block_sliding_stride")?,
                c.usize("selection_block_size")?,
                c.usize("num_selected_blocks")?,
            );
            n.kv_heads = c.opt_usize("kv_heads")?;
            n.num_compressed_mem_kv = c.opt_usize("num_compressed_mem_kv")?.unwrap_or(1);
            n.causal = causal;
            n.use_diff_topk = c.bool("use_diff_topk")?;
            n.query_heads_share_selected_kv = c.bool_or("share_selected_kv", true)?;
            Box::new(SparseAttention::new(n, vb)?)
        }
        "block_recurrent" => {
            let mut b = BlockRecurrentConfig::new(
                dim,
                heads,
                c.dim_head()?,
                c.usize("block_width")?,
                c.usize("num_state_vectors")?,
            );
            b.qk_rmsnorm = c.bool_or("qk_rmsnorm", b.qk_rmsnorm)?;
            if let Some(base) = c.opt_usize("xpos_scale_base")? {
                b.xpos_scale_base = base as f64;
            }
            Box::new(BlockRecurrentAttention::new(b, vb)?)
        }
        other => bail!(
            "`{other}` is not a sequence module; build it with its typed API from `Bundle::var_builder` \
             (sequence modules: {})",
            SELF_ATTENTION_MODULES.join(", ")
        ),
    })
}
