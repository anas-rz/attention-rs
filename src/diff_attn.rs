//! Differential Attention (Ye et al., Microsoft 2024, "Differential Transformer").
//!
//! Computes attention as the difference of two separate softmax maps to cancel attention noise:
//!
//! `DiffAttn(X) = (softmax(Q₁ K₁ᵀ / √d) − λ · softmax(Q₂ K₂ᵀ / √d)) V`
//!
//! where `λ = exp(λ_q1 · λ_k1) − exp(λ_q2 · λ_k2) + λ_init(l)` and `λ_init(l) = 0.8 − 0.6 · exp(−0.3 · l)`,
//! followed by per-head RMSNorm scaled by `(1 − λ_init)`.
//!
//! Supports GQA (`KvRepeatLayout`), RoPE (including YaRN/NTK/Llama3), causal masking, key padding
//! masks, and incremental decoding via [`CachedAttention`] (`KvCache`).

use candle_core::{D, DType, Result, Tensor};
use candle_nn::{Init, Linear, Module, VarBuilder, linear_no_bias};

use crate::SelfAttention;
use crate::cache::{CachedAttention, KvCache};
use crate::positional::{RopeScaling, RotaryEmbedding, RotaryLayout};
use crate::utils::{
    KvRepeatLayout, MASK_VALUE, causal_mask, masked_fill, merge_heads, mm, repeat_kv_with_layout,
    softmax_last_dim_f32, split_heads,
};

/// Configuration for [`DifferentialAttention`].
#[derive(Debug, Clone)]
pub struct DiffAttentionConfig {
    pub dim: usize,
    /// Number of differential heads. Each head uses two query/key sub-heads of size `dim_head`
    /// and one value head of size `2 * dim_head`.
    pub heads: usize,
    /// Per-sub-head query/key dimension (`V` has dimension `2 * dim_head`).
    pub dim_head: usize,
    /// Number of key/value heads (`None` means `heads`).
    pub kv_heads: Option<usize>,
    pub kv_repeat_layout: KvRepeatLayout,
    pub causal: bool,
    pub rotary: bool,
    pub rotary_theta: f64,
    pub rotary_layout: RotaryLayout,
    pub rotary_scaling: RopeScaling,
    /// 0-based layer index used for `λ_init(l) = 0.8 − 0.6 · exp(−0.3 · l)`.
    pub layer_idx: usize,
    pub norm_eps: f64,
}

impl DiffAttentionConfig {
    pub fn new(dim: usize, heads: usize, dim_head: usize) -> Self {
        Self {
            dim,
            heads,
            dim_head,
            kv_heads: None,
            kv_repeat_layout: KvRepeatLayout::Contiguous,
            causal: true,
            rotary: true,
            rotary_theta: 10_000.0,
            rotary_layout: RotaryLayout::HalfSplit,
            rotary_scaling: RopeScaling::None,
            layer_idx: 0,
            norm_eps: 1e-5,
        }
    }

    pub fn kv_heads(mut self, kv_heads: usize) -> Self {
        self.kv_heads = Some(kv_heads);
        self
    }

    pub fn kv_repeat_layout(mut self, layout: KvRepeatLayout) -> Self {
        self.kv_repeat_layout = layout;
        self
    }

    pub fn causal(mut self, causal: bool) -> Self {
        self.causal = causal;
        self
    }

    pub fn rotary(mut self, rotary: bool) -> Self {
        self.rotary = rotary;
        self
    }

    pub fn rotary_theta(mut self, theta: f64) -> Self {
        self.rotary_theta = theta;
        self
    }

    pub fn rotary_layout(mut self, layout: RotaryLayout) -> Self {
        self.rotary_layout = layout;
        self
    }

    pub fn rotary_scaling(mut self, scaling: RopeScaling) -> Self {
        self.rotary_scaling = scaling;
        self
    }

    pub fn layer_idx(mut self, layer_idx: usize) -> Self {
        self.layer_idx = layer_idx;
        self
    }
}

/// Paper formula: `λ_init(l) = 0.8 - 0.6 * exp(-0.3 * l)` (0-based layer index).
pub fn diff_lambda_init(layer_idx: usize) -> f64 {
    0.8 - 0.6 * (-0.3 * layer_idx as f64).exp()
}

/// Differential Multi-Head / Grouped-Query Attention block.
#[derive(Debug, Clone)]
pub struct DifferentialAttention {
    cfg: DiffAttentionConfig,
    kv_heads: usize,
    lambda_init: f64,
    scale: f64,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
    lambda_q1: Tensor,
    lambda_k1: Tensor,
    lambda_q2: Tensor,
    lambda_k2: Tensor,
    subln_weight: Tensor,
    rotary: Option<RotaryEmbedding>,
}

impl DifferentialAttention {
    pub fn new(cfg: DiffAttentionConfig, vb: VarBuilder) -> Result<Self> {
        let kv_heads = cfg.kv_heads.unwrap_or(cfg.heads);
        if cfg.heads == 0 || kv_heads == 0 || cfg.dim_head == 0 {
            candle_core::bail!(
                "DifferentialAttention heads ({}), kv_heads ({kv_heads}), and dim_head ({}) must be > 0",
                cfg.heads,
                cfg.dim_head
            );
        }
        if !cfg.heads.is_multiple_of(kv_heads) {
            candle_core::bail!(
                "DifferentialAttention heads ({}) must be divisible by kv_heads ({kv_heads})",
                cfg.heads
            );
        }
        let q_dim = 2 * cfg.heads * cfg.dim_head;
        let k_dim = 2 * kv_heads * cfg.dim_head;
        let v_dim = 2 * kv_heads * cfg.dim_head;
        let out_in = 2 * cfg.heads * cfg.dim_head;
        let rotary = cfg
            .rotary
            .then(|| {
                RotaryEmbedding::from_config(
                    cfg.dim_head,
                    cfg.rotary_theta,
                    cfg.rotary_layout,
                    cfg.rotary_scaling,
                    vb.device(),
                )
            })
            .transpose()?;
        let lam_init = Init::Randn {
            mean: 0.0,
            stdev: 0.1,
        };
        Ok(Self {
            lambda_init: diff_lambda_init(cfg.layer_idx),
            scale: (cfg.dim_head as f64).powf(-0.5),
            kv_heads,
            to_q: linear_no_bias(cfg.dim, q_dim, vb.pp("to_q"))?,
            to_k: linear_no_bias(cfg.dim, k_dim, vb.pp("to_k"))?,
            to_v: linear_no_bias(cfg.dim, v_dim, vb.pp("to_v"))?,
            to_out: linear_no_bias(out_in, cfg.dim, vb.pp("to_out"))?,
            lambda_q1: vb.get_with_hints(cfg.dim_head, "lambda_q1", lam_init)?,
            lambda_k1: vb.get_with_hints(cfg.dim_head, "lambda_k1", lam_init)?,
            lambda_q2: vb.get_with_hints(cfg.dim_head, "lambda_q2", lam_init)?,
            lambda_k2: vb.get_with_hints(cfg.dim_head, "lambda_k2", lam_init)?,
            subln_weight: vb.pp("subln").get_with_hints(
                2 * cfg.dim_head,
                "weight",
                Init::Const(1.0),
            )?,
            rotary,
            cfg,
        })
    }

    fn compute_lambda(&self, dtype: DType) -> Result<Tensor> {
        let dot1 = (&self.lambda_q1.to_dtype(DType::F32)?
            * &self.lambda_k1.to_dtype(DType::F32)?)?
            .sum_all()?
            .exp()?;
        let dot2 = (&self.lambda_q2.to_dtype(DType::F32)?
            * &self.lambda_k2.to_dtype(DType::F32)?)?
            .sum_all()?
            .exp()?;
        let lam = ((dot1 - dot2)? + self.lambda_init)?;
        if dtype == DType::F32 {
            Ok(lam)
        } else {
            lam.to_dtype(dtype)
        }
    }

    fn rms_norm_head(&self, x: &Tensor) -> Result<Tensor> {
        let orig = x.dtype();
        let upcast = matches!(orig, DType::F16 | DType::BF16);
        let xf = if upcast {
            x.to_dtype(DType::F32)?
        } else {
            x.clone()
        };
        let rms = (xf.sqr()?.mean_keepdim(D::Minus1)? + self.cfg.norm_eps)?.sqrt()?;
        let normed = xf.broadcast_div(&rms)?;
        let normed = if upcast {
            normed.to_dtype(orig)?
        } else {
            normed
        };
        normed.broadcast_mul(&self.subln_weight)
    }

    fn attend_diff(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        key_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        // q: (b, 2*h, i, d), k: (b, 2*kvh, j, d), v: (b, kvh, j, 2*d)
        let (b, two_h, i, d) = q.dims4()?;
        let h = two_h / 2;
        let j = k.dim(2)?;
        let n_rep = h / self.kv_heads;

        // Repeat k pairs per KV head: reshape k to (b, kvh, 2, j, d) -> repeat kvh -> (b, h, 2, j, d)
        let k = if n_rep == 1 {
            k.clone()
        } else {
            // Keep pair dimension bound to its KV head by folding (2, d) before repeat_kv_with_layout
            let k_pair = k
                .reshape((b, self.kv_heads, 2, j, d))?
                .transpose(2, 3)?
                .contiguous()?
                .reshape((b, self.kv_heads, j, 2 * d))?;
            repeat_kv_with_layout(&k_pair, n_rep, self.cfg.kv_repeat_layout)?
                .reshape((b, h, j, 2, d))?
                .transpose(2, 3)?
                .contiguous()?
                .reshape((b, 2 * h, j, d))?
        };
        let v = repeat_kv_with_layout(v, n_rep, self.cfg.kv_repeat_layout)?; // (b, h, j, 2*d)

        let mut sim = (mm(q, &k.t()?)? * self.scale)?; // (b, 2*h, i, j)
        if let Some(mask) = key_mask {
            let cond = mask.eq(0u8)?.reshape((b, 1, 1, j))?;
            sim = masked_fill(&sim, &cond, MASK_VALUE)?;
        }
        if self.cfg.causal {
            sim = masked_fill(&sim, &causal_mask(i, j, q.device())?, MASK_VALUE)?;
        }
        let attn = softmax_last_dim_f32(&sim)?.reshape((b, h, 2, i, j))?;
        let attn1 = attn.narrow(2, 0, 1)?.squeeze(2)?; // (b, h, i, j)
        let attn2 = attn.narrow(2, 1, 1)?.squeeze(2)?; // (b, h, i, j)
        let lambda = self.compute_lambda(attn1.dtype())?;
        let diff_attn = (attn1 - attn2.broadcast_mul(&lambda)?)?;
        let mut out = mm(&diff_attn, &v)?; // (b, h, i, 2*d)
        if let Some(mask) = key_mask {
            let any_kept = mask
                .max_keepdim(1)?
                .to_dtype(out.dtype())?
                .reshape((b, 1, 1, 1))?;
            out = out.broadcast_mul(&any_kept)?;
        }
        let out = (self.rms_norm_head(&out)? * (1.0 - self.lambda_init))?;
        self.to_out.forward(&merge_heads(&out)?)
    }
}

impl SelfAttention for DifferentialAttention {
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let mut q = split_heads(&self.to_q.forward(x)?, 2 * self.cfg.heads)?;
        let mut k = split_heads(&self.to_k.forward(x)?, 2 * self.kv_heads)?;
        let v = split_heads(&self.to_v.forward(x)?, self.kv_heads)?;
        if let Some(rot) = &self.rotary {
            q = rot.rotate(&q, 0)?;
            k = rot.rotate(&k, 0)?;
        }
        let out = self.attend_diff(&q, &k, &v, mask)?;
        match mask {
            Some(m) => {
                let (b, n) = m.dims2()?;
                out.broadcast_mul(&m.to_dtype(out.dtype())?.reshape((b, n, 1))?)
            }
            None => Ok(out),
        }
    }
}

impl CachedAttention for DifferentialAttention {
    type Cache = KvCache;

    fn new_cache(&self, max_seq_len: usize) -> Result<Self::Cache> {
        Ok(KvCache::new(max_seq_len))
    }

    fn forward_cached(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        cache: &mut Self::Cache,
    ) -> Result<Tensor> {
        if !self.cfg.causal {
            candle_core::bail!("CachedAttention for DifferentialAttention requires causal = true");
        }
        let (b, n, _) = x.dims3()?;
        let pos = cache.seq_len();
        let mut q = split_heads(&self.to_q.forward(x)?, 2 * self.cfg.heads)?;
        let mut k = split_heads(&self.to_k.forward(x)?, 2 * self.kv_heads)?;
        let v = split_heads(&self.to_v.forward(x)?, self.kv_heads)?;
        if let Some(rot) = &self.rotary {
            q = rot.rotate(&q, pos)?;
            k = rot.rotate(&k, pos)?;
        }
        // Pack k: (b, 2*kvh, n, d) -> (b, kvh, n, 2*d) so k and v share the exact same shape in KvCache!
        let k_packed = k
            .reshape((b, self.kv_heads, 2, n, self.cfg.dim_head))?
            .transpose(2, 3)?
            .contiguous()?
            .reshape((b, self.kv_heads, n, 2 * self.cfg.dim_head))?;
        let key_mask = cache.append_mask_for_step(b, pos, n, mask, x.device())?;
        let (k_all_packed, v_all) = cache.append(&k_packed, &v)?;
        let total = k_all_packed.dim(2)?;
        let k_all = k_all_packed
            .reshape((b, self.kv_heads, total, 2, self.cfg.dim_head))?
            .transpose(2, 3)?
            .contiguous()?
            .reshape((b, 2 * self.kv_heads, total, self.cfg.dim_head))?;
        let out = self.attend_diff(&q, &k_all, &v_all, key_mask.as_ref())?;
        match mask {
            Some(m) => out.broadcast_mul(&m.to_dtype(out.dtype())?.reshape((b, n, 1))?),
            None => Ok(out),
        }
    }
}
