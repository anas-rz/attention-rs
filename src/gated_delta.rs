//! Gated DeltaNet & Gated Linear Attention (Yang et al., 2024/2025: "Gated Linear Attention
//! Transformers with Hardware-Efficient Training" and "Gated Delta Networks: Improving Mamba2
//! with Delta Rule").
//!
//! Maintains a fixed-size per-head associative memory state `S ∈ R^{d_k × d_v}` updated at each
//! token `t` with a data-dependent forget gate `α_t ∈ (0, 1)` and delta learning rate
//! `β_t ∈ (0, 1)`:
//!
//! * **Gated DeltaNet (`use_delta_rule = true`)**:
//!   `S_t = α_t · S_{t-1} + β_t · k_t (v_t − α_t · S_{t-1}ᵀ k_t)ᵀ`
//! * **Gated Linear Attention (`use_delta_rule = false`)**:
//!   `S_t = α_t · S_{t-1} + β_t · k_t v_tᵀ`
//! * **Readout**: `o_t = S_tᵀ q_t`, followed by per-head RMSNorm, SiLU output gate, and `to_out`.
//!
//! Runs in `O(n · d²)` time and `O(d²)` memory during both prefill and constant-memory
//! autoregressive decoding via [`CachedAttention`] ([`GatedDeltaCache`]).

use candle_core::{D, DType, Result, Tensor};
use candle_nn::{Init, Linear, Module, VarBuilder, linear, linear_no_bias};

use crate::SelfAttention;
use crate::cache::CachedAttention;
use crate::utils::{l2norm_last_dim, merge_heads, mm, split_heads};

/// Configuration for [`GatedDeltaNet`].
#[derive(Debug, Clone)]
pub struct GatedDeltaConfig {
    pub dim: usize,
    pub heads: usize,
    pub dim_head: usize,
    /// Per-head value dimension (`None` means `dim_head`).
    pub dim_value: Option<usize>,
    /// `true` = Gated DeltaNet (delta-rule error-correcting write); `false` = Gated Linear
    /// Attention (pure data-dependent decay + additive write).
    pub use_delta_rule: bool,
    /// L2-normalise `q` and `k` (essential for DeltaNet eigenvalue stability; `true` by default).
    pub qk_l2norm: bool,
    /// Apply a SiLU-activated output gate `silu(to_g(x))` before `to_out`.
    pub output_gate: bool,
    pub norm_eps: f64,
}

impl GatedDeltaConfig {
    /// Gated DeltaNet defaults (`use_delta_rule = true`, `qk_l2norm = true`, `output_gate = true`).
    pub fn new(dim: usize, heads: usize, dim_head: usize) -> Self {
        Self {
            dim,
            heads,
            dim_head,
            dim_value: None,
            use_delta_rule: true,
            qk_l2norm: true,
            output_gate: true,
            norm_eps: 1e-5,
        }
    }

    /// Preset for Gated Linear Attention (GLA: data-dependent decay without the delta rule).
    pub fn gla(dim: usize, heads: usize, dim_head: usize) -> Self {
        Self {
            use_delta_rule: false,
            ..Self::new(dim, heads, dim_head)
        }
    }

    pub fn dim_value(mut self, dim_value: usize) -> Self {
        self.dim_value = Some(dim_value);
        self
    }

    pub fn use_delta_rule(mut self, on: bool) -> Self {
        self.use_delta_rule = on;
        self
    }

    pub fn qk_l2norm(mut self, on: bool) -> Self {
        self.qk_l2norm = on;
        self
    }

    pub fn output_gate(mut self, on: bool) -> Self {
        self.output_gate = on;
        self
    }
}

/// Constant-memory recurrent state for [`GatedDeltaNet`].
#[derive(Debug, Clone, Default)]
pub struct GatedDeltaCache {
    state: Option<Tensor>, // (b, h, d_k, d_v) in F32 (or input dtype if F32/F64)
    seq_len: usize,
}

impl GatedDeltaCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn state(&self) -> Option<&Tensor> {
        self.state.as_ref()
    }

    pub fn reset(&mut self) {
        self.state = None;
        self.seq_len = 0;
    }
}

/// Gated DeltaNet / Gated Linear Attention layer.
#[derive(Debug, Clone)]
pub struct GatedDeltaNet {
    cfg: GatedDeltaConfig,
    dim_value: usize,
    scale: f64,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_alpha: Linear,
    to_beta: Linear,
    to_g: Option<Linear>,
    o_norm_weight: Tensor,
    to_out: Linear,
}

impl GatedDeltaNet {
    pub fn new(cfg: GatedDeltaConfig, vb: VarBuilder) -> Result<Self> {
        if cfg.heads == 0 || cfg.dim_head == 0 {
            candle_core::bail!("GatedDeltaNet heads and dim_head must be > 0");
        }
        let dim_value = cfg.dim_value.unwrap_or(cfg.dim_head);
        if dim_value == 0 {
            candle_core::bail!("GatedDeltaNet dim_value must be > 0");
        }
        let qk_inner = cfg.heads * cfg.dim_head;
        let v_inner = cfg.heads * dim_value;
        let to_g = cfg
            .output_gate
            .then(|| linear_no_bias(cfg.dim, v_inner, vb.pp("to_g")))
            .transpose()?;
        Ok(Self {
            dim_value,
            scale: if cfg.qk_l2norm {
                1.0
            } else {
                (cfg.dim_head as f64).powf(-0.5)
            },
            to_q: linear_no_bias(cfg.dim, qk_inner, vb.pp("to_q"))?,
            to_k: linear_no_bias(cfg.dim, qk_inner, vb.pp("to_k"))?,
            to_v: linear_no_bias(cfg.dim, v_inner, vb.pp("to_v"))?,
            to_alpha: linear(cfg.dim, cfg.heads, vb.pp("to_alpha"))?,
            to_beta: linear(cfg.dim, cfg.heads, vb.pp("to_beta"))?,
            to_g,
            o_norm_weight: vb
                .pp("o_norm")
                .get_with_hints(dim_value, "weight", Init::Const(1.0))?,
            to_out: linear_no_bias(v_inner, cfg.dim, vb.pp("to_out"))?,
            cfg,
        })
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
        normed.broadcast_mul(&self.o_norm_weight)
    }

    /// Run one chunk `x: (b, n, dim)` starting from optional recurrent `state`, returning
    /// `(output, next_state)`.
    pub fn forward_with_state(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        state: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let (b, n, _) = x.dims3()?;
        let h = self.cfg.heads;
        let dk = self.cfg.dim_head;
        let dv = self.dim_value;
        let orig_dtype = x.dtype();
        let upcast = matches!(orig_dtype, DType::F16 | DType::BF16);

        let mut q = split_heads(&self.to_q.forward(x)?, h)?; // (b, h, n, dk)
        let mut k = split_heads(&self.to_k.forward(x)?, h)?; // (b, h, n, dk)
        let v = split_heads(&self.to_v.forward(x)?, h)?; // (b, h, n, dv)
        if self.cfg.qk_l2norm {
            q = l2norm_last_dim(&q)?;
            k = l2norm_last_dim(&k)?;
        }
        if self.scale != 1.0 {
            q = (q * self.scale)?;
        }

        // Data-dependent forget gate α ∈ (0, 1) and learning rate β ∈ (0, 1): (b, h, n, 1).
        let alpha = candle_nn::ops::sigmoid(&self.to_alpha.forward(x)?)?
            .transpose(1, 2)?
            .unsqueeze(D::Minus1)?;
        let mut beta = candle_nn::ops::sigmoid(&self.to_beta.forward(x)?)?
            .transpose(1, 2)?
            .unsqueeze(D::Minus1)?;
        // Masked positions don't update memory (β = 0, α = 1).
        let alpha = match mask {
            Some(m) => {
                let keep = m.to_dtype(alpha.dtype())?.reshape((b, 1, n, 1))?;
                beta = beta.broadcast_mul(&keep)?;
                // alpha_eff = keep * alpha + (1 - keep) * 1.0
                let one_minus = keep.affine(-1.0, 1.0)?;
                alpha.broadcast_mul(&keep)?.broadcast_add(&one_minus)?
            }
            None => alpha,
        };

        let acc_dtype = if upcast { DType::F32 } else { orig_dtype };
        let (qf, kf, vf, af, bf) = if upcast {
            (
                q.to_dtype(DType::F32)?,
                k.to_dtype(DType::F32)?,
                v.to_dtype(DType::F32)?,
                alpha.to_dtype(DType::F32)?,
                beta.to_dtype(DType::F32)?,
            )
        } else {
            (q, k, v, alpha, beta)
        };

        let mut s = match state {
            Some(prev) => prev.clone(),
            None => Tensor::zeros((b, h, dk, dv), acc_dtype, x.device())?,
        };
        let mut outs = Vec::with_capacity(n);
        for t in 0..n {
            let qt = qf.narrow(2, t, 1)?; // (b, h, 1, dk)
            let kt = kf.narrow(2, t, 1)?; // (b, h, 1, dk)
            let vt = vf.narrow(2, t, 1)?; // (b, h, 1, dv)
            let at = af.narrow(2, t, 1)?.unsqueeze(D::Minus1)?; // (b, h, 1, 1, 1) -> reshape (b, h, 1, 1)
            let at = at.squeeze(D::Minus1)?; // (b, h, 1, 1)
            let bt = bf.narrow(2, t, 1)?; // (b, h, 1, 1)

            // Decay existing memory: S <- α_t * S
            let s_decayed = s.broadcast_mul(&at)?;
            let delta = if self.cfg.use_delta_rule {
                // Prediction error: v_t - (k_t @ S_decayed)
                let pred = mm(&kt, &s_decayed)?; // (b, h, 1, dv)
                (vt - pred)?
            } else {
                vt
            };
            // Write: S <- S_decayed + β_t * k_t^T @ delta
            let update = mm(&kt.t()?, &delta)?.broadcast_mul(&bt)?; // (b, h, dk, dv)
            s = (s_decayed + update)?;

            // Readout: o_t = q_t @ S
            outs.push(mm(&qt, &s)?); // (b, h, 1, dv)
        }

        let mut out = if outs.is_empty() {
            Tensor::zeros((b, h, 0, dv), orig_dtype, x.device())?
        } else {
            let stacked = Tensor::cat(&outs, 2)?;
            if upcast {
                stacked.to_dtype(orig_dtype)?
            } else {
                stacked
            }
        };
        out = self.rms_norm_head(&out)?;
        let mut merged = merge_heads(&out)?;
        if let Some(to_g) = &self.to_g {
            let gate = candle_nn::ops::silu(&to_g.forward(x)?)?;
            merged = (merged * gate)?;
        }
        let y = self.to_out.forward(&merged)?;
        let y = match mask {
            Some(m) => y.broadcast_mul(&m.to_dtype(y.dtype())?.reshape((b, n, 1))?)?,
            None => y,
        };
        Ok((y, s))
    }
}

impl SelfAttention for GatedDeltaNet {
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        Ok(self.forward_with_state(x, mask, None)?.0)
    }
}

impl CachedAttention for GatedDeltaNet {
    type Cache = GatedDeltaCache;

    fn new_cache(&self, _max_seq_len: usize) -> Result<Self::Cache> {
        Ok(GatedDeltaCache::new())
    }

    fn forward_cached(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        cache: &mut Self::Cache,
    ) -> Result<Tensor> {
        let n = x.dim(1)?;
        let (y, next) = self.forward_with_state(x, mask, cache.state.as_ref())?;
        cache.state = Some(next);
        cache.seq_len += n;
        Ok(y)
    }
}
