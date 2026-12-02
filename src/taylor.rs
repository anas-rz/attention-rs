//! Taylor-series linear attention, following lucidrains' `taylor-series-linear-attention` (the
//! "Based" feature map, Arora et al.): `exp(q·k)` is replaced by its 2nd-order Taylor expansion
//! `1 + q·k + (q·k)²/2`, written as a dot product of feature maps `[1, x, vec(x xᵀ)/√2]`, which makes
//! attention linear in sequence length.
//!
//! The PyTorch causal path needs the CUDA `fast-transformers` kernel; here causal attention uses
//! prefix sums (same math, tested against the quadratic form instead of PyTorch).

use candle_core::{D, Result, Tensor};
use candle_nn::{Init, Linear, Module, VarBuilder, linear_no_bias};

use crate::cache::{CachedAttention, RecurrentCache};
use crate::linear::{DEFAULT_LINEAR_CHUNK_SIZE, chunkwise_causal_linear_attention};
use crate::positional::{RotaryEmbedding, RotaryLayout};
use crate::utils::{l2norm_last_dim, merge_heads, mm, split_heads};

/// `[1, x, vec(x xᵀ) · 2^-0.5]` along the last dim. With `remove_even_power_dups`, the second-order
/// part keeps only the diagonal (`x_i² / √2`) and the upper triangle (`x_i x_j`, row-major).
pub fn second_taylor_expansion(x: &Tensor, remove_even_power_dups: bool) -> Result<Tensor> {
    let dims = x.dims().to_vec();
    let Some(&d) = dims.last() else {
        candle_core::bail!("second_taylor_expansion requires a non-scalar tensor");
    };
    let ones =
        Tensor::ones(&dims[..dims.len() - 1], x.dtype(), x.device())?.unsqueeze(D::Minus1)?;
    let outer = (x
        .unsqueeze(D::Minus1)?
        .broadcast_mul(&x.unsqueeze(D::Minus2)?)?
        * 0.5f64.sqrt())?;
    let mut flat_dims = dims.clone();
    if let Some(last) = flat_dims.last_mut() {
        *last = d * d;
    }
    let second = if remove_even_power_dups {
        let mut idx = Vec::new();
        for i in 0..d {
            idx.push((i * d + i) as u32);
        }
        for i in 0..d {
            for j in i + 1..d {
                idx.push((i * d + j) as u32);
            }
        }
        let flat = outer.reshape(flat_dims)?;
        let idx = Tensor::from_vec(idx, d * (d + 1) / 2, x.device())?;
        let picked = flat.index_select(&idx, flat.rank() - 1)?;
        // Upper-triangle entries are scaled back up by √2 (so they equal x_i x_j).
        let scale: Vec<f32> = (0..d * (d + 1) / 2)
            .map(|p| if p < d { 1.0 } else { 2f32.sqrt() })
            .collect();
        let scale = Tensor::from_vec(scale, d * (d + 1) / 2, x.device())?.to_dtype(x.dtype())?;
        picked.broadcast_mul(&scale)?
    } else {
        outer.reshape(flat_dims)?
    };
    Tensor::cat(&[&ones, x, &second], D::Minus1)
}

#[derive(Debug, Clone)]
pub struct TaylorSeriesLinearAttn {
    heads: usize,
    scale: f64,
    causal: bool,
    one_headed_kv: bool,
    remove_even_power_dups: bool,
    shift_tokens: bool,
    norm: Option<(Tensor, f64)>,
    rotary: Option<RotaryEmbedding>,
    to_q: Linear,
    to_kv: Linear,
    to_v_gates: Option<Linear>,
    to_out: Linear,
}

#[derive(Debug, Clone)]
pub struct TaylorConfig {
    pub dim: usize,
    /// lucidrains defaults: 8 heads × 16.
    pub heads: usize,
    pub dim_head: usize,
    pub causal: bool,
    pub one_headed_kv: bool,
    /// Interleaved rotary over the full head dim (rotary-embedding-torch).
    pub rotary_emb: bool,
    pub gate_value_heads: bool,
    /// RMSNorm (`gamma · normalize(x) · √dim`) before the projections.
    pub prenorm: bool,
    /// Shift the second half of the features one position to the right.
    pub shift_tokens: bool,
    pub remove_even_power_dups: bool,
}

impl TaylorConfig {
    pub fn new(dim: usize, heads: usize, dim_head: usize) -> Self {
        Self {
            dim,
            heads,
            dim_head,
            causal: false,
            one_headed_kv: false,
            rotary_emb: false,
            gate_value_heads: false,
            prenorm: false,
            shift_tokens: false,
            remove_even_power_dups: false,
        }
    }
}

impl TaylorSeriesLinearAttn {
    pub fn new(cfg: TaylorConfig, vb: VarBuilder) -> Result<Self> {
        let inner = cfg.heads * cfg.dim_head;
        let kv_inner = cfg.dim_head * if cfg.one_headed_kv { 1 } else { cfg.heads };
        let norm = cfg
            .prenorm
            .then(|| -> Result<_> {
                Ok((
                    vb.pp("norm")
                        .get_with_hints(cfg.dim, "gamma", Init::Const(1.0))?,
                    (cfg.dim as f64).sqrt(),
                ))
            })
            .transpose()?;
        Ok(Self {
            heads: cfg.heads,
            scale: (cfg.dim_head as f64).powf(-0.5),
            causal: cfg.causal,
            one_headed_kv: cfg.one_headed_kv,
            remove_even_power_dups: cfg.remove_even_power_dups,
            shift_tokens: cfg.shift_tokens,
            norm,
            rotary: cfg
                .rotary_emb
                .then(|| {
                    RotaryEmbedding::with_layout(
                        cfg.dim_head,
                        10_000.0,
                        RotaryLayout::Interleaved,
                        vb.device(),
                    )
                })
                .transpose()?,
            to_q: linear_no_bias(cfg.dim, inner, vb.pp("to_q").pp("0"))?,
            to_kv: linear_no_bias(cfg.dim, kv_inner * 2, vb.pp("to_kv").pp("0"))?,
            to_v_gates: cfg
                .gate_value_heads
                .then(|| linear_no_bias(cfg.dim, cfg.heads, vb.pp("to_v_gates").pp("0")))
                .transpose()?,
            to_out: linear_no_bias(inner, cfg.dim, vb.pp("to_out").pp("0"))?,
        })
    }

    fn shift_second_half(x: &Tensor) -> Result<Tensor> {
        let (b, n, d) = x.dims3()?;
        let half = d.div_ceil(2);
        let (keep, shift) = (x.narrow(2, 0, half)?, x.narrow(2, half, d - half)?);
        let zeros = Tensor::zeros((b, 1, d - half), x.dtype(), x.device())?;
        let shifted = Tensor::cat(&[&zeros, &shift.narrow(1, 0, n - 1)?], 1)?;
        Tensor::cat(&[&keep, &shifted], 2)
    }
}

impl crate::SelfAttention for TaylorSeriesLinearAttn {
    /// `mask`: optional `(b, n)` keep-mask (non-causal only, as in PyTorch).
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        if self.causal && mask.is_some() {
            candle_core::bail!("masking is not supported for causal Taylor linear attention");
        }
        let eps = 1e-5;
        let x = if self.shift_tokens {
            Self::shift_second_half(x)?
        } else {
            x.clone()
        };
        let normed = match &self.norm {
            Some((gamma, scale)) => (l2norm_last_dim(&x)?.broadcast_mul(gamma)? * *scale)?,
            None => x.clone(),
        };
        let kv_heads = if self.one_headed_kv { 1 } else { self.heads };
        let mut q = split_heads(&self.to_q.forward(&normed)?, self.heads)?;
        let kv = self.to_kv.forward(&normed)?.chunk(2, D::Minus1)?;
        let mut k = split_heads(&kv[0], kv_heads)?;
        let v = split_heads(&kv[1], kv_heads)?;
        if let Some(rot) = &self.rotary {
            q = rot.rotate(&q, 0)?;
            k = rot.rotate(&k, 0)?;
        }
        let q = second_taylor_expansion(&(q * self.scale)?, self.remove_even_power_dups)?;
        let mut k = second_taylor_expansion(&k, self.remove_even_power_dups)?;
        let mut v = v;
        let h = self.heads;
        let (b, _, n, _) = q.dims4()?;

        let out = if self.causal {
            let expand = |t: &Tensor| -> Result<Tensor> {
                let (b, _, n, d) = t.dims4()?;
                t.broadcast_as((b, h, n, d))?.contiguous()
            };
            let (k, v) = if self.one_headed_kv {
                (expand(&k)?, expand(&v)?)
            } else {
                (k, v)
            };
            chunkwise_causal_linear_attention(&q, &k, &v, DEFAULT_LINEAR_CHUNK_SIZE, eps)?
        } else {
            if let Some(mask) = mask {
                let keep = mask.to_dtype(k.dtype())?.reshape((b, 1, n, 1))?;
                k = k.broadcast_mul(&keep)?;
                v = v.broadcast_mul(&keep)?;
            }
            // One-headed kv broadcasts over the query heads.
            let kv = mm(&k.t()?, &v)?; // (b, kv_h, fd, e)
            let k_sum = k.sum_keepdim(2)?; // (b, kv_h, 1, fd)
            let den = q
                .broadcast_mul(&k_sum)?
                .sum_keepdim(D::Minus1)?
                .maximum(eps)?;
            q.broadcast_matmul(&kv)?.broadcast_div(&den)?
        };

        let out = match &self.to_v_gates {
            Some(g) => {
                let gates = candle_nn::ops::sigmoid(&g.forward(&x)?)?; // (b, n, h)
                out.broadcast_mul(&gates.transpose(1, 2)?.unsqueeze(D::Minus1)?)?
            }
            None => out,
        };
        self.to_out.forward(&merge_heads(&out)?)
    }
}

impl CachedAttention for TaylorSeriesLinearAttn {
    type Cache = RecurrentCache;

    fn new_cache(&self, _max_seq_len: usize) -> Result<Self::Cache> {
        Ok(RecurrentCache::new())
    }

    fn forward_cached(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        cache: &mut Self::Cache,
    ) -> Result<Tensor> {
        if !self.causal {
            candle_core::bail!("CachedAttention for TaylorSeriesLinearAttn requires causal = true");
        }
        if mask.is_some() {
            candle_core::bail!("masking is not supported for causal Taylor linear attention");
        }
        if self.shift_tokens {
            candle_core::bail!("CachedAttention is not supported with shift_tokens = true");
        }
        let pos = cache.seq_len();
        let normed = match &self.norm {
            Some((gamma, scale)) => (l2norm_last_dim(x)?.broadcast_mul(gamma)? * *scale)?,
            None => x.clone(),
        };
        let kv_heads = if self.one_headed_kv { 1 } else { self.heads };
        let mut q = split_heads(&self.to_q.forward(&normed)?, self.heads)?;
        let kv = self.to_kv.forward(&normed)?.chunk(2, D::Minus1)?;
        let mut k = split_heads(&kv[0], kv_heads)?;
        let v = split_heads(&kv[1], kv_heads)?;
        if let Some(rot) = &self.rotary {
            q = rot.rotate(&q, pos)?;
            k = rot.rotate(&k, pos)?;
        }
        let q = second_taylor_expansion(&(q * self.scale)?, self.remove_even_power_dups)?;
        let k = second_taylor_expansion(&k, self.remove_even_power_dups)?;
        let h = self.heads;
        let expand = |t: &Tensor| -> Result<Tensor> {
            let (b, _, n, d) = t.dims4()?;
            t.broadcast_as((b, h, n, d))?.contiguous()
        };
        let (k, v) = if self.one_headed_kv {
            (expand(&k)?, expand(&v)?)
        } else {
            (k, v)
        };
        let out = cache.step(&q, &k, &v, 1e-5, false)?;
        let out = match &self.to_v_gates {
            Some(g) => {
                let gates = candle_nn::ops::sigmoid(&g.forward(x)?)?;
                out.broadcast_mul(&gates.transpose(1, 2)?.unsqueeze(D::Minus1)?)?
            }
            None => out,
        };
        self.to_out.forward(&merge_heads(&out)?)
    }
}
