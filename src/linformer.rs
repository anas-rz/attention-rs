//! Linformer self-attention (Wang et al., "Linformer: Self-Attention with Linear Complexity"),
//! following lucidrains' `linformer`: keys and values are projected along the *sequence* axis
//! from `seq_len` down to `k`, so attention is `(n × k)` instead of `(n × n)`.
//! Non-causal only, and sequences must be at most `seq_len` long.

use candle_core::{Result, Tensor};
use candle_nn::{Init, Linear, Module, VarBuilder, linear, linear_no_bias};

use crate::SelfAttention;
use crate::utils::{merge_heads, mm, scaled_dot_product_attention, split_heads};

#[derive(Debug, Clone)]
pub struct LinformerAttention {
    seq_len: usize,
    heads: usize,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    proj_k: Tensor,
    proj_v: Tensor,
    to_out: Linear,
}

impl LinformerAttention {
    /// `share_kv` reuses the key projection (both the linear map and the sequence projection) for values.
    pub fn new(
        dim: usize,
        seq_len: usize,
        k: usize,
        heads: usize,
        dim_head: usize,
        share_kv: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let inner = heads * dim_head;
        let bound = 1.0 / (k as f64).sqrt();
        let init = Init::Uniform {
            lo: -bound,
            up: bound,
        };
        let proj_k = vb.get_with_hints((seq_len, k), "proj_k", init)?;
        let to_k = linear_no_bias(dim, inner, vb.pp("to_k"))?;
        let (to_v, proj_v) = if share_kv {
            (to_k.clone(), proj_k.clone())
        } else {
            (
                linear_no_bias(dim, inner, vb.pp("to_v"))?,
                vb.get_with_hints((seq_len, k), "proj_v", init)?,
            )
        };
        Ok(Self {
            seq_len,
            heads,
            to_q: linear_no_bias(dim, inner, vb.pp("to_q"))?,
            to_k,
            to_v,
            proj_k,
            proj_v,
            to_out: linear(inner, dim, vb.pp("to_out"))?,
        })
    }

    /// `(b, n, d) x (n, k) -> (b, k, d)` projection along the sequence axis.
    fn project_seq(x: &Tensor, proj: &Tensor) -> Result<Tensor> {
        let (b, n, _) = x.dims3()?;
        let proj = proj.narrow(0, 0, n)?; // (n, k)
        let pt = proj.t()?.unsqueeze(0)?.broadcast_as((b, proj.dim(1)?, n))?;
        mm(&pt, x)
    }
}

impl SelfAttention for LinformerAttention {
    /// Masks are not supported by Linformer (the sequence projection mixes positions); pass `None`.
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let n = x.dim(1)?;
        if n > self.seq_len {
            candle_core::bail!(
                "sequence length {n} exceeds Linformer seq_len {}",
                self.seq_len
            );
        }
        if mask.is_some() {
            candle_core::bail!("LinformerAttention does not support masks");
        }
        let q = split_heads(&self.to_q.forward(x)?, self.heads)?;
        let k = Self::project_seq(&self.to_k.forward(x)?, &self.proj_k)?;
        let v = Self::project_seq(&self.to_v.forward(x)?, &self.proj_v)?;
        let (k, v) = (split_heads(&k, self.heads)?, split_heads(&v, self.heads)?);
        let out = scaled_dot_product_attention(&q, &k, &v, None, false, None, None)?;
        let out = merge_heads(&out)?;
        self.to_out.forward(&out)
    }
}
