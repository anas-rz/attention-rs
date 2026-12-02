//! Infini-attention (Munkhdalai et al., "Leave No Context Behind"), following lucidrains'
//! `infini-transformer-pytorch` (`CausalAttention`). Each segment does causal softmax attention
//! within itself and also reads a compressive memory of all earlier segments: a linear-attention
//! (`elu + 1`) key/value matrix. A learned per-head sigmoid gate mixes the two. After each segment
//! its keys and values are added to the memory, optionally with the delta rule (only the part the
//! memory cannot already predict is stored) and a learned per-token write strength.
//!
//! As in the PyTorch module: an RMSNorm is applied first, rotary (interleaved, full head dim) is used
//! only for the local softmax attention, and the memory uses the unrotated, unscaled queries and keys.

use candle_core::{D, Result, Tensor};
use candle_nn::{Init, Linear, Module, VarBuilder, linear_no_bias};

use crate::cache::CachedAttention;
use crate::positional::{RotaryEmbedding, RotaryLayout};
use crate::utils::{l2norm_last_dim, merge_heads, mm, scaled_dot_product_attention, split_heads};

/// Compressive memory: `kv` is `(b, h, dim_head, dim_head)`, `norm` is `(b, h, dim_head)`.
#[derive(Debug, Clone)]
pub struct Memories {
    pub kv: Tensor,
    pub norm: Tensor,
}

impl Memories {
    /// Linear-attention read: `σ(t) M / (σ(t) · z)`, `t` already passed through `elu + 1`.
    fn retrieve(&self, t: &Tensor) -> Result<Tensor> {
        let numer = mm(t, &self.kv)?;
        let denom = t
            .broadcast_mul(&self.norm.unsqueeze(2)?)?
            .sum_keepdim(D::Minus1)?
            .maximum(1e-10)?;
        numer.broadcast_div(&denom)
    }
}

fn elu_plus_one(t: &Tensor) -> Result<Tensor> {
    t.elu(1.0)? + 1.0
}

#[derive(Debug, Clone)]
pub struct InfiniAttention {
    heads: usize,
    scale: f64,
    norm_gamma: Tensor,
    norm_scale: f64,
    rotary: RotaryEmbedding,
    to_qkv: Linear,
    to_out: Linear,
    to_delta_weights: Option<Linear>,
    /// `(heads,)` logits; `sigmoid` gives the weight of the local attention.
    head_gates: Tensor,
    use_mem_delta_rule: bool,
}

impl InfiniAttention {
    /// lucidrains defaults: `dim_head = 128`, `heads = 8`, both delta options off. The head gates
    /// start at 10 (so heads initially rely almost only on local attention).
    pub fn new(
        dim: usize,
        heads: usize,
        dim_head: usize,
        use_mem_delta_rule: bool,
        learned_delta_update: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let inner = heads * dim_head;
        Ok(Self {
            heads,
            scale: (dim_head as f64).powf(-0.5),
            norm_gamma: vb
                .pp("norm")
                .get_with_hints(dim, "gamma", Init::Const(1.0))?,
            norm_scale: (dim as f64).sqrt(),
            rotary: RotaryEmbedding::with_layout(
                dim_head,
                10_000.0,
                RotaryLayout::Interleaved,
                vb.device(),
            )?,
            to_qkv: linear_no_bias(dim, inner * 3, vb.pp("to_qkv"))?,
            to_out: linear_no_bias(inner, dim, vb.pp("to_out"))?,
            to_delta_weights: learned_delta_update
                .then(|| linear_no_bias(dim, heads, vb.pp("to_learned_delta_update_weights.0")))
                .transpose()?,
            head_gates: vb.pp("fastweight_mem").get_with_hints(
                heads,
                "head_gates",
                Init::Const(10.0),
            )?,
            use_mem_delta_rule,
        })
    }

    /// One segment: `x` `(b, n, dim)` and the memories of all earlier segments. Returns the output
    /// and the memories including this segment.
    pub fn forward_segment(
        &self,
        x: &Tensor,
        past: Option<&Memories>,
    ) -> Result<(Tensor, Memories)> {
        let x = (l2norm_last_dim(x)?.broadcast_mul(&self.norm_gamma)? * self.norm_scale)?;

        let qkv = self.to_qkv.forward(&x)?.chunk(3, D::Minus1)?;
        let q = split_heads(&qkv[0], self.heads)?;
        let k = split_heads(&qkv[1], self.heads)?;
        let v = split_heads(&qkv[2], self.heads)?;

        let q_rot = self.rotary.rotate(&(&q * self.scale)?, 0)?;
        let k_rot = self.rotary.rotate(&k, 0)?;
        let mut out =
            scaled_dot_product_attention(&q_rot, &k_rot, &v, None, true, None, Some(1.0))?;

        if let Some(mem) = past {
            let mem_out = mem.retrieve(&elu_plus_one(&q)?)?;
            let gates =
                candle_nn::ops::sigmoid(&self.head_gates)?.reshape((1, self.heads, 1, 1))?;
            let one_minus = gates.affine(-1.0, 1.0)?;
            out = (out.broadcast_mul(&gates)? + mem_out.broadcast_mul(&one_minus)?)?;
        }
        let out = self.to_out.forward(&merge_heads(&out)?)?;

        // Write this segment into the memory.
        let weights = self
            .to_delta_weights
            .as_ref()
            .map(|l| -> Result<Tensor> {
                let w = candle_nn::ops::sigmoid(&l.forward(&x)?)?; // (b, n, h)
                w.transpose(1, 2)?.unsqueeze(D::Minus1) // (b, h, n, 1)
            })
            .transpose()?;
        let keys = elu_plus_one(&k)?;
        let diff = match (past, self.use_mem_delta_rule) {
            (Some(mem), true) => {
                let delta_v = mem.retrieve(&keys)?;
                let values = match &weights {
                    // `values.lerp(delta_v, w)`
                    Some(w) => (&v + (&delta_v - &v)?.broadcast_mul(w)?)?,
                    None => v,
                };
                (values - delta_v)?
            }
            _ => match &weights {
                Some(w) => v.broadcast_mul(&w.affine(-1.0, 1.0)?)?,
                None => v,
            },
        };
        let mut kv = mm(&keys.t()?, &diff)?;
        let mut knorm = keys.sum(2)?;
        if let Some(mem) = past {
            kv = (kv + &mem.kv)?;
            knorm = (knorm + &mem.norm)?;
        }
        Ok((out, Memories { kv, norm: knorm }))
    }

    /// Split `x` into consecutive segments of `segment_len` (the last may be shorter), run them in
    /// order while carrying the memory, and return the concatenated outputs and final memories.
    pub fn forward_segments(
        &self,
        x: &Tensor,
        segment_len: usize,
        past: Option<&Memories>,
    ) -> Result<(Tensor, Option<Memories>)> {
        let n = x.dim(1)?;
        let mut mem = past.cloned();
        let mut outs = Vec::new();
        let mut start = 0;
        while start < n {
            let len = segment_len.min(n - start);
            let (out, next) = self.forward_segment(&x.narrow(1, start, len)?, mem.as_ref())?;
            outs.push(out);
            mem = Some(next);
            start += len;
        }
        Ok((Tensor::cat(&outs, 1)?, mem))
    }
}

impl crate::SelfAttention for InfiniAttention {
    /// A single segment with no past memory (plain causal attention). Masks are not supported.
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        if mask.is_some() {
            candle_core::bail!("masking is not supported for Infini-attention");
        }
        Ok(self.forward_segment(x, None)?.0)
    }
}

impl CachedAttention for InfiniAttention {
    type Cache = Option<Memories>;

    fn new_cache(&self, _max_seq_len: usize) -> Result<Self::Cache> {
        Ok(None)
    }

    fn forward_cached(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        cache: &mut Self::Cache,
    ) -> Result<Tensor> {
        if mask.is_some() {
            candle_core::bail!("masking is not supported for Infini-attention");
        }
        let (out, next) = self.forward_segment(x, cache.as_ref())?;
        *cache = Some(next);
        Ok(out)
    }
}
