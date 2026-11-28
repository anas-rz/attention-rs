//! Agent attention (Han et al., "Agent Attention"), following lucidrains' `agent-attention-pytorch`:
//! a small set of learned agent tokens first gathers information from the keys/values, then the
//! queries read from the agents. Cost is O(n · m) for m agents. Optional talking heads on both
//! attention maps and a per-head sigmoid output gate.

use candle_core::{D, Result, Tensor};
use candle_nn::{Init, Linear, Module, VarBuilder, linear, linear_no_bias};

use crate::utils::{MASK_VALUE, masked_fill, merge_heads, mm, split_heads};

#[derive(Debug, Clone)]
pub struct AgentSelfAttention {
    heads: usize,
    scale: f64,
    to_qkv: Linear,
    to_gates: Option<Linear>,
    agent_tokens: Tensor,
    /// `(qa, ak)` talking-heads matrices, each `(heads, heads)`.
    talking_heads: Option<(Tensor, Tensor)>,
    to_out: Linear,
}

impl AgentSelfAttention {
    /// lucidrains defaults: `dim_head = 64`, `heads = 8`, `talking_heads = true`, `gate = true`.
    pub fn new(
        dim: usize,
        num_agent_tokens: usize,
        heads: usize,
        dim_head: usize,
        talking_heads: bool,
        gate: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let inner = heads * dim_head;
        let th = |name: &str| -> Result<Tensor> {
            vb.pp(name)
                .get_with_hints(
                    (heads, heads, 1, 1),
                    "weight",
                    candle_nn::init::DEFAULT_KAIMING_NORMAL,
                )?
                .reshape((heads, heads))
        };
        Ok(Self {
            heads,
            scale: (dim_head as f64).powf(-0.5),
            to_qkv: linear_no_bias(dim, inner * 3, vb.pp("to_qkv").pp("0"))?,
            to_gates: gate
                .then(|| linear(dim, heads, vb.pp("to_gates").pp("0")))
                .transpose()?,
            agent_tokens: vb.get_with_hints(
                (heads, num_agent_tokens, dim_head),
                "agent_tokens",
                Init::Randn {
                    mean: 0.0,
                    stdev: 0.02,
                },
            )?,
            talking_heads: talking_heads
                .then(|| -> Result<_> { Ok((th("qa_talking_heads")?, th("ak_talking_heads")?)) })
                .transpose()?,
            to_out: linear_no_bias(inner, dim, vb.pp("to_out").pp("1"))?,
        })
    }

    fn mix_heads(w: &Tensor, t: &Tensor) -> Result<Tensor> {
        let (b, h, i, j) = t.dims4()?;
        let flat = t.contiguous()?.reshape((b, h, i * j))?;
        w.broadcast_left(b)?
            .contiguous()?
            .matmul(&flat)?
            .reshape((b, h, i, j))
    }

    /// Returns `(out, agent_gathered_tokens)`; `agent_tokens` overrides the learned agents
    /// (`(b, heads, m, dim_head)`). `mask`: optional `(b, n)` keep-mask.
    pub fn forward_with_agents(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        agent_tokens: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let (b, n, _) = x.dims3()?;
        // `'b n (qkv h d) -> qkv b h n d'`: q, k and v are consecutive chunks.
        let qkv = self.to_qkv.forward(x)?.chunk(3, D::Minus1)?;
        let q = split_heads(&qkv[0], self.heads)?;
        let k = split_heads(&qkv[1], self.heads)?;
        let v = split_heads(&qkv[2], self.heads)?;
        let a = match agent_tokens {
            Some(a) => a.clone(),
            None => {
                let (h, m, d) = self.agent_tokens.dims3()?;
                self.agent_tokens
                    .unsqueeze(0)?
                    .broadcast_as((b, h, m, d))?
                    .contiguous()?
            }
        };
        let a = (a * self.scale)?;
        let qa_sim = mm(&q, &a.t()?)?;
        let mut ak_sim = mm(&a, &k.t()?)?;
        if let Some(mask) = mask {
            ak_sim = masked_fill(&ak_sim, &mask.eq(0u8)?.reshape((b, 1, 1, n))?, MASK_VALUE)?;
        }
        let mut qa_attn = candle_nn::ops::softmax_last_dim(&qa_sim.contiguous()?)?;
        let mut ak_attn = candle_nn::ops::softmax_last_dim(&ak_sim.contiguous()?)?;
        if let Some((qa_th, ak_th)) = &self.talking_heads {
            qa_attn = Self::mix_heads(qa_th, &qa_attn)?;
            ak_attn = Self::mix_heads(ak_th, &ak_attn)?;
        }
        let gathered = mm(&ak_attn, &v)?;
        let mut out = mm(&qa_attn, &gathered)?;
        if let Some(mask) = mask {
            out = out.broadcast_mul(&mask.to_dtype(out.dtype())?.reshape((b, 1, n, 1))?)?;
        }
        if let Some(g) = &self.to_gates {
            let gates = candle_nn::ops::sigmoid(&g.forward(x)?)?; // (b, n, h)
            out = out.broadcast_mul(&gates.transpose(1, 2)?.unsqueeze(D::Minus1)?)?;
        }
        Ok((self.to_out.forward(&merge_heads(&out)?)?, gathered))
    }
}

impl crate::SelfAttention for AgentSelfAttention {
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        Ok(self.forward_with_agents(x, mask, None)?.0)
    }
}
