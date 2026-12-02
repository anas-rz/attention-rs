//! Block-Recurrent attention (Hutchins et al., "Block-Recurrent Transformers"), following lucidrains'
//! `block-recurrent-transformer-pytorch` (`AttentionBlock` with its `StateContainer`). The sequence is
//! processed in blocks of `block_width`. Each block does causal attention over itself plus the
//! previous block's keys/values (Transformer-XL memory), with one shared key/value head and xPos
//! rotary. A recurrent layer also keeps `num_state_vectors` state vectors: every block reads them
//! (cross-attention, concatenated to the attention output) and then writes them, combining state
//! self-attention and cross-attention to the block with a learned EMA gate.
//!
//! As in the PyTorch module: bias-free LayerNorms, QK RMSNorm (learned per-dimension scales; the
//! softmax scale stays `dim_head^-0.5`, see [`BlockRecurrentConfig::qk_rmsnorm`]) in recurrent layers, rotary positions counted back from the end of a `2 * block_width`
//! window (keys with memory reach further back), and state attention without rotary or masks.

use candle_core::{D, DType, Result, Tensor};
use candle_nn::{Init, LayerNorm, Linear, Module, VarBuilder, linear, linear_no_bias};

use crate::utils::{
    MASK_VALUE, causal_mask, l2norm_last_dim, masked_fill, merge_heads, mm, softmax_last_dim_f32,
    split_heads,
};

#[derive(Debug, Clone)]
pub struct BlockRecurrentConfig {
    pub dim: usize,
    pub heads: usize,
    pub dim_head: usize,
    pub block_width: usize,
    /// 0 = a plain (XL-memory) attention layer; > 0 = a recurrent layer with that many states.
    pub num_state_vectors: usize,
    /// QK RMSNorm (l2-normalised q/k times learned per-dimension scales);
    /// `BlockRecurrentTransformer` turns it on for recurrent layers. The softmax scale stays
    /// `dim_head^-0.5`: upstream's `qk_rmsnorm_scale` (8) is overridden by `Attend` and never used.
    pub qk_rmsnorm: bool,
    /// xPos scale base (lucidrains default 512).
    pub xpos_scale_base: f64,
}

impl BlockRecurrentConfig {
    pub fn new(
        dim: usize,
        heads: usize,
        dim_head: usize,
        block_width: usize,
        num_state_vectors: usize,
    ) -> Self {
        Self {
            dim,
            heads,
            dim_head,
            block_width,
            num_state_vectors,
            qk_rmsnorm: num_state_vectors > 0,
            xpos_scale_base: 512.0,
        }
    }
}

/// Bias-free LayerNorm (`gamma`, fixed zero `beta`).
fn bias_free_layer_norm(dim: usize, vb: VarBuilder) -> Result<LayerNorm> {
    let gamma = vb.get_with_hints(dim, "gamma", Init::Const(1.0))?;
    let beta = Tensor::zeros(dim, gamma.dtype(), vb.device())?;
    Ok(LayerNorm::new(gamma, beta, 1e-5))
}

fn l2norm(t: &Tensor) -> Result<Tensor> {
    l2norm_last_dim(t)
}

/// lucidrains' `Attention`: optional QK RMSNorm and xPos rotary, then softmax attention. `q`:
/// `(b, h, i, d)`; `k`, `v`: `(b or 1, j, d)` shared by all heads; `mask`: `(i, j)` keep-mask.
#[derive(Debug, Clone)]
struct InnerAttention {
    qk_scales: Option<(Tensor, Tensor)>,
}

/// `(cos, sin, xpos)` each `(width, d)`.
type Rotary = (Tensor, Tensor, Tensor);

impl InnerAttention {
    fn new(cfg: &BlockRecurrentConfig, vb: VarBuilder) -> Result<Self> {
        let qk_scales = cfg
            .qk_rmsnorm
            .then(|| -> Result<_> {
                let one = Init::Const(1.0);
                Ok((
                    vb.get_with_hints(cfg.dim_head, "q_scale", one)?,
                    vb.get_with_hints(cfg.dim_head, "k_scale", one)?,
                ))
            })
            .transpose()?;
        Ok(Self { qk_scales })
    }

    fn forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        rotary: Option<&Rotary>,
    ) -> Result<Tensor> {
        let d = q.dim(D::Minus1)?;
        let (mut q, mut k) = (q.clone(), k.clone());
        if let Some((qs, ks)) = &self.qk_scales {
            q = l2norm(&q)?.broadcast_mul(qs)?;
            k = l2norm(&k)?.broadcast_mul(ks)?;
        }
        let scale = (d as f64).powf(-0.5);
        if let Some((cos, sin, xpos)) = rotary {
            // Positions are the last `len` of the rotary window; keys use the inverse xPos scale.
            let apply = |t: &Tensor, inverse: bool| -> Result<Tensor> {
                let len = t.dim(D::Minus2)?;
                let w = cos.dim(0)?;
                let (c, s, x) = (
                    cos.narrow(0, w - len, len)?,
                    sin.narrow(0, w - len, len)?,
                    xpos.narrow(0, w - len, len)?,
                );
                let x = if inverse { x.recip()? } else { x };
                let half = d / 2;
                let rot = Tensor::cat(
                    &[
                        &t.narrow(D::Minus1, half, half)?.neg()?,
                        &t.narrow(D::Minus1, 0, half)?,
                    ],
                    D::Minus1,
                )?;
                t.broadcast_mul(&c.mul(&x)?)? + rot.broadcast_mul(&s.mul(&x)?)?
            };
            q = apply(&q, false)?;
            k = apply(&k, true)?;
        }
        let (b, h, _, _) = q.dims4()?;
        let expand = |t: &Tensor| -> Result<Tensor> {
            let (_, j, d) = t.dims3()?;
            t.unsqueeze(1)?.broadcast_as((b, h, j, d))?.contiguous()
        };
        let (k, v) = (expand(&k)?, expand(v)?);
        let mut sim = (mm(&q, &k.t()?)? * scale)?;
        if let Some(m) = mask {
            sim = masked_fill(&sim, &m.eq(0u8)?, MASK_VALUE)?;
        }
        let attn = softmax_last_dim_f32(&sim)?;
        mm(&attn, &v)
    }
}

#[derive(Debug, Clone)]
struct StateContainer {
    heads: usize,
    state_norm: LayerNorm,
    q_to_state: Linear,
    q_from_state: Linear,
    state_to_q: Linear,
    state_to_kv: Linear,
    init_state: Tensor,
    state_pos_ids: Tensor,
    to_state_out: Linear,
    to_state_cross_attn: InnerAttention,
    state_self_attn: InnerAttention,
    from_state_cross_attn: InnerAttention,
    state_out_to_gate: Linear,
    learned_ema_beta: Tensor,
}

impl StateContainer {
    fn new(cfg: &BlockRecurrentConfig, vb: VarBuilder) -> Result<Self> {
        let (dim, dh) = (cfg.dim, cfg.dim_head);
        let inner = cfg.heads * dh;
        let normal = |std: f64| Init::Randn {
            mean: 0.0,
            stdev: std,
        };
        Ok(Self {
            heads: cfg.heads,
            state_norm: bias_free_layer_norm(dim, vb.pp("state_norm"))?,
            q_to_state: linear_no_bias(dim, inner, vb.pp("q_to_state"))?,
            q_from_state: linear_no_bias(dim, inner, vb.pp("q_from_state"))?,
            state_to_q: linear_no_bias(dim, inner, vb.pp("state_to_q"))?,
            state_to_kv: linear_no_bias(dim, dh * 2, vb.pp("state_to_kv"))?,
            init_state: vb.get_with_hints(
                (cfg.num_state_vectors, dim),
                "init_state",
                normal(0.1),
            )?,
            state_pos_ids: vb.get_with_hints(
                (cfg.num_state_vectors, dim),
                "state_pos_ids",
                normal(1.0),
            )?,
            to_state_out: linear_no_bias(inner * 2, dim, vb.pp("to_state_out"))?,
            to_state_cross_attn: InnerAttention::new(cfg, vb.pp("to_state_cross_attn"))?,
            state_self_attn: InnerAttention::new(cfg, vb.pp("state_self_attn"))?,
            from_state_cross_attn: InnerAttention::new(cfg, vb.pp("from_state_cross_attn"))?,
            state_out_to_gate: linear(dim, dim, vb.pp("state_out_to_gate"))?,
            learned_ema_beta: vb.get_with_hints(dim, "learned_ema_beta", normal(0.1))?,
        })
    }

    /// Read (cross-attend from the block `x` to the states) and write (new states from state
    /// self-attention and cross-attention to the block's `k`, `v`). `states`: `(b, s, dim)`.
    fn read_write(
        &self,
        x: &Tensor,
        states: &Tensor,
        k: &Tensor,
        v: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let normed = self
            .state_norm
            .forward(states)?
            .broadcast_add(&self.state_pos_ids)?;
        let skv = self.state_to_kv.forward(&normed)?.chunk(2, D::Minus1)?;
        let q_to = split_heads(&self.q_to_state.forward(x)?, self.heads)?;
        let read = merge_heads(
            &self
                .to_state_cross_attn
                .forward(&q_to, &skv[0], &skv[1], None, None)?,
        )?;

        let q_from = split_heads(&self.q_from_state.forward(&normed)?, self.heads)?;
        let state_q = split_heads(&self.state_to_q.forward(&normed)?, self.heads)?;
        let self_out = self
            .state_self_attn
            .forward(&state_q, &skv[0], &skv[1], None, None)?;
        let from_out = self
            .from_state_cross_attn
            .forward(&q_from, k, v, None, None)?;
        let state_out = self.to_state_out.forward(&merge_heads(&Tensor::cat(
            &[&self_out, &from_out],
            D::Minus1,
        )?)?)?;
        let z = self.state_out_to_gate.forward(&state_out)?;
        let decay = candle_nn::ops::sigmoid(&self.learned_ema_beta)?;
        let new_states =
            (z.broadcast_mul(&decay)? + states.broadcast_mul(&decay.affine(-1.0, 1.0)?)?)?;
        Ok((read, new_states))
    }
}

/// One block's results: output, this block's `(2, b, n, dim_head)` key/value memories, new states.
pub type BlockOutput = (Tensor, Tensor, Option<Tensor>);

#[derive(Debug, Clone)]
pub struct BlockRecurrentAttention {
    cfg: BlockRecurrentConfig,
    norm: LayerNorm,
    to_q: Linear,
    to_kv: Linear,
    to_out: Linear,
    attn: InnerAttention,
    state: Option<StateContainer>,
    rotary: Rotary,
}

impl BlockRecurrentAttention {
    pub fn new(cfg: BlockRecurrentConfig, vb: VarBuilder) -> Result<Self> {
        let (dim, dh) = (cfg.dim, cfg.dim_head);
        let inner = cfg.heads * dh;
        let recurrent = cfg.num_state_vectors > 0;
        // xPos rotary over a 2 * block_width window.
        let width = 2 * cfg.block_width;
        let half = dh / 2;
        let inv: Vec<f32> = (0..half)
            .map(|i| (1.0 / 10_000f64.powf((2 * i) as f64 / dh as f64)) as f32)
            .collect();
        let base: Vec<f32> = (0..half)
            .map(|i| ((2 * i) as f64 + 0.4 * dh as f64) as f32 / (1.4 * dh as f64) as f32)
            .collect();
        let (mut freqs, mut scales) = (
            Vec::with_capacity(width * dh),
            Vec::with_capacity(width * dh),
        );
        for t in 0..width {
            let power = (t as f32 - (width / 2) as f32) / cfg.xpos_scale_base as f32;
            for _ in 0..2 {
                freqs.extend(inv.iter().map(|f| t as f32 * f));
                scales.extend(base.iter().map(|s| s.powf(power)));
            }
        }
        let freqs = Tensor::from_vec(freqs, (width, dh), vb.device())?;
        let rotary = (
            freqs.cos()?,
            freqs.sin()?,
            Tensor::from_vec(scales, (width, dh), vb.device())?,
        );
        Ok(Self {
            norm: bias_free_layer_norm(dim, vb.pp("norm"))?,
            to_q: linear_no_bias(dim, inner, vb.pp("to_q"))?,
            to_kv: linear_no_bias(dim, dh * 2, vb.pp("to_kv"))?,
            to_out: linear_no_bias(inner * (1 + usize::from(recurrent)), dim, vb.pp("to_out"))?,
            attn: InnerAttention::new(&cfg, vb.pp("attn"))?,
            state: recurrent
                .then(|| StateContainer::new(&cfg, vb.pp("state_container")))
                .transpose()?,
            rotary,
            cfg,
        })
    }

    /// The learned initial states, broadcast to the batch: `(b, num_state_vectors, dim)`.
    pub fn initial_states(&self, b: usize) -> Result<Option<Tensor>> {
        self.state
            .as_ref()
            .map(|s| {
                let (n, d) = s.init_state.dims2()?;
                s.init_state
                    .unsqueeze(0)?
                    .broadcast_as((b, n, d))?
                    .contiguous()
            })
            .transpose()
    }

    /// One block (`x`: `(b, n, dim)`, `n <= block_width`), with the previous block's memories
    /// (`(2, b, m, dim_head)`) and, for recurrent layers, the states (`None` = initial states).
    pub fn forward_block(
        &self,
        x: &Tensor,
        xl_memories: Option<&Tensor>,
        states: Option<&Tensor>,
    ) -> Result<BlockOutput> {
        let (b, n, _) = x.dims3()?;
        if n > self.cfg.block_width {
            candle_core::bail!(
                "block of length {n} exceeds block_width {}",
                self.cfg.block_width
            );
        }
        let x = self.norm.forward(x)?;
        let q = split_heads(&self.to_q.forward(&x)?, self.cfg.heads)?;
        let kv = self.to_kv.forward(&x)?.chunk(2, D::Minus1)?;
        let (k0, v0) = (kv[0].contiguous()?, kv[1].contiguous()?);
        let memories = Tensor::stack(&[&k0, &v0], 0)?;
        let (k, v, mem_len) = match xl_memories {
            Some(m) => (
                Tensor::cat(&[&m.get(0)?, &k0], 1)?,
                Tensor::cat(&[&m.get(1)?, &v0], 1)?,
                m.dim(2)?,
            ),
            None => (k0.clone(), v0.clone(), 0),
        };
        // Causal within the block; memory always visible.
        let mut mask = causal_mask(n, n, x.device())?.eq(0u8)?;
        if mem_len > 0 {
            let ones = Tensor::ones((n, mem_len), DType::U8, x.device())?;
            mask = Tensor::cat(&[&ones, &mask], 1)?;
        }
        let out = merge_heads(
            &self
                .attn
                .forward(&q, &k, &v, Some(&mask), Some(&self.rotary))?,
        )?;
        match &self.state {
            None => Ok((self.to_out.forward(&out)?, memories, None)),
            Some(sc) => {
                let init;
                let states = match states {
                    Some(s) => s,
                    None => {
                        init = self.initial_states(b)?.ok_or_else(|| {
                            candle_core::Error::msg(
                                "block recurrent state module missing initial_states",
                            )
                        })?;
                        &init
                    }
                };
                let (read, new_states) = sc.read_write(&x, states, &k0, &v0)?;
                let out = Tensor::cat(&[&out, &read], D::Minus1)?;
                Ok((self.to_out.forward(&out)?, memories, Some(new_states)))
            }
        }
    }

    /// Run `x` block by block, carrying the XL memory (the last `block_width` keys/values, updated
    /// after full blocks only) and the states, as `BlockRecurrentTransformer` does for one layer.
    /// Returns the concatenated outputs, the final memories and the final states.
    pub fn forward_blocks(
        &self,
        x: &Tensor,
        xl_memories: Option<&Tensor>,
        states: Option<&Tensor>,
    ) -> Result<(Tensor, Option<Tensor>, Option<Tensor>)> {
        let n = x.dim(1)?;
        let w = self.cfg.block_width;
        let (mut mem, mut states) = (xl_memories.cloned(), states.cloned());
        let mut outs = Vec::new();
        let mut start = 0;
        while start < n {
            let len = w.min(n - start);
            let (out, new_mem, new_states) =
                self.forward_block(&x.narrow(1, start, len)?, mem.as_ref(), states.as_ref())?;
            outs.push(out);
            states = new_states.or(states);
            if len == w {
                let all = match &mem {
                    Some(m) => Tensor::cat(&[m, &new_mem], 2)?,
                    None => new_mem,
                };
                let total = all.dim(2)?;
                mem = Some(all.narrow(2, total - w.min(total), w.min(total))?);
            }
            start += len;
        }
        Ok((Tensor::cat(&outs, 1)?, mem, states))
    }
}

impl crate::SelfAttention for BlockRecurrentAttention {
    /// The whole sequence through [`Self::forward_blocks`] from empty memory and the initial states.
    /// Masks are not supported.
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        if mask.is_some() {
            candle_core::bail!("masking is not supported for block-recurrent attention");
        }
        Ok(self.forward_blocks(x, None, None)?.0)
    }
}
