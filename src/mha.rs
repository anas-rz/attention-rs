//! Standard multi-head attention (Vaswani et al.) with the common lucidrains knobs:
//! multi-query / grouped-query key-values, rotary embeddings, ALiBi, causal masking and cross-attention.
//!
//! * `kv_heads = heads` → vanilla MHA
//! * `kv_heads = 1` → multi-query attention (Shazeer, 2019)
//! * `1 < kv_heads < heads` → grouped-query attention (Ainslie et al., 2023)
//!
//! Matches `x_transformers.Attention`: interleaved partial rotary (default `dim_head / 2` dims),
//! `(r kvh)` kv-head repetition, and ALiBi with right-aligned queries. The core [`attend`] follows
//! the operation order of x-transformers' `Attend`.
//!
//! Optional x-transformers features (all off by default):
//! * QK-norm / cosine-sim attention (`qk_norm`, Henry et al. 2020; Dehghani et al. 2023)
//! * memory key/values (`num_mem_kv`, "All-attention layers", Sukhbaatar et al. 2019)
//! * zero key/value (`add_zero_kv`, PyTorch's `add_zero_attn`)
//! * sparse top-k attention (`sparse_topk`, Zhao et al. 2019, "Explicit Sparse Transformer")
//! * logit soft-clamping (`softclamp_logits`, Gemma 2)
//! * per-head output scale (`head_scale`, NormFormer)
//! * value / output gating (`gate_values`, `output_gate`; per-dimension, full rank)
//! * learned per-head attention sinks (`head_learned_sink`, as in gpt-oss)
//! * T5 relative position bias and dynamic position bias (`rel_pos`, loaded from `rel_pos.*`)
//! * talking-heads attention (`pre_talking_heads`, `post_talking_heads`, Shazeer et al. 2020)
//! * multi-latent attention (`latent_q`, `latent_kv`, `latent_rope_subheads`, DeepSeek-V2): q and
//!   k/v are projected from low-rank latents; with decoupled RoPE, the last key heads come straight
//!   from the input and only those heads (of q and k) are rotated

use candle_core::{D, Result, Tensor};
use candle_nn::{Init, Linear, Module, VarBuilder, linear_no_bias};

use crate::SelfAttention;
use crate::positional::{
    DynamicPositionBias, RelativePositionBias, RotaryEmbedding, RotaryLayout, alibi_bias,
};
use crate::utils::{MASK_VALUE, causal_mask, masked_fill, merge_heads, mm, repeat_kv, split_heads};

/// Learned relative position bias (x-transformers' `rel_pos_bias` / `dynamic_pos_bias`).
#[derive(Debug, Clone, PartialEq)]
pub enum RelPosBias {
    /// T5 bucketed bias, scaled by `dim_head^0.5`. x-transformers defaults: 32 buckets, max distance 128.
    T5 {
        num_buckets: usize,
        max_distance: usize,
    },
    /// MLP over distances. x-transformers uses `dim = model_dim / 4`, `depth = 2`.
    Dynamic {
        dim: usize,
        depth: usize,
        log_distance: bool,
        norm: bool,
    },
}

#[derive(Debug, Clone)]
enum RelPosModule {
    T5(RelativePositionBias),
    Dynamic(DynamicPositionBias),
}

impl RelPosModule {
    fn forward(&self, i: usize, j: usize) -> Result<Tensor> {
        match self {
            Self::T5(m) => m.forward(i, j),
            Self::Dynamic(m) => m.forward(i, j),
        }
    }
}

#[derive(Debug, Clone)]
pub struct AttentionConfig {
    pub dim: usize,
    pub heads: usize,
    pub dim_head: usize,
    /// Number of key/value heads. `None` means `heads`.
    pub kv_heads: Option<usize>,
    pub causal: bool,
    pub rotary: bool,
    /// Rotary features per head. `None` means `dim_head / 2` (x-transformers' default).
    pub rotary_dim: Option<usize>,
    pub alibi: bool,
    /// Learned relative position bias (mutually exclusive with `alibi`).
    pub rel_pos: Option<RelPosBias>,
    /// Feature dim of the cross-attention context. `None` means `dim`.
    pub dim_context: Option<usize>,
    /// L2-normalise q and k (in `qk_norm_groups` groups) and use `qk_norm_scale` as the softmax
    /// temperature. With `qk_norm_dim_scale`, learned per-head q/k scales are used instead and the
    /// temperature is `dim_head^-0.5`.
    pub qk_norm: bool,
    pub qk_norm_groups: usize,
    pub qk_norm_scale: f64,
    pub qk_norm_dim_scale: bool,
    /// Learned key/value slots prepended to every sequence (no rotary, always attendable).
    pub num_mem_kv: usize,
    /// Prepend an all-zero key/value so queries can attend to "nothing".
    pub add_zero_kv: bool,
    /// Mix attention logits across heads before softmax (residual: `sim + W·sim`).
    pub pre_talking_heads: bool,
    /// Mix attention weights across heads after softmax (`W·attn`).
    pub post_talking_heads: bool,
    /// Keep only the `k` largest logits per query before softmax.
    pub sparse_topk: Option<usize>,
    /// Soft-cap logits to `(-v, v)` with `tanh(sim / v) * v` (x-transformers' default `v` is 50).
    pub logit_softclamp: Option<f64>,
    /// Learned per-head scale on the attention output (`head_scale_params`, init 1).
    pub head_scale: bool,
    /// Gate the attention output with `sigmoid(to_v_gate(x))` (x-transformers `gate_values`).
    pub gate_values: bool,
    /// Gate the attention output with `sigmoid(to_output_gate(out))` (x-transformers `output_gate`).
    /// With both gates on, their logits are summed before the sigmoid.
    pub output_gate: bool,
    /// A learned per-head sink logit that absorbs attention mass (it has no value).
    pub head_learned_sink: bool,
    /// Multi-latent attention: queries come from a `dim_latent_q` latent (`to_latent_q`).
    pub dim_latent_q: Option<usize>,
    /// Multi-latent attention: keys and values come from a shared `dim_latent_kv` latent
    /// (`to_latent_kv`).
    pub dim_latent_kv: Option<usize>,
    /// Decoupled RoPE: this many key heads are projected from the input (`to_rotateable_k`) instead
    /// of the latent, and rotary is applied only to the last this-many heads of q and k.
    /// Requires `dim_latent_kv` and `kv_heads == heads`.
    pub latent_rope_subheads: Option<usize>,
}

impl AttentionConfig {
    pub fn new(dim: usize, heads: usize, dim_head: usize) -> Self {
        Self {
            dim,
            heads,
            dim_head,
            kv_heads: None,
            causal: false,
            rotary: false,
            rotary_dim: None,
            alibi: false,
            rel_pos: None,
            dim_context: None,
            qk_norm: false,
            qk_norm_groups: 1,
            qk_norm_scale: 10.0,
            qk_norm_dim_scale: false,
            num_mem_kv: 0,
            add_zero_kv: false,
            pre_talking_heads: false,
            post_talking_heads: false,
            sparse_topk: None,
            logit_softclamp: None,
            head_scale: false,
            gate_values: false,
            output_gate: false,
            head_learned_sink: false,
            dim_latent_q: None,
            dim_latent_kv: None,
            latent_rope_subheads: None,
        }
    }
    pub fn causal(mut self, causal: bool) -> Self {
        self.causal = causal;
        self
    }
    pub fn kv_heads(mut self, kv_heads: usize) -> Self {
        self.kv_heads = Some(kv_heads);
        self
    }
    pub fn rotary(mut self, rotary: bool) -> Self {
        self.rotary = rotary;
        self
    }
    pub fn rotary_dim(mut self, rotary_dim: usize) -> Self {
        self.rotary = true;
        self.rotary_dim = Some(rotary_dim);
        self
    }
    pub fn alibi(mut self, alibi: bool) -> Self {
        self.alibi = alibi;
        self
    }
    pub fn rel_pos(mut self, rel_pos: RelPosBias) -> Self {
        self.rel_pos = Some(rel_pos);
        self
    }
    pub fn dim_context(mut self, dim_context: usize) -> Self {
        self.dim_context = Some(dim_context);
        self
    }
    pub fn qk_norm(mut self, qk_norm: bool) -> Self {
        self.qk_norm = qk_norm;
        self
    }
    pub fn qk_norm_groups(mut self, groups: usize) -> Self {
        self.qk_norm_groups = groups;
        self
    }
    pub fn qk_norm_scale(mut self, scale: f64) -> Self {
        self.qk_norm_scale = scale;
        self
    }
    pub fn qk_norm_dim_scale(mut self, dim_scale: bool) -> Self {
        self.qk_norm_dim_scale = dim_scale;
        self
    }
    pub fn num_mem_kv(mut self, n: usize) -> Self {
        self.num_mem_kv = n;
        self
    }
    pub fn add_zero_kv(mut self, add: bool) -> Self {
        self.add_zero_kv = add;
        self
    }
    pub fn pre_talking_heads(mut self, on: bool) -> Self {
        self.pre_talking_heads = on;
        self
    }
    pub fn post_talking_heads(mut self, on: bool) -> Self {
        self.post_talking_heads = on;
        self
    }
    pub fn sparse_topk(mut self, k: usize) -> Self {
        self.sparse_topk = Some(k);
        self
    }
    pub fn logit_softclamp(mut self, value: f64) -> Self {
        self.logit_softclamp = Some(value);
        self
    }
    pub fn head_scale(mut self, on: bool) -> Self {
        self.head_scale = on;
        self
    }
    pub fn gate_values(mut self, on: bool) -> Self {
        self.gate_values = on;
        self
    }
    pub fn output_gate(mut self, on: bool) -> Self {
        self.output_gate = on;
        self
    }
    pub fn head_learned_sink(mut self, on: bool) -> Self {
        self.head_learned_sink = on;
        self
    }
    pub fn latent_q(mut self, dim_latent: usize) -> Self {
        self.dim_latent_q = Some(dim_latent);
        self
    }
    pub fn latent_kv(mut self, dim_latent: usize) -> Self {
        self.dim_latent_kv = Some(dim_latent);
        self
    }
    pub fn latent_rope_subheads(mut self, n: usize) -> Self {
        self.latent_rope_subheads = Some(n);
        self
    }
}

/// Settings for the core [`attend`] step (x-transformers' `Attend`).
#[derive(Debug, Clone, Default)]
pub struct AttendOptions {
    pub causal: bool,
    /// Softmax temperature; `None` means `dim_head^-0.5`.
    pub scale: Option<f64>,
    pub add_zero_kv: bool,
    /// `(heads, heads)` head-mixing matrices (a 1×1 `Conv2d` over heads in PyTorch).
    pub pre_talking_heads: Option<Tensor>,
    pub post_talking_heads: Option<Tensor>,
    pub sparse_topk: Option<usize>,
    pub logit_softclamp: Option<f64>,
    /// `(heads,)` sink logits, prepended as an extra key column before softmax and then dropped.
    pub sink_logits: Option<Tensor>,
}

/// Core attention in x-transformers' `Attend` order.
///
/// * `q`: `(b, h, i, d)`; `k`, `v`: `(b, kv_h, j, d)` (kv heads are repeated as `(r kvh)`)
/// * `mask`: optional `(b, j)` key keep-mask
/// * `bias`: optional additive bias broadcastable to `(b, h, i, j)`
///
/// Rows whose keys are all masked produce zeros, as in x-transformers.
pub fn attend(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    bias: Option<&Tensor>,
    opts: &AttendOptions,
) -> Result<Tensor> {
    let (b, heads, _, d) = q.dims4()?;
    let n_rep = heads / k.dim(1)?;
    let (mut k, mut v) = (repeat_kv(k, n_rep)?, repeat_kv(v, n_rep)?);
    let mut mask = mask.cloned();
    let mut bias = bias.cloned();
    if opts.add_zero_kv {
        k = k.pad_with_zeros(2, 1, 0)?;
        v = v.pad_with_zeros(2, 1, 0)?;
        mask = mask.map(|m| pad_keep(&m, 1)).transpose()?;
        bias = bias
            .map(|t| t.pad_with_zeros(D::Minus1, 1, 0))
            .transpose()?;
    }
    let (mask, bias) = (mask.as_ref(), bias.as_ref());

    let scale = opts.scale.unwrap_or(1.0 / (d as f64).sqrt());
    let mut sim = (mm(q, &k.t()?)? * scale)?;
    if let Some(w) = &opts.pre_talking_heads {
        sim = (&sim + mix_heads(w, &sim)?)?;
    }
    if let Some(bias) = bias {
        sim = sim.broadcast_add(bias)?;
    }
    if let Some(value) = opts.logit_softclamp {
        sim = ((sim / value)?.tanh()? * value)?;
    }
    if let Some(mask) = mask {
        let j = mask.dim(1)?;
        sim = masked_fill(&sim, &mask.eq(0u8)?.reshape((b, 1, 1, j))?, MASK_VALUE)?;
    }
    if opts.causal {
        let (i, j) = (sim.dim(2)?, sim.dim(3)?);
        sim = masked_fill(&sim, &causal_mask(i, j, q.device())?, MASK_VALUE)?;
    }
    if let Some(sink) = &opts.sink_logits {
        let (_, _, i, _) = sim.dims4()?;
        let col = sink
            .reshape((1, heads, 1, 1))?
            .broadcast_as((b, heads, i, 1))?;
        sim = Tensor::cat(&[&col, &sim], D::Minus1)?;
    }
    if let Some(topk) = opts.sparse_topk {
        sim = sparse_topk_mask(&sim, topk)?;
    }
    let mut attn = candle_nn::ops::softmax_last_dim(&sim.contiguous()?)?;
    if opts.sink_logits.is_some() {
        let j = attn.dim(D::Minus1)?;
        attn = attn.narrow(D::Minus1, 1, j - 1)?;
    }
    if let Some(w) = &opts.post_talking_heads {
        attn = mix_heads(w, &attn)?;
    }
    let out = mm(&attn, &v)?;

    match mask {
        Some(mask) => {
            // Zero rows whose keys are all masked out.
            let any_kept = mask
                .max_keepdim(1)?
                .to_dtype(out.dtype())?
                .reshape((b, 1, 1, 1))?;
            out.broadcast_mul(&any_kept)
        }
        None => Ok(out),
    }
}

/// x-transformers' `sparse_topk_attn` masking: keep logits `>= k-th largest` that are not already masked.
fn sparse_topk_mask(sim: &Tensor, topk: usize) -> Result<Tensor> {
    let j = sim.dim(D::Minus1)?;
    if topk > j {
        candle_core::bail!("sparse_topk ({topk}) exceeds the number of keys ({j})");
    }
    let (sorted, _) = sim.contiguous()?.sort_last_dim(false)?;
    let kth = sorted.narrow(D::Minus1, topk - 1, 1)?;
    let keep = sim.broadcast_ge(&kth)?.mul(&sim.gt(MASK_VALUE as f64)?)?;
    masked_fill(sim, &keep.eq(0u8)?, MASK_VALUE)
}

/// `out[:, o] = Σ_h w[o, h] · t[:, h]` for `t`: `(b, h, i, j)`, i.e. a 1×1 conv over heads.
fn mix_heads(w: &Tensor, t: &Tensor) -> Result<Tensor> {
    let (b, h, i, j) = t.dims4()?;
    let flat = t.contiguous()?.reshape((b, h, i * j))?;
    w.broadcast_left(b)?
        .contiguous()?
        .matmul(&flat)?
        .reshape((b, h, i, j))
}

/// Prepend `n` "keep" (1) entries to a `(b, j)` mask.
fn pad_keep(mask: &Tensor, n: usize) -> Result<Tensor> {
    let ones = Tensor::ones((mask.dim(0)?, n), mask.dtype(), mask.device())?;
    Tensor::cat(&[&ones, mask], 1)
}

/// `F.normalize(t, dim=-1)` applied within `groups` equal chunks of the last dim.
fn l2norm(t: &Tensor, groups: usize) -> Result<Tensor> {
    let dims = t.dims().to_vec();
    let d = *dims.last().unwrap();
    let mut grouped = dims.clone();
    *grouped.last_mut().unwrap() = groups;
    grouped.push(d / groups);
    let g = t.reshape(grouped)?;
    let norm = g.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?.maximum(1e-12)?;
    g.broadcast_div(&norm)?.reshape(dims)
}

#[derive(Debug, Clone)]
pub struct Attention {
    cfg: AttentionConfig,
    kv_heads: usize,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
    to_latent_q: Option<Linear>,
    to_latent_kv: Option<Linear>,
    to_rotateable_k: Option<Linear>,
    rotary: Option<RotaryEmbedding>,
    /// `(qk_norm_q_scale, qk_norm_k_scale)`, each `(heads | kv_heads, 1, dim_head)`.
    qk_norm_scales: Option<(Tensor, Tensor)>,
    /// `(mem_k, mem_v)`, each `(kv_heads, num_mem_kv, dim_head)`.
    mem_kv: Option<(Tensor, Tensor)>,
    pre_talking_heads: Option<Tensor>,
    post_talking_heads: Option<Tensor>,
    head_scale: Option<Tensor>,
    to_v_gate: Option<Linear>,
    to_output_gate: Option<Linear>,
    head_attn_sink: Option<Tensor>,
    rel_pos: Option<RelPosModule>,
}

impl Attention {
    pub fn new(cfg: AttentionConfig, vb: VarBuilder) -> Result<Self> {
        let kv_heads = cfg.kv_heads.unwrap_or(cfg.heads);
        assert!(
            cfg.heads.is_multiple_of(kv_heads),
            "heads ({}) must be divisible by kv_heads ({kv_heads})",
            cfg.heads
        );
        assert!(
            !cfg.qk_norm || cfg.dim_head.is_multiple_of(cfg.qk_norm_groups),
            "dim_head must be divisible by qk_norm_groups"
        );
        let dim_ctx = cfg.dim_context.unwrap_or(cfg.dim);
        let inner = cfg.heads * cfg.dim_head;
        let kv_inner = kv_heads * cfg.dim_head;
        let rope_subheads = cfg.latent_rope_subheads.unwrap_or(0);
        if cfg.latent_rope_subheads.is_some() {
            assert!(
                cfg.dim_latent_kv.is_some(),
                "latent_rope_subheads requires latent_kv"
            );
            assert!(
                0 < rope_subheads && rope_subheads < kv_heads,
                "latent_rope_subheads must be in 1..kv_heads"
            );
            assert!(
                kv_heads == cfg.heads,
                "decoupled RoPE is not supported with grouped-query attention"
            );
        }
        let to_latent_q = cfg
            .dim_latent_q
            .map(|d| linear_no_bias(cfg.dim, d, vb.pp("to_latent_q")))
            .transpose()?;
        let to_latent_kv = cfg
            .dim_latent_kv
            .map(|d| linear_no_bias(dim_ctx, d, vb.pp("to_latent_kv")))
            .transpose()?;
        let to_rotateable_k = cfg
            .latent_rope_subheads
            .map(|s| linear_no_bias(dim_ctx, cfg.dim_head * s, vb.pp("to_rotateable_k")))
            .transpose()?;
        let q_in = cfg.dim_latent_q.unwrap_or(cfg.dim);
        let kv_in = cfg.dim_latent_kv.unwrap_or(dim_ctx);
        let rotary = cfg
            .rotary
            .then(|| {
                RotaryEmbedding::with_layout(
                    cfg.rotary_dim.unwrap_or(cfg.dim_head / 2),
                    10_000.0,
                    RotaryLayout::Interleaved,
                    vb.device(),
                )
            })
            .transpose()?;
        let qk_norm_scales = if cfg.qk_norm && cfg.qk_norm_dim_scale {
            let init = Init::Const((cfg.dim_head as f64).powf(0.25));
            Some((
                vb.get_with_hints((cfg.heads, 1, cfg.dim_head), "qk_norm_q_scale", init)?,
                vb.get_with_hints((kv_heads, 1, cfg.dim_head), "qk_norm_k_scale", init)?,
            ))
        } else {
            None
        };
        let mem_kv = if cfg.num_mem_kv > 0 {
            let shape = (kv_heads, cfg.num_mem_kv, cfg.dim_head);
            let init = Init::Randn {
                mean: 0.0,
                stdev: 1.0,
            };
            Some((
                vb.get_with_hints(shape, "mem_k", init)?,
                vb.get_with_hints(shape, "mem_v", init)?,
            ))
        } else {
            None
        };
        // Stored as `attend.*_softmax_talking_heads.weight` `(h, h, 1, 1)`. x-transformers initialises
        // them to the identity (`nn.init.dirac_`); candle has no such init, so a fresh `VarMap` gets
        // zeros. When training from scratch, set them with
        // `varmap.set_one("attend.post_softmax_talking_heads.weight", Tensor::eye(h, ..)?.reshape((h, h, 1, 1))?)`.
        let talking_heads = |on: bool, name: &str| -> Result<Option<Tensor>> {
            if !on {
                return Ok(None);
            }
            let h = cfg.heads;
            let w = vb
                .pp("attend")
                .get_with_hints((h, h, 1, 1), name, Init::Const(0.0))?;
            Ok(Some(w.reshape((h, h))?))
        };
        let pre_talking_heads =
            talking_heads(cfg.pre_talking_heads, "pre_softmax_talking_heads.weight")?;
        let post_talking_heads =
            talking_heads(cfg.post_talking_heads, "post_softmax_talking_heads.weight")?;
        let head_scale = cfg
            .head_scale
            .then(|| vb.get_with_hints((1, cfg.heads, 1, 1), "head_scale_params", Init::Const(1.0)))
            .transpose()?;
        // Zero-initialised like x-transformers (`init_zero_`), so the gates start at sigmoid(0) = 0.5.
        let zero_linear = |d_in: usize, name: &str| -> Result<Linear> {
            let w = vb
                .pp(name)
                .get_with_hints((inner, d_in), "weight", Init::Const(0.0))?;
            Ok(Linear::new(w, None))
        };
        let to_v_gate = cfg
            .gate_values
            .then(|| zero_linear(cfg.dim, "to_v_gate"))
            .transpose()?;
        let to_output_gate = cfg
            .output_gate
            .then(|| zero_linear(inner, "to_output_gate"))
            .transpose()?;
        assert!(
            !(cfg.alibi && cfg.rel_pos.is_some()),
            "use either alibi or rel_pos, not both"
        );
        let rel_pos = match &cfg.rel_pos {
            None => None,
            Some(RelPosBias::T5 {
                num_buckets,
                max_distance,
            }) => Some(RelPosModule::T5(RelativePositionBias::new(
                cfg.heads,
                *num_buckets,
                *max_distance,
                cfg.causal,
                (cfg.dim_head as f64).sqrt(),
                vb.pp("rel_pos"),
            )?)),
            Some(RelPosBias::Dynamic {
                dim,
                depth,
                log_distance,
                norm,
            }) => Some(RelPosModule::Dynamic(DynamicPositionBias::new(
                *dim,
                cfg.heads,
                *depth,
                *log_distance,
                *norm,
                vb.pp("rel_pos"),
            )?)),
        };
        let head_attn_sink = cfg
            .head_learned_sink
            .then(|| {
                vb.pp("attend")
                    .get_with_hints(cfg.heads, "head_attn_sink", Init::Const(0.0))
            })
            .transpose()?;
        Ok(Self {
            to_q: linear_no_bias(q_in, inner, vb.pp("to_q"))?,
            to_k: linear_no_bias(
                kv_in,
                (kv_heads - rope_subheads) * cfg.dim_head,
                vb.pp("to_k"),
            )?,
            to_v: linear_no_bias(kv_in, kv_inner, vb.pp("to_v"))?,
            to_latent_q,
            to_latent_kv,
            to_rotateable_k,
            to_out: linear_no_bias(inner, cfg.dim, vb.pp("to_out"))?,
            kv_heads,
            rotary,
            qk_norm_scales,
            mem_kv,
            pre_talking_heads,
            post_talking_heads,
            head_scale,
            to_v_gate,
            to_output_gate,
            head_attn_sink,
            rel_pos,
            cfg,
        })
    }

    /// Softmax temperature passed to [`attend`].
    fn scale(&self) -> f64 {
        if self.cfg.qk_norm && !self.cfg.qk_norm_dim_scale {
            self.cfg.qk_norm_scale
        } else {
            (self.cfg.dim_head as f64).powf(-0.5)
        }
    }

    /// `x`: `(b, i, dim)`; `context`: optional `(b, j, dim_context)` for cross-attention;
    /// `mask`: optional `(b, j)` key keep-mask. In self-attention (no `context`) the mask also
    /// zeroes the outputs at masked positions, as x-transformers does.
    pub fn forward_with_context(
        &self,
        x: &Tensor,
        context: Option<&Tensor>,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let kv_input = context.unwrap_or(x);
        let q_input = match &self.to_latent_q {
            Some(l) => l.forward(x)?,
            None => x.clone(),
        };
        let latent_kv = match &self.to_latent_kv {
            Some(l) => l.forward(kv_input)?,
            None => kv_input.clone(),
        };
        let rope_subheads = self.cfg.latent_rope_subheads.unwrap_or(0);
        let mut q = split_heads(&self.to_q.forward(&q_input)?, self.cfg.heads)?;
        let mut k = split_heads(
            &self.to_k.forward(&latent_kv)?,
            self.kv_heads - rope_subheads,
        )?;
        if let Some(rk) = &self.to_rotateable_k {
            // Decoupled RoPE: the last key heads come straight from the input.
            let sub = split_heads(&rk.forward(kv_input)?, rope_subheads)?;
            k = Tensor::cat(&[&k, &sub], 1)?;
        }
        let v = split_heads(&self.to_v.forward(&latent_kv)?, self.kv_heads)?;

        // QK-norm happens before rotary, as in x-transformers.
        if self.cfg.qk_norm {
            q = l2norm(&q, self.cfg.qk_norm_groups)?;
            k = l2norm(&k, self.cfg.qk_norm_groups)?;
            if let Some((qs, ks)) = &self.qk_norm_scales {
                q = q.broadcast_mul(&qs.unsqueeze(0)?)?;
                k = k.broadcast_mul(&ks.unsqueeze(0)?)?;
            }
        }

        let (q, k) = match &self.rotary {
            Some(rot) => {
                let (i, j) = (q.dim(2)?, k.dim(2)?);
                let q_offset = j.saturating_sub(i);
                if rope_subheads > 0 {
                    // Only the last `rope_subheads` heads are rotated.
                    let h = self.cfg.heads;
                    let rest = h - rope_subheads;
                    let part = |t: &Tensor, offset: usize| -> Result<Tensor> {
                        let rotated = rot.rotate(&t.narrow(1, rest, rope_subheads)?, offset)?;
                        Tensor::cat(&[&t.narrow(1, 0, rest)?, &rotated], 1)
                    };
                    (part(&q, q_offset)?, part(&k, 0)?)
                } else {
                    (rot.rotate(&q, q_offset)?, rot.rotate(&k, 0)?)
                }
            }
            None => (q, k),
        };

        // Position biases cover the real keys only; memory slots get a zero bias.
        let (i, j) = (q.dim(2)?, k.dim(2)?);
        let mut bias = if self.cfg.alibi {
            Some(alibi_bias(self.cfg.heads, i, j, x.device())?)
        } else {
            self.rel_pos
                .as_ref()
                .map(|rp| rp.forward(i, j))
                .transpose()?
        };

        let (mut k, mut v) = (k, v);
        let mut key_mask = mask.cloned();
        if let Some((mem_k, mem_v)) = &self.mem_kv {
            let b = x.dim(0)?;
            let mut mem_k = mem_k.clone();
            if self.cfg.qk_norm {
                mem_k = l2norm(&mem_k, self.cfg.qk_norm_groups)?;
                if let Some((_, ks)) = &self.qk_norm_scales {
                    mem_k = mem_k.broadcast_mul(ks)?;
                }
            }
            let expand = |t: &Tensor| {
                t.unsqueeze(0)?
                    .broadcast_as((b, t.dim(0)?, t.dim(1)?, t.dim(2)?))
            };
            k = Tensor::cat(&[&expand(&mem_k)?, &k], 2)?;
            v = Tensor::cat(&[&expand(mem_v)?, &v], 2)?;
            let m = self.cfg.num_mem_kv;
            key_mask = key_mask.map(|km| pad_keep(&km, m)).transpose()?;
            bias = bias
                .map(|t| t.pad_with_zeros(D::Minus1, m, 0))
                .transpose()?;
        }

        let opts = AttendOptions {
            causal: self.cfg.causal,
            scale: Some(self.scale()),
            add_zero_kv: self.cfg.add_zero_kv,
            pre_talking_heads: self.pre_talking_heads.clone(),
            post_talking_heads: self.post_talking_heads.clone(),
            sparse_topk: self.cfg.sparse_topk,
            logit_softclamp: self.cfg.logit_softclamp,
            sink_logits: self.head_attn_sink.clone(),
        };
        let mut out = attend(&q, &k, &v, key_mask.as_ref(), bias.as_ref(), &opts)?;
        if let Some(hs) = &self.head_scale {
            out = out.broadcast_mul(hs)?;
        }
        let mut out = merge_heads(&out)?;
        let gate_logits = match (&self.to_v_gate, &self.to_output_gate) {
            (Some(vg), Some(og)) => Some((vg.forward(x)? + og.forward(&out)?)?),
            (Some(vg), None) => Some(vg.forward(x)?),
            (None, Some(og)) => Some(og.forward(&out)?),
            (None, None) => None,
        };
        if let Some(logits) = gate_logits {
            out = out.mul(&candle_nn::ops::sigmoid(&logits)?)?;
        }
        let out = self.to_out.forward(&out)?;
        match (mask, context) {
            // Like x-transformers, a self-attention mask also zeroes the outputs of masked queries.
            (Some(mask), None) => {
                let (b, n) = mask.dims2()?;
                out.broadcast_mul(&mask.to_dtype(out.dtype())?.reshape((b, n, 1))?)
            }
            _ => Ok(out),
        }
    }
}

impl SelfAttention for Attention {
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        self.forward_with_context(x, None, mask)
    }
}
