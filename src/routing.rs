//! Routing attention (Roy et al., "Efficient Content-Based Sparse Attention with Routing
//! Transformers"), following lucidrains' `routing-transformer` (`SelfAttention`). Queries and keys are
//! assigned to learned k-means centroids; each centroid takes its `window_size` closest queries and
//! closest keys, and attention runs inside each cluster. Outputs are scattered back and averaged over
//! the clusters that picked each query (queries picked by none output zero). Some heads can instead
//! use local windowed attention.
//!
//! The centroids are a buffer (`global_attn.kmeans.means`) that lucidrains updates by an EMA during
//! training; here they are fixed parameters, as at inference. The commitment loss is not computed.
//! Shared-QK routing and causal mode (with learned memory key/values per cluster) are supported;
//! cross-attention (`receives_context`) is not.

use candle_core::{D, DType, Result, Tensor};
use candle_nn::{Init, Linear, Module, VarBuilder, linear, linear_no_bias};

use crate::local::{LocalAttentionConfig, local_attention};
use crate::positional::{RotaryEmbedding, RotaryLayout};
use crate::utils::{
    MASK_VALUE, l2norm_last_dim, masked_fill, merge_heads, mm, softmax_last_dim_f32, split_heads,
};

/// Logit for a token attending to itself with shared QK (lucidrains' `TOKEN_SELF_ATTN_VALUE`).
const TOKEN_SELF_ATTN_VALUE: f32 = -5e4;

#[derive(Debug, Clone)]
pub struct RoutingConfig {
    pub dim: usize,
    pub heads: usize,
    pub dim_head: usize,
    /// Sets the number of clusters: `max_seq_len / window_size`.
    pub max_seq_len: usize,
    /// Queries (and keys) per cluster.
    pub window_size: usize,
    pub causal: bool,
    /// The first `local_attn_heads` heads use local windowed attention.
    pub local_attn_heads: usize,
    /// Defaults to `window_size`.
    pub local_attn_window_size: Option<usize>,
    pub local_attn_radius_blocks: usize,
    /// Half-split rotary in the local heads (lucidrains `rel_pos_emb`, default on).
    pub local_rel_pos_emb: bool,
    /// Learned memory key/values per cluster (causal mode always has at least one, unless shared QK).
    pub num_mem_kv: usize,
    /// Keys are the (normalised) queries; a token may attend to itself only as a last resort.
    pub shared_qk: bool,
    /// Interleaved rotary on the routed heads' q, k and v, as `RoutingTransformer` applies its fixed
    /// positional embedding (`rel_pos_emb = False` there).
    pub rotary: bool,
}

impl RoutingConfig {
    pub fn new(
        dim: usize,
        heads: usize,
        dim_head: usize,
        max_seq_len: usize,
        window_size: usize,
    ) -> Self {
        Self {
            dim,
            heads,
            dim_head,
            max_seq_len,
            window_size,
            causal: false,
            local_attn_heads: 0,
            local_attn_window_size: None,
            local_attn_radius_blocks: 1,
            local_rel_pos_emb: true,
            num_mem_kv: 0,
            shared_qk: false,
            rotary: false,
        }
    }
}

fn l2norm(t: &Tensor) -> Result<Tensor> {
    l2norm_last_dim(t)
}

/// For every cluster, the indices of the `k` highest-scoring tokens: `dists` `(b, h, l, c)` →
/// `(b, h, c * k)`.
fn distribution(dists: &Tensor, k: usize) -> Result<Tensor> {
    let (b, h, _, c) = dists.dims4()?;
    let sorted = dists
        .transpose(2, 3)?
        .contiguous()?
        .arg_sort_last_dim(false)?;
    sorted
        .narrow(D::Minus1, 0, k)?
        .contiguous()?
        .reshape((b, h, c * k))
}

/// `values` `(b, h, n, d)` gathered at `indices` `(b, h, m)` along dim 2.
fn gather_tokens(values: &Tensor, indices: &Tensor) -> Result<Tensor> {
    let (b, h, m) = indices.dims3()?;
    let d = values.dim(3)?;
    let idx = indices
        .unsqueeze(3)?
        .broadcast_as((b, h, m, d))?
        .contiguous()?;
    values.gather(&idx, 2)
}

#[derive(Debug, Clone)]
pub struct RoutingAttention {
    cfg: RoutingConfig,
    num_clusters: usize,
    num_mem_kv: usize,
    to_q: Linear,
    to_k: Option<Linear>,
    to_v: Linear,
    to_out: Linear,
    local_to_qkv: Option<Linear>,
    local_rotary: Option<RotaryEmbedding>,
    rotary: Option<RotaryEmbedding>,
    /// `(global_heads, clusters, dim_head)`.
    means: Tensor,
    /// `(mem_key, mem_value)`, each `(global_heads, clusters, num_mem_kv, dim_head)`.
    mem_kv: (Tensor, Tensor),
}

impl RoutingAttention {
    pub fn new(cfg: RoutingConfig, vb: VarBuilder) -> Result<Self> {
        if cfg.window_size == 0 || !cfg.max_seq_len.is_multiple_of(cfg.window_size) {
            candle_core::bail!(
                "max_seq_len ({}) must be divisible by window_size ({}) > 0",
                cfg.max_seq_len,
                cfg.window_size
            );
        }
        if cfg.local_attn_heads > cfg.heads {
            candle_core::bail!(
                "local_attn_heads ({}) must be <= heads ({})",
                cfg.local_attn_heads,
                cfg.heads
            );
        }
        let num_clusters = cfg.max_seq_len / cfg.window_size;
        let global_heads = cfg.heads - cfg.local_attn_heads;
        let global_inner = global_heads * cfg.dim_head;
        let num_mem_kv = cfg
            .num_mem_kv
            .max(usize::from(cfg.causal && !cfg.shared_qk));
        let gvb = vb.pp("global_attn");
        let randn = Init::Randn {
            mean: 0.0,
            stdev: 1.0,
        };
        let mem_shape = (global_heads, num_clusters, num_mem_kv, cfg.dim_head);
        let mem_kv = (
            gvb.get_with_hints(mem_shape, "mem_key", randn)?,
            gvb.get_with_hints(mem_shape, "mem_value", randn)?,
        );
        let local = cfg.local_attn_heads > 0;
        Ok(Self {
            num_clusters,
            num_mem_kv,
            to_q: linear_no_bias(cfg.dim, global_inner, vb.pp("to_q"))?,
            to_k: (!cfg.shared_qk)
                .then(|| linear_no_bias(cfg.dim, global_inner, vb.pp("to_k")))
                .transpose()?,
            to_v: linear_no_bias(cfg.dim, global_inner, vb.pp("to_v"))?,
            to_out: linear_no_bias(cfg.heads * cfg.dim_head, cfg.dim, vb.pp("to_out"))?,
            local_to_qkv: local
                .then(|| {
                    linear(
                        cfg.dim,
                        3 * cfg.local_attn_heads * cfg.dim_head,
                        vb.pp("local_to_qkv"),
                    )
                })
                .transpose()?,
            local_rotary: (local && cfg.local_rel_pos_emb)
                .then(|| RotaryEmbedding::new(cfg.dim_head, 10_000.0, vb.device()))
                .transpose()?,
            rotary: cfg
                .rotary
                .then(|| {
                    RotaryEmbedding::with_layout(
                        cfg.dim_head,
                        10_000.0,
                        RotaryLayout::Interleaved,
                        vb.device(),
                    )
                })
                .transpose()?,
            means: gvb.pp("kmeans").get_with_hints(
                (global_heads, num_clusters, cfg.dim_head),
                "means",
                randn,
            )?,
            mem_kv,
            cfg,
        })
    }

    /// k-means routed attention. `q`, `k`, `v`: `(b, h, t, d)`; `mask`: `(b, t)` as f32 keep.
    fn routed(&self, q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (b, h, t, d) = q.dims4()?;
        let nc = self.num_clusters;
        let wsz = self.cfg.window_size.min(t);
        let means = self.means.unsqueeze(0)?.broadcast_as((b, h, nc, d))?;
        let similarity = |x: &Tensor| mm(&l2norm(x)?, &means.t()?);

        let (indices, kv_indices, k) = if self.cfg.shared_qk {
            let idx = distribution(&similarity(q)?, wsz)?;
            (idx.clone(), idx, l2norm(k)?)
        } else {
            let dists = similarity(&Tensor::cat(&[q, k], 2)?)?;
            (
                distribution(&dists.narrow(2, 0, t)?, wsz)?,
                distribution(&dists.narrow(2, t, t)?, wsz)?,
                k.clone(),
            )
        };

        // Clusters are flattened into the batch: (b * h * nc, wsz, d).
        let bhn = b * h * nc;
        let window = |x: &Tensor| -> Result<Tensor> { x.reshape((bhn, wsz, d)) };
        let bq = window(&gather_tokens(q, &indices)?)?;
        let bk = window(&gather_tokens(&k, &kv_indices)?)?;
        let bv = window(&gather_tokens(v, &kv_indices)?)?;
        let m = self.num_mem_kv;
        let (bk, bv) = if m > 0 {
            let expand = |t: &Tensor| {
                t.unsqueeze(0)?
                    .broadcast_as((b, h, nc, m, d))?
                    .reshape((bhn, m, d))
            };
            (
                Tensor::cat(&[&expand(&self.mem_kv.0)?, &bk], 1)?,
                Tensor::cat(&[&expand(&self.mem_kv.1)?, &bv], 1)?,
            )
        } else {
            (bk, bv)
        };
        let mut dots = (mm(&bq, &bk.t()?)? * (d as f64).powf(-0.5))?; // (bhn, wsz, m + wsz)

        // Conditions over the routed (non-memory) keys, padded with "allowed" for memory slots.
        let pad_mem = |c: Tensor| -> Result<Tensor> {
            if m > 0 {
                c.pad_with_zeros(D::Minus1, m, 0)
            } else {
                Ok(c)
            }
        };
        let qi = indices.reshape((bhn, wsz, 1))?.to_dtype(DType::F32)?;
        let ki = kv_indices.reshape((bhn, 1, wsz))?.to_dtype(DType::F32)?;
        if let Some(mask) = mask {
            let mh = mask.unsqueeze(1)?.broadcast_as((b, h, t))?.contiguous()?;
            let gather_mask = |idx: &Tensor| -> Result<Tensor> {
                mh.gather(&idx.contiguous()?, 2)?.reshape((bhn, wsz))
            };
            let qm = gather_mask(&indices)?.unsqueeze(2)?;
            let km = gather_mask(&kv_indices)?.unsqueeze(1)?;
            let masked = qm.broadcast_mul(&km)?.eq(0f64)?;
            dots = masked_fill(&dots, &pad_mem(masked)?, MASK_VALUE)?;
        }
        if self.cfg.causal {
            let future = qi.broadcast_lt(&ki)?;
            dots = masked_fill(&dots, &pad_mem(future)?, MASK_VALUE)?;
        }
        if self.cfg.shared_qk {
            let same = qi.broadcast_eq(&ki)?;
            dots = masked_fill(&dots, &pad_mem(same)?, TOKEN_SELF_ATTN_VALUE)?;
        }
        let attn = softmax_last_dim_f32(&dots)?;
        let so = mm(&attn, &bv)?.reshape((b, h, nc * wsz, d))?;

        // scatter_mean back onto the tokens (eps 1e-5, as in PyTorch).
        let idx = indices
            .unsqueeze(3)?
            .broadcast_as((b, h, nc * wsz, d))?
            .contiguous()?;
        let zeros = Tensor::zeros((b, h, t, d), so.dtype(), so.device())?;
        let numer = zeros.scatter_add(&idx, &so, 2)?;
        let denom = zeros.scatter_add(&idx, &so.ones_like()?, 2)?;
        numer.broadcast_div(&(denom + 1e-5)?)
    }
}

impl crate::SelfAttention for RoutingAttention {
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let mut outs = Vec::new();
        if let Some(lqkv) = &self.local_to_qkv {
            let l = self.cfg.local_attn_heads;
            let qkv = lqkv.forward(x)?.chunk(3, D::Minus1)?;
            let mut lcfg = LocalAttentionConfig::new(
                self.cfg
                    .local_attn_window_size
                    .unwrap_or(self.cfg.window_size),
                self.cfg.causal,
            );
            lcfg.look_backward = self.cfg.local_attn_radius_blocks;
            lcfg.look_forward = if self.cfg.causal {
                0
            } else {
                self.cfg.local_attn_radius_blocks
            };
            outs.push(local_attention(
                &split_heads(&qkv[0], l)?,
                &split_heads(&qkv[1], l)?,
                &split_heads(&qkv[2], l)?,
                mask,
                &lcfg,
                self.local_rotary.as_ref(),
            )?);
        }
        let gh = self.cfg.heads - self.cfg.local_attn_heads;
        if gh > 0 {
            let q_proj = self.to_q.forward(x)?;
            let k_proj = match &self.to_k {
                Some(to_k) => to_k.forward(x)?,
                None => q_proj.clone(),
            };
            let mut q = split_heads(&q_proj, gh)?;
            let mut k = split_heads(&k_proj, gh)?;
            let mut v = split_heads(&self.to_v.forward(x)?, gh)?;
            if let Some(rot) = &self.rotary {
                (q, k, v) = (rot.rotate(&q, 0)?, rot.rotate(&k, 0)?, rot.rotate(&v, 0)?);
            }
            let maskf = mask.map(|m| m.to_dtype(DType::F32)).transpose()?;
            outs.push(self.routed(&q, &k, &v, maskf.as_ref())?);
        }
        self.to_out.forward(&merge_heads(&Tensor::cat(&outs, 1)?)?)
    }
}
