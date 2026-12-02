//! Sparse Sinkhorn attention (Tay et al., "Sparse Sinkhorn Attention"), following lucidrains'
//! `sinkhorn-transformer` (`SinkhornSelfAttention`). The sequence is split into buckets; a small
//! sort net scores, for every query bucket, which key buckets to attend to. Each query bucket then
//! attends to its own bucket plus the chosen ones, so cost is O(n · bucket_size · (1 + n_top)).
//!
//! Only the default non-permutative mode is ported: buckets are picked with the differentiable top-k
//! (each pick is weighted by its softmax probability). The Gumbel-Sinkhorn mode samples noise even
//! at inference, so it can't be reproduced or tested against PyTorch.
//!
//! Supported: the attention sort net (bucket means, scaled dot product) or the simple sort net (a
//! learned projection), sortcut (every query bucket uses the same top `n_sortcut` buckets),
//! separate key/value bucket sizes, local-attention heads, and causal mode. Causal mode, as in the
//! PyTorch module, picks among a learned null bucket and earlier buckets only, and rotates half of
//! the heads by `bucket_size - 1` so bucket boundaries differ between the two halves.

use candle_core::{D, DType, Result, Tensor};
use candle_nn::{Init, Linear, Module, VarBuilder, linear, linear_no_bias};

use crate::local::{LocalAttentionConfig, local_attention};
use crate::utils::{
    MASK_VALUE, cumsum, masked_fill, merge_heads, mm, softmax_last_dim_f32, split_heads,
};

#[derive(Debug, Clone)]
pub struct SinkhornConfig {
    pub dim: usize,
    pub heads: usize,
    pub dim_head: usize,
    pub bucket_size: usize,
    /// Key/value bucket size (non-causal only). Defaults to `bucket_size`. When it differs, query
    /// buckets attend only to the chosen key buckets (no local bucket).
    pub kv_bucket_size: Option<usize>,
    /// Sequence length the simple sort net is built for (its projection has
    /// `max_seq_len / kv_bucket_size` outputs); inputs must have exactly this length.
    pub max_seq_len: usize,
    pub causal: bool,
    /// Non-causal: every query bucket uses the same top `n_sortcut` key buckets (0 = off).
    pub n_sortcut: usize,
    /// Softmax temperature of the top-k picks (attention sort net, causal; simple sort net).
    pub temperature: f64,
    pub use_simple_sort_net: bool,
    /// The first `n_local_attn_heads` heads use plain local (windowed) attention.
    pub n_local_attn_heads: usize,
    /// Buckets chosen per query bucket.
    pub n_top_buckets: usize,
}

impl SinkhornConfig {
    /// lucidrains defaults: `temperature = 0.75`, `n_top_buckets = 1`, everything else off.
    pub fn new(
        dim: usize,
        heads: usize,
        dim_head: usize,
        bucket_size: usize,
        max_seq_len: usize,
    ) -> Self {
        Self {
            dim,
            heads,
            dim_head,
            bucket_size,
            kv_bucket_size: None,
            max_seq_len,
            causal: false,
            n_sortcut: 0,
            temperature: 0.75,
            use_simple_sort_net: false,
            n_local_attn_heads: 0,
            n_top_buckets: 1,
        }
    }
}

/// lucidrains' `differentiable_topk` over the last dim of `x` `(bh, n, m)`: `k` rounds of "softmax,
/// take the max, then exclude it". Returns the picked indices and their probabilities, each
/// `(bh, n * k)`, ordered as `n`-major (all picks of row 0, then row 1, ...).
fn differentiable_topk(x: &Tensor, k: usize, temperature: f64) -> Result<(Tensor, Tensor)> {
    let (bh, n, m) = x.dims3()?;
    let cols = Tensor::arange(0u32, m as u32, x.device())?.reshape((1, 1, m))?;
    let mut x = x.clone();
    let (mut idxs, mut vals) = (Vec::with_capacity(k), Vec::with_capacity(k));
    for i in 0..k {
        let p = softmax_last_dim_f32(&(&x / temperature)?)?;
        let idx = p.argmax_keepdim(D::Minus1)?; // (bh, n, 1)
        vals.push(p.max_keepdim(D::Minus1)?);
        if i + 1 < k {
            let picked = cols.broadcast_eq(&idx)?;
            x = masked_fill(&x, &picked, f32::NEG_INFINITY)?;
        }
        idxs.push(idx);
    }
    Ok((
        Tensor::cat(&idxs, 2)?.reshape((bh, n * k))?,
        Tensor::cat(&vals, 2)?.reshape((bh, n * k))?,
    ))
}

/// `t` `(bh, nb, s, ...)` → `(bh, r, s, ...)` with row `i` = `t[idx[i]]`.
fn gather_buckets(t: &Tensor, idx: &Tensor) -> Result<Tensor> {
    let dims = t.dims().to_vec();
    let (bh, nb) = (dims[0], dims[1]);
    let inner: usize = dims[2..].iter().product();
    let r = idx.dim(1)?;
    let flat = t.reshape((bh, nb, inner))?;
    let index = idx
        .unsqueeze(2)?
        .broadcast_as((bh, r, inner))?
        .contiguous()?;
    let mut out_dims = dims.clone();
    out_dims[1] = r;
    flat.gather(&index, 1)?.reshape(out_dims)
}

/// `reorder_buckets` for a one-hot-times-probability reordering matrix.
fn reorder(t: &Tensor, idx: &Tensor, vals: &Tensor) -> Result<Tensor> {
    let picked = gather_buckets(t, idx)?;
    let (bh, r) = vals.dims2()?;
    picked.broadcast_mul(&vals.reshape((bh, r, 1, 1))?)
}

fn bucket(t: &Tensor, buckets: usize) -> Result<Tensor> {
    let mut dims = t.dims().to_vec();
    let n = dims.remove(1);
    dims.insert(1, buckets);
    dims.insert(2, n / buckets);
    t.reshape(dims)
}

fn cumavg(t: &Tensor, dim: usize) -> Result<Tensor> {
    let n = t.dim(dim)?;
    let mut shape = vec![1; t.rank()];
    shape[dim] = n;
    let r = Tensor::arange(1u32, n as u32 + 1, t.device())?
        .to_dtype(t.dtype())?
        .reshape(shape)?;
    cumsum(t, dim)?.broadcast_div(&r)
}

/// Rotate along dim 2 by `n` to the left (`left = true`) or right.
fn rotate(t: &Tensor, n: usize, left: bool) -> Result<Tensor> {
    let len = t.dim(2)?;
    let n = if left { n } else { len - n };
    Tensor::cat(&[&t.narrow(2, n, len - n)?, &t.narrow(2, 0, n)?], 2)
}

/// Apply `f` to heads `from..` of `(b, h, ...)`.
fn on_heads_from(t: &Tensor, from: usize, f: impl Fn(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
    let h = t.dim(1)?;
    Tensor::cat(
        &[&t.narrow(1, 0, from)?, &f(&t.narrow(1, from, h - from)?)?],
        1,
    )
}

#[derive(Debug, Clone)]
pub struct SinkhornSelfAttention {
    cfg: SinkhornConfig,
    kv_bucket_size: usize,
    to_q: Linear,
    to_kv: Linear,
    to_out: Linear,
    /// Simple sort net projection, `(sinkhorn_heads, 2 * dim_head, outputs)`.
    sort_linear: Option<Tensor>,
    /// Causal null key / value, each `(sinkhorn_heads, 1, dim_head)`.
    null_kv: Option<(Tensor, Tensor)>,
}

impl SinkhornSelfAttention {
    pub fn new(cfg: SinkhornConfig, vb: VarBuilder) -> Result<Self> {
        let kv_bucket_size = cfg.kv_bucket_size.unwrap_or(cfg.bucket_size);
        if cfg.bucket_size == 0 || kv_bucket_size == 0 {
            candle_core::bail!("bucket_size and kv_bucket_size must be > 0");
        }
        if cfg.causal && cfg.n_sortcut > 0 {
            candle_core::bail!("sortcut is non-causal only");
        }
        if cfg.causal && kv_bucket_size != cfg.bucket_size {
            candle_core::bail!("different key/value bucket sizes are non-causal only");
        }
        if cfg.n_local_attn_heads > cfg.heads {
            candle_core::bail!(
                "n_local_attn_heads ({}) must be <= heads ({})",
                cfg.n_local_attn_heads,
                cfg.heads
            );
        }
        let sink_heads = cfg.heads - cfg.n_local_attn_heads;
        let inner = cfg.heads * cfg.dim_head;
        let svb = vb.pp("sinkhorn_attention");
        let randn = Init::Randn {
            mean: 0.0,
            stdev: 1.0,
        };
        let sort_linear = cfg
            .use_simple_sort_net
            .then(|| {
                let max_buckets = cfg.max_seq_len / kv_bucket_size;
                let outputs = if cfg.causal {
                    max_buckets + cfg.n_top_buckets
                } else {
                    max_buckets
                };
                svb.pp("sort_net")
                    .get_with_hints((1, sink_heads, cfg.dim_head * 2, outputs), "linear", randn)?
                    .squeeze(0)
            })
            .transpose()?;
        let null_kv = cfg
            .causal
            .then(|| -> Result<_> {
                let shape = (sink_heads, 1, cfg.dim_head);
                Ok((
                    svb.get_with_hints(shape, "null_keys", randn)?,
                    svb.get_with_hints(shape, "null_values", randn)?,
                ))
            })
            .transpose()?;
        Ok(Self {
            kv_bucket_size,
            to_q: linear_no_bias(cfg.dim, inner, vb.pp("to_q"))?,
            to_kv: linear_no_bias(cfg.dim, inner * 2, vb.pp("to_kv"))?,
            to_out: linear(inner, cfg.dim, vb.pp("to_out"))?,
            sort_linear,
            null_kv,
            cfg,
        })
    }

    /// Simple sort net logits: `x` `(bh, buckets, 2d)` @ the per-head projection.
    fn simple_sort(&self, x: &Tensor, b: usize) -> Result<Tensor> {
        let w = self
            .sort_linear
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("simple_sort requires sort_linear weights"))?;
        let (h, din, out) = w.dims3()?;
        let w = w
            .unsqueeze(0)?
            .broadcast_as((b, h, din, out))?
            .reshape((b * h, din, out))?;
        mm(x, &w)
    }

    /// Non-causal Sinkhorn attention. `q`, `k`, `v`: `(b, h, t, d)`; `mask`: `(b, t)` as f32 keep.
    fn attend(&self, q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (b, h, t, d) = q.dims4()?;
        let bh = b * h;
        let (bsz, kv_bsz) = (self.cfg.bucket_size, self.kv_bucket_size);
        let (buckets, kv_buckets) = (t / bsz, t / kv_bsz);
        let n_top = self.cfg.n_top_buckets.min(kv_buckets);
        let sortcut = self.cfg.n_sortcut;
        let (q, k, v) = (
            q.reshape((bh, t, d))?,
            k.reshape((bh, t, d))?,
            v.reshape((bh, t, d))?,
        );
        let b_q = bucket(&q, buckets)?;
        let b_k = bucket(&k, kv_buckets)?;
        let b_v = bucket(&v, kv_buckets)?;

        let (idx, vals) = if self.sort_linear.is_some() {
            if t != self.cfg.max_seq_len {
                candle_core::bail!(
                    "the simple sort net needs length max_seq_len ({})",
                    self.cfg.max_seq_len
                );
            }
            // The simple sort net buckets queries with the key/value bucket size.
            let sq = bucket(&q, kv_buckets)?.sum(2)?;
            let x = Tensor::cat(&[&sq, &b_k.sum(2)?], D::Minus1)?;
            let r = self.simple_sort(&x, b)?.relu()?;
            differentiable_topk(&r, n_top, self.cfg.temperature)?
        } else {
            let sq = if sortcut == 0 {
                b_q.mean(2)?
            } else {
                q.mean_keepdim(1)?
            };
            let sk = b_k.mean(2)?;
            let r = (mm(&sq, &sk.t()?)? * (d as f64).powf(-0.5))?;
            let k = if sortcut == 0 { n_top } else { sortcut };
            differentiable_topk(&r, k, 1.0)?
        };

        let select = |t: &Tensor| -> Result<Tensor> {
            // (bh, rows, s, ...) -> (bh, buckets, rows_per_bucket * s, ...)
            let mut dims = t.dims().to_vec();
            if sortcut > 0 {
                let t = t.narrow(1, 0, sortcut)?;
                dims[1] = 1;
                dims[2] *= sortcut;
                let t = t.reshape(dims.clone())?;
                dims[1] = buckets;
                t.broadcast_as(dims)?.contiguous()
            } else {
                let rows = dims[1];
                dims[2] *= rows / buckets;
                dims[1] = buckets;
                t.reshape(dims)
            }
        };
        let b_k_r = select(&reorder(&b_k, &idx, &vals)?)?;
        let b_v_r = select(&reorder(&b_v, &idx, &vals)?)?;
        let local = buckets == kv_buckets;
        let (b_k, b_v) = if local {
            (
                Tensor::cat(&[&b_k_r, &b_k], 2)?,
                Tensor::cat(&[&b_v_r, &b_v], 2)?,
            )
        } else {
            (b_k_r, b_v_r)
        };
        let mut dots = (mm(&b_q, &b_k.t()?)? * (d as f64).powf(-0.5))?;

        if let Some(mask) = mask {
            let m = mask
                .unsqueeze(1)?
                .broadcast_as((b, h, t))?
                .reshape((bh, t))?;
            let mq = bucket(&m, buckets)?; // (bh, buckets, bsz)
            let mk = bucket(&m, kv_buckets)?;
            let mk_r = select(&gather_buckets(&mk, &idx)?)?;
            let mk = if local {
                Tensor::cat(&[&mk_r, &mk], 2)?
            } else {
                mk_r
            };
            let keep = mq.unsqueeze(3)?.broadcast_mul(&mk.unsqueeze(2)?)?;
            dots = masked_fill(&dots, &keep.eq(0f64)?, MASK_VALUE)?;
        }
        let attn = softmax_last_dim_f32(&dots)?;
        mm(&attn, &b_v)?.reshape((b, h, t, d))
    }

    /// Causal Sinkhorn attention (see the module docs).
    fn attend_causal(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, h, t, d) = q.dims4()?;
        let bh = b * h;
        let bsz = self.cfg.bucket_size;
        let buckets = t / bsz;
        let n_top = self.cfg.n_top_buckets.min(buckets);
        let hh = h / 2;
        let rot = |t: &Tensor| on_heads_from(t, hh, |x| rotate(x, bsz - 1, true));
        let (q, k, v) = (rot(q)?, rot(k)?, rot(v)?);
        let (q, k, v) = (
            q.reshape((bh, t, d))?,
            k.reshape((bh, t, d))?,
            v.reshape((bh, t, d))?,
        );
        let (b_q, b_k, b_v) = (
            bucket(&q, buckets)?,
            bucket(&k, buckets)?,
            bucket(&v, buckets)?,
        );

        // Reordering logits over [null buckets (n_top), buckets], then mask to the past.
        let r = if self.sort_linear.is_some() {
            if t != self.cfg.max_seq_len {
                candle_core::bail!(
                    "the simple sort net needs length max_seq_len ({})",
                    self.cfg.max_seq_len
                );
            }
            let kr = bucket(&Tensor::cat(&[&cumavg(&k, 1)?, &k], D::Minus1)?, buckets)?;
            let x = kr.narrow(2, 0, 1)?.squeeze(2)?;
            let r = self.simple_sort(&x, b)?;
            let r = r.maximum(&(&r * 0.01)?)?; // LeakyReLU(0.01)
            r.narrow(2, 0, buckets + n_top)?
        } else {
            let sq = bucket(&cumavg(&q, 1)?, buckets)?
                .narrow(2, 0, 1)?
                .squeeze(2)?;
            let sk = bucket(&cumavg(&k, 1)?, buckets)?
                .sum(2)?
                .pad_with_zeros(1, n_top, 0)?;
            (mm(&sq, &sk.t()?)? * (d as f64).powf(-0.5))?
        };
        let future: Vec<u8> = (0..buckets)
            .flat_map(|i| (0..buckets + n_top).map(move |c| u8::from(c >= i + n_top)))
            .collect();
        let future = Tensor::from_vec(future, (1, buckets, buckets + n_top), q.device())?;
        let r = masked_fill(&r, &future, f32::MIN)?;
        let (idx, vals) = differentiable_topk(&r, n_top, self.cfg.temperature)?;

        let (null_k, null_v) = self
            .null_kv
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("causal Sinkhorn requires null_kv weights"))?;
        let null = |n: &Tensor| -> Result<Tensor> {
            n.unsqueeze(0)?
                .unsqueeze(2)?
                .broadcast_as((b, h, n_top, bsz, d))?
                .reshape((bh, n_top, bsz, d))
        };
        let with_null_k = Tensor::cat(&[&null(null_k)?, &b_k], 1)?;
        let with_null_v = Tensor::cat(&[&null(null_v)?, &b_v], 1)?;
        let b_k_r = reorder(&with_null_k, &idx, &vals)?.reshape((bh, buckets, bsz * n_top, d))?;
        let b_v_r = reorder(&with_null_v, &idx, &vals)?.reshape((bh, buckets, bsz * n_top, d))?;
        let b_k = Tensor::cat(&[&b_k_r, &b_k], 2)?;
        let b_v = Tensor::cat(&[&b_v_r, &b_v], 2)?;
        let mut dots = (mm(&b_q, &b_k.t()?)? * (d as f64).powf(-0.5))?;

        if let Some(mask) = mask {
            let m = mask.unsqueeze(1)?.broadcast_as((b, h, t))?.contiguous()?;
            let m = on_heads_from(&m.unsqueeze(3)?, hh, |x| rotate(x, bsz - 1, true))?
                .squeeze(3)?
                .reshape((bh, t))?;
            let mq = bucket(&m, buckets)?;
            // Null buckets are always visible.
            let ones = Tensor::ones((bh, n_top, bsz), DType::F32, m.device())?;
            let mk_null = Tensor::cat(&[&ones, &mq], 1)?;
            let mk_r = gather_buckets(&mk_null, &idx)?.reshape((bh, buckets, n_top * bsz))?;
            let mk = Tensor::cat(&[&mk_r, &mq], 2)?;
            let keep = mq.unsqueeze(3)?.broadcast_mul(&mk.unsqueeze(2)?)?;
            dots = masked_fill(&dots, &keep.eq(0f64)?, MASK_VALUE)?;
        }

        // Causal within the bucket; in the rotated heads' last bucket, the wrapped-around tokens
        // (all but the first row) may not see the reordered buckets or the first local key.
        let shift = n_top * bsz;
        let total = shift + bsz;
        let mut cond = vec![0u8; h * buckets * bsz * total];
        for hi in 0..h {
            for u in 0..buckets {
                for i in 0..bsz {
                    for j in 0..total {
                        let mut blocked = j >= shift && j - shift > i;
                        if hi >= hh && u + 1 == buckets && i > 0 && j <= shift {
                            blocked = true;
                        }
                        cond[((hi * buckets + u) * bsz + i) * total + j] = u8::from(blocked);
                    }
                }
            }
        }
        let cond = Tensor::from_vec(cond, (1, h, buckets, bsz, total), q.device())?
            .broadcast_as((b, h, buckets, bsz, total))?
            .reshape((bh, buckets, bsz, total))?;
        dots = masked_fill(&dots, &cond, MASK_VALUE)?;

        let attn = softmax_last_dim_f32(&dots)?;
        let out = mm(&attn, &b_v)?.reshape((b, h, t, d))?;
        on_heads_from(&out, hh, |x| rotate(x, bsz - 1, false))
    }
}

impl crate::SelfAttention for SinkhornSelfAttention {
    /// `x` `(b, n, dim)` with `n` a multiple of `bucket_size` (and of `kv_bucket_size`).
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (_, t, _) = x.dims3()?;
        if !t.is_multiple_of(self.cfg.bucket_size) || !t.is_multiple_of(self.kv_bucket_size) {
            candle_core::bail!("sequence length {t} must be divisible by the bucket sizes");
        }
        let h = self.cfg.heads;
        let q = split_heads(&self.to_q.forward(x)?, h)?;
        let kv = self.to_kv.forward(x)?.chunk(2, D::Minus1)?;
        let (k, v) = (split_heads(&kv[0], h)?, split_heads(&kv[1], h)?);
        let l = self.cfg.n_local_attn_heads;
        let mut outs = Vec::new();
        if l > 0 {
            let local_cfg = LocalAttentionConfig::new(self.cfg.bucket_size, self.cfg.causal);
            let part = |t: &Tensor| t.narrow(1, 0, l);
            outs.push(local_attention(
                &part(&q)?,
                &part(&k)?,
                &part(&v)?,
                mask,
                &local_cfg,
                None,
            )?);
        }
        if l < h {
            let part = |t: &Tensor| t.narrow(1, l, h - l)?.contiguous();
            let maskf = mask.map(|m| m.to_dtype(DType::F32)).transpose()?;
            let (q, k, v) = (part(&q)?, part(&k)?, part(&v)?);
            outs.push(if self.cfg.causal {
                self.attend_causal(&q, &k, &v, maskf.as_ref())?
            } else {
                self.attend(&q, &k, &v, maskf.as_ref())?
            });
        }
        self.to_out.forward(&merge_heads(&Tensor::cat(&outs, 1)?)?)
    }
}
