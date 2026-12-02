//! Performer / FAVOR+ attention (Choromanski et al., "Rethinking Attention with Performers"),
//! following `performer-pytorch`: the softmax kernel is approximated with positive orthogonal
//! random features, giving linear-time attention.

use candle_core::{D, DType, Device, Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear, linear_no_bias};

use crate::SelfAttention;
use crate::cache::{CachedAttention, RecurrentCache};
use crate::linear::{DEFAULT_LINEAR_CHUNK_SIZE, chunkwise_causal_linear_with_state};
use crate::utils::{Rng, merge_heads, mm, split_heads};

/// Gram–Schmidt orthonormalisation of the rows of a square `n × n` block.
fn orthogonal_block(rng: &mut Rng, n: usize) -> Vec<Vec<f64>> {
    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(n);
    while rows.len() < n {
        let mut v: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
        for r in &rows {
            let dot: f64 = v.iter().zip(r).map(|(a, b)| a * b).sum();
            v.iter_mut().zip(r).for_each(|(a, b)| *a -= dot * b);
        }
        let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        if norm > 1e-8 {
            rows.push(v.into_iter().map(|a| a / norm).collect());
        }
    }
    rows
}

/// `gaussian_orthogonal_random_matrix(nb_rows, nb_columns, scaling=0)` from performer-pytorch:
/// stacked orthogonal blocks whose rows are rescaled to the norms of i.i.d. Gaussian vectors.
pub fn gaussian_orthogonal_random_matrix(
    nb_rows: usize,
    nb_columns: usize,
    seed: u64,
    device: &Device,
) -> Result<Tensor> {
    let mut rng = Rng::new(seed);
    let mut rows = Vec::with_capacity(nb_rows);
    while rows.len() < nb_rows {
        for r in orthogonal_block(&mut rng, nb_columns) {
            if rows.len() < nb_rows {
                rows.push(r);
            }
        }
    }
    let data: Vec<f32> = rows
        .into_iter()
        .flat_map(|r| {
            let mult = (0..nb_columns)
                .map(|_| rng.normal().powi(2))
                .sum::<f64>()
                .sqrt();
            r.into_iter().map(move |x| (x * mult) as f32)
        })
        .collect();
    Tensor::from_vec(data, (nb_rows, nb_columns), device)
}

/// How the exponent in [`softmax_kernel`] is shifted for numerical stability.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stabilizer {
    /// Max over the feature dim of each row (performer-pytorch's query path).
    PerRow,
    /// Max over the whole sequence (performer-pytorch's key path). Leaks future information
    /// through `eps` in causal mode, so it is only used for non-causal attention here.
    PerSequence,
    /// No shift. The exponent is bounded by `|w|²/2`, which is safe in f32 for typical head dims.
    None,
}

/// Positive random features for the softmax kernel. `data`: `(b, h, n, d)`, `projection`: `(m, d)`.
pub fn softmax_kernel(
    data: &Tensor,
    projection: &Tensor,
    stabilizer: Stabilizer,
    eps: f64,
) -> Result<Tensor> {
    let orig_dtype = data.dtype();
    let upcast = matches!(orig_dtype, DType::F16 | DType::BF16);
    let data = if upcast {
        data.to_dtype(DType::F32)?
    } else {
        data.clone()
    };
    let proj = if projection.dtype() == data.dtype() {
        projection.clone()
    } else {
        projection.to_dtype(data.dtype())?
    };
    let d = data.dim(D::Minus1)?;
    let m = proj.dim(0)?;
    let normalizer = (d as f64).powf(-0.25);
    let ratio = (m as f64).powf(-0.5);

    let data_dash = mm(
        &(&data * normalizer)?,
        &proj
            .t()?
            .unsqueeze(0)?
            .unsqueeze(0)?
            .broadcast_as((data.dim(0)?, data.dim(1)?, d, m))?,
    )?; // (b, h, n, m)
    let diag = ((data.sqr()?.sum_keepdim(D::Minus1)? / 2.0)? * normalizer.powi(2))?;
    let shifted = data_dash.broadcast_sub(&diag)?;
    let shifted = match stabilizer {
        Stabilizer::PerRow => shifted.broadcast_sub(&data_dash.max_keepdim(D::Minus1)?)?,
        Stabilizer::PerSequence => {
            shifted.broadcast_sub(&data_dash.max_keepdim(D::Minus1)?.max_keepdim(D::Minus2)?)?
        }
        Stabilizer::None => shifted,
    };
    let feats = shifted.exp()?;
    let out = ((feats + eps)? * ratio)?;
    if upcast {
        out.to_dtype(orig_dtype)
    } else {
        Ok(out)
    }
}

/// Non-causal linear attention over feature maps. `q`,`k`: `(b, h, n, m)`, `v`: `(b, h, n, e)`.
pub fn favor_linear_attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    let k_sum = k.sum_keepdim(D::Minus2)?; // (b, h, 1, m)
    let d_inv = q.broadcast_mul(&k_sum)?.sum_keepdim(D::Minus1)?.recip()?; // (b, h, n, 1)
    let context = mm(&k.t()?, v)?; // (b, h, m, e)
    mm(q, &context)?.broadcast_mul(&d_inv)
}

/// Causal FAVOR+ via chunkwise parallel linear attention.
/// `q`,`k`: `(b, h, n, m)`, `v`: `(b, h, n, e)`.
pub fn favor_causal_linear_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    eps: f64,
) -> Result<Tensor> {
    Ok(chunkwise_causal_linear_with_state(
        q,
        k,
        v,
        None,
        None,
        DEFAULT_LINEAR_CHUNK_SIZE,
        eps,
        true,
    )?
    .0)
}

/// performer-pytorch's default: `int(dim_head * ln(dim_head))`.
pub fn default_nb_features(dim_head: usize) -> usize {
    ((dim_head as f64) * (dim_head as f64).ln()) as usize
}

/// The inner `FastAttention` module of performer-pytorch (operates on per-head q, k, v).
#[derive(Debug, Clone)]
pub struct FastAttention {
    dim_head: usize,
    nb_features: usize,
    causal: bool,
    projection: Tensor,
    seed: u64,
    causal_key_stabilizer: Stabilizer,
}

impl FastAttention {
    /// `nb_features` defaults to `dim_head * ln(dim_head)` in performer-pytorch.
    pub fn new(
        dim_head: usize,
        nb_features: Option<usize>,
        causal: bool,
        seed: u64,
        device: &Device,
    ) -> Result<Self> {
        let nb_features = nb_features.unwrap_or_else(|| default_nb_features(dim_head));
        let projection = gaussian_orthogonal_random_matrix(nb_features, dim_head, seed, device)?;
        Self::try_from_projection(projection, causal, seed)
    }

    /// Fallible version of [`Self::from_projection`].
    pub fn try_from_projection(projection: Tensor, causal: bool, seed: u64) -> Result<Self> {
        let (nb_features, dim_head) = projection.dims2()?;
        Ok(Self {
            projection,
            dim_head,
            nb_features,
            causal,
            seed,
            causal_key_stabilizer: Stabilizer::None,
        })
    }

    /// Use a given `(nb_features, dim_head)` projection, e.g. `fast_attention.projection_matrix`
    /// from a performer-pytorch checkpoint. Panics if `projection` is not 2-D; prefer
    /// [`Self::try_from_projection`] when validating untrusted tensors.
    pub fn from_projection(projection: Tensor, causal: bool, seed: u64) -> Self {
        Self::try_from_projection(projection, causal, seed).expect("projection must be 2-D")
    }

    /// Key stabilizer in causal mode. The default, [`Stabilizer::None`], keeps outputs strictly causal.
    /// [`Stabilizer::PerSequence`] reproduces performer-pytorch bit-for-bit, but it leaks a small
    /// amount of future information.
    pub fn set_causal_key_stabilizer(&mut self, stabilizer: Stabilizer) {
        self.causal_key_stabilizer = stabilizer;
    }

    pub fn projection(&self) -> &Tensor {
        &self.projection
    }

    /// Resample the random projection (performer-pytorch's `redraw_projection_matrix`).
    pub fn redraw_projection(&mut self) -> Result<()> {
        self.seed = self.seed.wrapping_add(1);
        self.projection = gaussian_orthogonal_random_matrix(
            self.nb_features,
            self.dim_head,
            self.seed,
            self.projection.device(),
        )?;
        Ok(())
    }

    pub fn forward(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
        // By default, causal keys are not shifted by a sequence-wide max as in performer-pytorch,
        // because that lets future tokens influence past outputs (see `set_causal_key_stabilizer`).
        let key_stab = if self.causal {
            self.causal_key_stabilizer
        } else {
            Stabilizer::PerSequence
        };
        let qf = softmax_kernel(q, &self.projection, Stabilizer::PerRow, 1e-4)?;
        let kf = softmax_kernel(k, &self.projection, key_stab, 1e-4)?;
        if self.causal {
            favor_causal_linear_attention(&qf, &kf, v, 1e-6)
        } else {
            favor_linear_attention(&qf, &kf, v)
        }
    }
}

/// Full Performer self-attention block (projections + FAVOR+).
#[derive(Debug, Clone)]
pub struct PerformerAttention {
    heads: usize,
    fast: FastAttention,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
}

impl PerformerAttention {
    pub fn new(
        dim: usize,
        heads: usize,
        dim_head: usize,
        nb_features: Option<usize>,
        causal: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let inner = heads * dim_head;
        // Load `fast_attention.projection_matrix` when the checkpoint has one; otherwise sample it.
        let m = nb_features.unwrap_or_else(|| default_nb_features(dim_head));
        let proj_vb = vb.pp("fast_attention");
        let fast = if proj_vb.contains_tensor("projection_matrix") {
            let projection = proj_vb.get((m, dim_head), "projection_matrix")?;
            FastAttention::try_from_projection(projection, causal, 0)?
        } else {
            FastAttention::new(dim_head, Some(m), causal, 0, vb.device())?
        };
        Ok(Self {
            heads,
            fast,
            to_q: linear_no_bias(dim, inner, vb.pp("to_q"))?,
            to_k: linear_no_bias(dim, inner, vb.pp("to_k"))?,
            to_v: linear_no_bias(dim, inner, vb.pp("to_v"))?,
            to_out: linear(inner, dim, vb.pp("to_out"))?,
        })
    }

    pub fn fast_attention_mut(&mut self) -> &mut FastAttention {
        &mut self.fast
    }

    pub fn redraw_projection(&mut self) -> Result<()> {
        self.fast.redraw_projection()
    }
}

impl SelfAttention for PerformerAttention {
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let q = split_heads(&self.to_q.forward(x)?, self.heads)?;
        let k = split_heads(&self.to_k.forward(x)?, self.heads)?;
        let mut v = split_heads(&self.to_v.forward(x)?, self.heads)?;
        if let Some(mask) = mask {
            // As in performer-pytorch: masked positions get their values zeroed.
            let (b, n) = mask.dims2()?;
            let keep = mask.to_dtype(v.dtype())?.reshape((b, 1, n, 1))?;
            v = v.broadcast_mul(&keep)?;
        }
        let out = self.fast.forward(&q, &k, &v)?;
        self.to_out.forward(&merge_heads(&out)?)
    }
}

impl CachedAttention for PerformerAttention {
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
        if !self.fast.causal {
            candle_core::bail!("CachedAttention for PerformerAttention requires causal = true");
        }
        if self.fast.causal_key_stabilizer != Stabilizer::None {
            candle_core::bail!(
                "CachedAttention for PerformerAttention requires Stabilizer::None (strictly causal)"
            );
        }
        let q = split_heads(&self.to_q.forward(x)?, self.heads)?;
        let k = split_heads(&self.to_k.forward(x)?, self.heads)?;
        let mut v = split_heads(&self.to_v.forward(x)?, self.heads)?;
        if let Some(mask) = mask {
            let (b, n) = mask.dims2()?;
            let keep = mask.to_dtype(v.dtype())?.reshape((b, 1, n, 1))?;
            v = v.broadcast_mul(&keep)?;
        }
        let qf = softmax_kernel(&q, &self.fast.projection, Stabilizer::PerRow, 1e-4)?;
        let kf = softmax_kernel(&k, &self.fast.projection, Stabilizer::None, 1e-4)?;
        let out = cache.step(&qf, &kf, &v, 1e-6, true)?;
        self.to_out.forward(&merge_heads(&out)?)
    }
}
