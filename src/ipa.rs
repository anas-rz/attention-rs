//! Invariant Point Attention (Jumper et al., AlphaFold2 structure module), following lucidrains'
//! `invariant-point-attention`. Each residue has a frame (rotation `R_i`, translation `t_i`). Its
//! attention logits add three terms: scalar `q·k`, a pairwise-representation bias, and minus the
//! weighted squared distance between query and key *points* mapped into the global frame. Values are
//! aggregated as scalars, pairwise features and points (mapped back into the query's local frame,
//! plus their norms), so the output is invariant to global rotations and translations.

use candle_core::{D, Result, Tensor};
use candle_nn::{Init, Linear, Module, VarBuilder, linear, linear_no_bias};

use crate::utils::{MASK_VALUE, masked_fill, mm};

#[derive(Debug, Clone)]
pub struct IpaConfig {
    pub dim: usize,
    pub heads: usize,
    pub scalar_key_dim: usize,
    pub scalar_value_dim: usize,
    pub point_key_dim: usize,
    pub point_value_dim: usize,
    /// Pairwise representation width; `None` = no pairwise bias / values.
    pub pairwise_repr_dim: Option<usize>,
    pub eps: f64,
}

impl IpaConfig {
    /// lucidrains defaults: 8 heads, scalar dims 16, point dims 4, pairwise dim = `dim`.
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            heads: 8,
            scalar_key_dim: 16,
            scalar_value_dim: 16,
            point_key_dim: 4,
            point_value_dim: 4,
            pairwise_repr_dim: Some(dim),
            eps: 1e-8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct InvariantPointAttention {
    cfg: IpaConfig,
    to_scalar_q: Linear,
    to_scalar_k: Linear,
    to_scalar_v: Linear,
    to_point_q: Linear,
    to_point_k: Linear,
    to_point_v: Linear,
    /// Raw per-head point weights (softplus is applied).
    point_weights: Tensor,
    to_pairwise_attn_bias: Option<Linear>,
    to_out: Linear,
}

impl InvariantPointAttention {
    pub fn new(cfg: IpaConfig, vb: VarBuilder) -> Result<Self> {
        let h = cfg.heads;
        let pd = cfg.pairwise_repr_dim.unwrap_or(0);
        let out_in = h * (cfg.scalar_value_dim + pd + cfg.point_value_dim * 4);
        // softplus^-1(1) = log(e - 1)
        let init = Init::Const((std::f64::consts::E - 1.0).ln());
        Ok(Self {
            to_scalar_q: linear_no_bias(cfg.dim, cfg.scalar_key_dim * h, vb.pp("to_scalar_q"))?,
            to_scalar_k: linear_no_bias(cfg.dim, cfg.scalar_key_dim * h, vb.pp("to_scalar_k"))?,
            to_scalar_v: linear_no_bias(cfg.dim, cfg.scalar_value_dim * h, vb.pp("to_scalar_v"))?,
            to_point_q: linear_no_bias(cfg.dim, cfg.point_key_dim * h * 3, vb.pp("to_point_q"))?,
            to_point_k: linear_no_bias(cfg.dim, cfg.point_key_dim * h * 3, vb.pp("to_point_k"))?,
            to_point_v: linear_no_bias(cfg.dim, cfg.point_value_dim * h * 3, vb.pp("to_point_v"))?,
            point_weights: vb.get_with_hints(h, "point_weights", init)?,
            to_pairwise_attn_bias: cfg
                .pairwise_repr_dim
                .map(|p| linear(p, h, vb.pp("to_pairwise_attn_bias").pp("0")))
                .transpose()?,
            to_out: linear(out_in, cfg.dim, vb.pp("to_out"))?,
            cfg,
        })
    }

    /// `single`: `(b, n, dim)`; `pairwise`: `(b, n, n, pairwise_dim)` (required iff configured);
    /// `rotations`: `(b, n, 3, 3)`; `translations`: `(b, n, 3)`; `mask`: `(b, n)` keep-mask.
    pub fn forward(
        &self,
        single: &Tensor,
        pairwise: Option<&Tensor>,
        rotations: &Tensor,
        translations: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let cfg = &self.cfg;
        let (b, n, _) = single.dims3()?;
        let h = cfg.heads;
        let bh = b * h;
        if self.to_pairwise_attn_bias.is_some() != pairwise.is_some() {
            candle_core::bail!(
                "pairwise representation must be given iff pairwise_repr_dim is set"
            );
        }
        let num_logits = if pairwise.is_some() { 3.0 } else { 2.0 };

        // 'b n (h d) -> (b h) n d'
        let heads = |t: &Tensor| -> Result<Tensor> {
            let d = t.dim(2)? / h;
            t.reshape((b, n, h, d))?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((bh, n, d))
        };
        let (qs, ks, vs) = (
            heads(&self.to_scalar_q.forward(single)?)?,
            heads(&self.to_scalar_k.forward(single)?)?,
            heads(&self.to_scalar_v.forward(single)?)?,
        );
        // Frames repeated per head: (bh, n, 3, 3) and (bh, n, 1, 3).
        let rot = rotations
            .unsqueeze(1)?
            .broadcast_as((b, h, n, 3, 3))?
            .reshape((bh * n, 3, 3))?;
        let trans = translations
            .unsqueeze(1)?
            .broadcast_as((b, h, n, 3))?
            .reshape((bh, n, 1, 3))?;
        // 'b n (h d c) -> (b h) n d c', then into the global frame: p R + t.
        let to_global = |t: &Tensor| -> Result<Tensor> {
            let d = t.dim(2)? / (h * 3);
            let p = t
                .reshape((b, n, h, d * 3))?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((bh * n, d, 3))?;
            mm(&p, &rot)?.reshape((bh, n, d, 3))?.broadcast_add(&trans)
        };
        let qp = to_global(&self.to_point_q.forward(single)?)?;
        let kp = to_global(&self.to_point_k.forward(single)?)?;
        let vp = to_global(&self.to_point_v.forward(single)?)?;

        let scalar_scale = (num_logits * cfg.scalar_key_dim as f64).powf(-0.5);
        let mut logits = (mm(&qs, &ks.t()?)? * scalar_scale)?;

        // Squared point distances, summed over points and coordinates: (bh, i, j).
        let pk = cfg.point_key_dim * 3;
        let qf = qp.reshape((bh, n, 1, pk))?;
        let kf = kp.reshape((bh, 1, n, pk))?;
        let dist = qf.broadcast_sub(&kf)?.sqr()?.sum(D::Minus1)?;
        let weights = softplus(&self.point_weights)?;
        let weights = weights
            .unsqueeze(0)?
            .broadcast_as((b, h))?
            .reshape((bh, 1, 1))?;
        let point_scale = (num_logits * cfg.point_key_dim as f64 * 4.5).powf(-0.5);
        logits = (logits + (dist.broadcast_mul(&weights)? * (-0.5 * point_scale))?)?;

        if let (Some(proj), Some(pair)) = (&self.to_pairwise_attn_bias, pairwise) {
            // 'b i j h -> (b h) i j'
            let bias = proj
                .forward(pair)?
                .permute((0, 3, 1, 2))?
                .contiguous()?
                .reshape((bh, n, n))?;
            logits = (logits + (bias * num_logits.powf(-0.5))?)?;
        }
        if let Some(m) = mask {
            let m = m.to_dtype(logits.dtype())?;
            let keep = m.unsqueeze(2)?.broadcast_mul(&m.unsqueeze(1)?)?; // (b, i, j)
            let keep = keep
                .unsqueeze(1)?
                .broadcast_as((b, h, n, n))?
                .reshape((bh, n, n))?;
            logits = masked_fill(&logits, &keep.eq(0f64)?, MASK_VALUE)?;
        }
        let attn = candle_nn::ops::softmax_last_dim(&logits.contiguous()?)?;

        // Aggregate.
        let merge = |t: &Tensor| -> Result<Tensor> {
            // '(b h) n d -> b n (h d)'
            let d = t.dim(2)?;
            t.reshape((b, h, n, d))?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((b, n, h * d))
        };
        let res_scalar = merge(&mm(&attn, &vs)?)?;
        let pv = cfg.point_value_dim;
        let pts = mm(&attn, &vp.reshape((bh, n, pv * 3))?)?.reshape((bh, n, pv, 3))?;
        // Back into the local frame: (p - t) Rᵀ.
        let local = mm(
            &pts.broadcast_sub(&trans)?.reshape((bh * n, pv, 3))?,
            &rot.t()?,
        )?
        .reshape((bh, n, pv, 3))?;
        let norm = (local.sqr()?.sum(D::Minus1)? + cfg.eps)?.sqrt()?; // (bh, n, pv)
        let res_points = merge(&local.reshape((bh, n, pv * 3))?)?;
        let res_norm = merge(&norm)?;
        let mut results = vec![res_scalar, res_points, res_norm];
        if let Some(pair) = pairwise {
            // 'b h i j, b i j d -> b h i d', merged to 'b i (h d)'.
            let pd = pair.dim(3)?;
            let a = attn
                .reshape((b, h, n, n))?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((b * n, h, n))?;
            let p = pair.contiguous()?.reshape((b * n, n, pd))?;
            results.push(mm(&a, &p)?.reshape((b, n, h * pd))?);
        }
        self.to_out.forward(&Tensor::cat(&results, D::Minus1)?)
    }
}

/// `softplus(x) = log(1 + exp(x))`, computed stably.
fn softplus(x: &Tensor) -> Result<Tensor> {
    // max(x, 0) + log(1 + exp(-|x|))
    x.relu()? + (x.abs()?.neg()?.exp()? + 1.0)?.log()?
}
