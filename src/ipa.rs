//! Invariant Point Attention (Jumper et al., AlphaFold2 structure module), following lucidrains'
//! `invariant-point-attention`. Each residue has a frame (rotation `R_i`, translation `t_i`). Its
//! attention logits add three terms: scalar `q·k`, a pairwise-representation bias, and minus the
//! weighted squared distance between query and key *points* mapped into the global frame. Values are
//! aggregated as scalars, pairwise features and points (mapped back into the query's local frame,
//! plus their norms), so the output is invariant to global rotations and translations.
//!
//! Also [`IpaBlock`] (IPA + feed-forward) and [`IpaTransformer`] (blocks with quaternion frame
//! updates, as in lucidrains' `IPATransformer`).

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

/// Rotation matrices `(..., 3, 3)` from quaternions `(..., 4)` (real part first, any norm), in the
/// convention points are multiplied as row vectors `p R` (pytorch3d's `quaternion_to_matrix`).
pub fn quaternion_to_matrix(q: &Tensor) -> Result<Tensor> {
    let c = |i: usize| q.narrow(D::Minus1, i, 1);
    let (r, i, j, k) = (c(0)?, c(1)?, c(2)?, c(3)?);
    let two_s = q.sqr()?.sum_keepdim(D::Minus1)?.recip()?.affine(2.0, 0.0)?;
    let one_minus = |a: &Tensor, b: &Tensor| -> Result<Tensor> {
        (a.sqr()? + b.sqr()?)?.mul(&two_s)?.affine(-1.0, 1.0)
    };
    let two = |t: Tensor| t.mul(&two_s);
    let entries = [
        one_minus(&j, &k)?,
        two((i.mul(&j)? - k.mul(&r)?)?)?,
        two((i.mul(&k)? + j.mul(&r)?)?)?,
        two((i.mul(&j)? + k.mul(&r)?)?)?,
        one_minus(&i, &k)?,
        two((j.mul(&k)? - i.mul(&r)?)?)?,
        two((i.mul(&k)? - j.mul(&r)?)?)?,
        two((j.mul(&k)? + i.mul(&r)?)?)?,
        one_minus(&i, &j)?,
    ];
    let mut dims = q.dims().to_vec();
    dims.pop();
    dims.extend([3, 3]);
    Tensor::cat(&entries, D::Minus1)?.reshape(dims)
}

/// Hamilton product `a ⊗ b` (real part first), standardised to a non-negative real part
/// (pytorch3d's `quaternion_multiply`).
pub fn quaternion_multiply(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let c = |t: &Tensor, i: usize| t.narrow(D::Minus1, i, 1);
    let (aw, ax, ay, az) = (c(a, 0)?, c(a, 1)?, c(a, 2)?, c(a, 3)?);
    let (bw, bx, by, bz) = (c(b, 0)?, c(b, 1)?, c(b, 2)?, c(b, 3)?);
    let ow = (((aw.mul(&bw)? - ax.mul(&bx)?)? - ay.mul(&by)?)? - az.mul(&bz)?)?;
    let ox = (((aw.mul(&bx)? + ax.mul(&bw)?)? + ay.mul(&bz)?)? - az.mul(&by)?)?;
    let oy = (((aw.mul(&by)? - ax.mul(&bz)?)? + ay.mul(&bw)?)? + az.mul(&bx)?)?;
    let oz = (((aw.mul(&bz)? + ax.mul(&by)?)? - ay.mul(&bx)?)? + az.mul(&bw)?)?;
    let out = Tensor::cat(&[&ow, &ox, &oy, &oz], D::Minus1)?;
    let negative = ow.lt(0f64)?.broadcast_as(out.shape())?;
    negative.where_cond(&out.neg()?, &out)
}

/// `IPABlock`: IPA and a ReLU feed-forward (`ff_num_layers` linear layers of width `dim * ff_mult`),
/// each residual, with post-LayerNorm (AlphaFold2) or pre-LayerNorm.
#[derive(Debug, Clone)]
pub struct IpaBlock {
    post_norm: bool,
    attn_norm: candle_nn::LayerNorm,
    attn: InvariantPointAttention,
    ff_norm: candle_nn::LayerNorm,
    ff: Vec<Linear>,
}

impl IpaBlock {
    /// lucidrains defaults: `ff_mult = 1`, `ff_num_layers = 3`, `post_norm = true`.
    pub fn new(
        cfg: IpaConfig,
        ff_mult: usize,
        ff_num_layers: usize,
        post_norm: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let dim = cfg.dim;
        let hidden = dim * ff_mult;
        let ff = (0..ff_num_layers)
            .map(|i| {
                let d_in = if i == 0 { dim } else { hidden };
                let d_out = if i + 1 == ff_num_layers { dim } else { hidden };
                linear(d_in, d_out, vb.pp("ff").pp((2 * i).to_string()))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            post_norm,
            attn_norm: candle_nn::layer_norm(dim, 1e-5, vb.pp("attn_norm"))?,
            attn: InvariantPointAttention::new(cfg, vb.pp("attn"))?,
            ff_norm: candle_nn::layer_norm(dim, 1e-5, vb.pp("ff_norm"))?,
            ff,
        })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        pairwise: Option<&Tensor>,
        rotations: &Tensor,
        translations: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let attn_in = if self.post_norm {
            x.clone()
        } else {
            self.attn_norm.forward(x)?
        };
        let mut x = (self
            .attn
            .forward(&attn_in, pairwise, rotations, translations, mask)?
            + x)?;
        if self.post_norm {
            x = self.attn_norm.forward(&x)?;
        }
        let mut h = if self.post_norm {
            x.clone()
        } else {
            self.ff_norm.forward(&x)?
        };
        for (i, l) in self.ff.iter().enumerate() {
            h = l.forward(&h)?;
            if i + 1 < self.ff.len() {
                h = h.relu()?;
            }
        }
        let x = (h + x)?;
        if self.post_norm {
            self.ff_norm.forward(&x)
        } else {
            Ok(x)
        }
    }
}

/// `IPATransformer`: `depth` IPA blocks, each followed by a frame update (a linear layer predicts a
/// quaternion update `(1, b, c, d)`, normalised and composed, and a translation update in the
/// current frame). Frames start at the identity unless given.
#[derive(Debug, Clone)]
pub struct IpaTransformer {
    layers: Vec<(IpaBlock, Linear)>,
    to_points: Option<Linear>,
}

/// `(single, translations, quaternions)` after the last layer.
pub type IpaTransformerOutput = (Tensor, Tensor, Tensor);

impl IpaTransformer {
    /// `predict_points` adds `to_points` (local points mapped into the final frames). The token
    /// embedding of the PyTorch module is not included: pass embedded inputs.
    pub fn new(cfg: IpaConfig, depth: usize, predict_points: bool, vb: VarBuilder) -> Result<Self> {
        let dim = cfg.dim;
        let layers = (0..depth)
            .map(|i| -> Result<_> {
                let l = vb.pp("layers").pp(i.to_string());
                Ok((
                    IpaBlock::new(cfg.clone(), 1, 3, true, l.pp("0"))?,
                    linear(dim, 6, l.pp("1"))?,
                ))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            layers,
            to_points: predict_points
                .then(|| linear(dim, 3, vb.pp("to_points")))
                .transpose()?,
        })
    }

    /// `single`: `(b, n, dim)`; optional starting `translations` `(b, n, 3)` and `quaternions`
    /// `(b, n, 4)`. Returns the updated single representation, translations and quaternions.
    pub fn forward(
        &self,
        single: &Tensor,
        pairwise: Option<&Tensor>,
        translations: Option<&Tensor>,
        quaternions: Option<&Tensor>,
    ) -> Result<IpaTransformerOutput> {
        let (b, n, _) = single.dims3()?;
        let device = single.device();
        let mut quats = match quaternions {
            Some(q) => q.clone(),
            None => Tensor::new(&[1f32, 0.0, 0.0, 0.0], device)?
                .broadcast_as((b, n, 4))?
                .contiguous()?,
        };
        let mut trans = match translations {
            Some(t) => t.clone(),
            None => Tensor::zeros((b, n, 3), single.dtype(), device)?,
        };
        let mut x = single.clone();
        for (block, to_update) in &self.layers {
            let rot = quaternion_to_matrix(&quats)?;
            x = block.forward(&x, pairwise, &rot, &trans, None)?;
            let update = to_update.forward(&x)?;
            let q_upd = update.narrow(2, 0, 3)?.pad_with_zeros(2, 1, 0)?;
            let one = Tensor::new(&[1f32, 0.0, 0.0, 0.0], device)?.reshape((1, 1, 4))?;
            let q_upd = q_upd.broadcast_add(&one)?;
            let q_upd = q_upd.broadcast_div(&q_upd.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?)?;
            quats = quaternion_multiply(&quats, &q_upd)?;
            // translation update expressed in the current frame: t += u R
            let t_upd = update.narrow(2, 3, 3)?.reshape((b * n, 1, 3))?;
            trans = (trans + mm(&t_upd, &rot.reshape((b * n, 3, 3))?)?.reshape((b, n, 3))?)?;
        }
        Ok((x, trans, quats))
    }

    /// With `predict_points`: the predicted points in the global frame, `(b, n, 3)`.
    pub fn predict_points(&self, out: &IpaTransformerOutput) -> Result<Tensor> {
        let (x, trans, quats) = out;
        let Some(to_points) = &self.to_points else {
            candle_core::bail!("built without predict_points");
        };
        let (b, n, _) = x.dims3()?;
        let local = to_points.forward(x)?.reshape((b * n, 1, 3))?;
        let rot = quaternion_to_matrix(quats)?.reshape((b * n, 3, 3))?;
        mm(&local, &rot)?.reshape((b, n, 3))? + trans
    }
}
