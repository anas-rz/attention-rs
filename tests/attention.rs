//! Correctness tests: every efficient variant is checked against a reference where an exact
//! equivalence exists, and causal variants are checked for "no information from the future".

use attention_rs::linear::{causal_linear_attention, linear_attention};
use attention_rs::local::{LocalAttentionConfig, local_attention};
use attention_rs::memory_efficient::memory_efficient_attention;
use attention_rs::nystrom::moore_penrose_iter_pinv;
use attention_rs::performer::{FastAttention, gaussian_orthogonal_random_matrix};
use attention_rs::prelude::*;
use attention_rs::utils::{Rng, mm, scaled_dot_product_attention};
use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{VarBuilder, VarMap};

const DEV: Device = Device::Cpu;

fn randn(rng: &mut Rng, shape: &[usize]) -> Result<Tensor> {
    let n: usize = shape.iter().product();
    rng.normal_tensor(1, n, &DEV)?.reshape(shape)
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
    (a - b)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()
}

fn qkv(seed: u64, b: usize, h: usize, n: usize, d: usize) -> Result<(Tensor, Tensor, Tensor)> {
    let mut rng = Rng::new(seed);
    Ok((
        randn(&mut rng, &[b, h, n, d])?,
        randn(&mut rng, &[b, h, n, d])?,
        randn(&mut rng, &[b, h, n, d])?,
    ))
}

fn padding_mask(b: usize, n: usize, keep: usize) -> Result<Tensor> {
    let data: Vec<u8> = (0..b * n).map(|i| u8::from(i % n < keep)).collect();
    Tensor::from_vec(data, (b, n), &DEV)
}

/// Changing tokens at positions >= `t` must not change outputs at positions < `t`. Several split
/// points are tried, including ones off block boundaries, so leaks within a block are caught too.
fn assert_causal(
    f: impl Fn(&Tensor) -> Result<Tensor>,
    b: usize,
    n: usize,
    dim: usize,
) -> Result<()> {
    let mut rng = Rng::new(7);
    let x = randn(&mut rng, &[b, n, dim])?;
    let y1 = f(&x)?;
    for t in [n / 2, n / 2 + 1, n / 2 + 3] {
        let tail = randn(&mut rng, &[b, n - t, dim])?;
        let x2 = Tensor::cat(&[&x.narrow(1, 0, t)?, &tail], 1)?;
        let y2 = f(&x2)?;
        let diff = max_abs_diff(&y1.narrow(1, 0, t)?, &y2.narrow(1, 0, t)?)?;
        if diff >= 1e-4 {
            candle_core::bail!("future leaked into past (split at {t}): {diff}");
        }
        let tail_diff = max_abs_diff(&y1.narrow(1, t, n - t)?, &y2.narrow(1, t, n - t)?)?;
        assert!(
            tail_diff > 1e-4,
            "test is vacuous: output did not depend on the input"
        );
    }
    Ok(())
}

fn vb() -> (VarMap, VarBuilder<'static>) {
    let vm = VarMap::new();
    let vb = VarBuilder::from_varmap(&vm, DType::F32, &DEV);
    (vm, vb)
}

#[test]
fn memory_efficient_matches_standard() -> Result<()> {
    let (q, k, v) = qkv(1, 2, 3, 37, 16)?;
    let mask = padding_mask(2, 37, 30)?;
    for causal in [false, true] {
        for m in [None, Some(&mask)] {
            let reference = scaled_dot_product_attention(&q, &k, &v, m, causal, None, None)?;
            let out = memory_efficient_attention(&q, &k, &v, m, causal, 8, 5)?;
            let diff = max_abs_diff(&reference, &out)?;
            assert!(
                diff < 1e-5,
                "causal={causal} mask={} diff={diff}",
                m.is_some()
            );
        }
    }
    Ok(())
}

#[test]
fn local_attention_with_full_window_matches_standard() -> Result<()> {
    let n = 20;
    let (q, k, v) = qkv(2, 2, 2, n, 8)?;
    let mask = padding_mask(2, n, 15)?;
    for causal in [false, true] {
        let cfg = LocalAttentionConfig::new(n, causal);
        let reference = scaled_dot_product_attention(&q, &k, &v, Some(&mask), causal, None, None)?;
        let out = local_attention(&q, &k, &v, Some(&mask), &cfg, None)?;
        assert!(max_abs_diff(&reference, &out)? < 1e-5, "causal={causal}");
    }
    Ok(())
}

#[test]
fn local_attention_respects_window() -> Result<()> {
    // With window 4 and look_backward 1 (causal), query 15 may only see keys 8..=15.
    let n = 16;
    let (q, k, v) = qkv(3, 1, 1, n, 8)?;
    let cfg = LocalAttentionConfig::new(4, true);
    let out = local_attention(&q, &k, &v, None, &cfg, None)?;
    let mask = padding_mask(1, n, n)?
        .to_dtype(DType::F32)?
        .broadcast_mul(&Tensor::from_vec(
            (0..n).map(|i| f32::from(i >= 8)).collect(),
            (1, n),
            &DEV,
        )?)?
        .to_dtype(DType::U8)?;
    let reference = scaled_dot_product_attention(&q, &k, &v, Some(&mask), true, None, None)?;
    let diff = max_abs_diff(&out.narrow(2, 15, 1)?, &reference.narrow(2, 15, 1)?)?;
    assert!(diff < 1e-5, "diff={diff}");
    Ok(())
}

#[test]
fn linear_attention_matches_naive_formula() -> Result<()> {
    let (q, k, v) = qkv(4, 2, 2, 11, 8)?;
    let out = linear_attention(&q, &k, &v, None)?;
    let qs = (candle_nn::ops::softmax(&q, 3)? * 8f64.powf(-0.5))?;
    let ks = candle_nn::ops::softmax(&k, 2)?;
    let naive = mm(&mm(&qs, &ks.t()?)?, &v)?; // (Q Kᵀ) V — quadratic order, same result
    assert!(max_abs_diff(&out, &naive)? < 1e-5);
    Ok(())
}

#[test]
fn causal_linear_attention_last_position_matches_quadratic_form() -> Result<()> {
    let (q, k, v) = qkv(5, 1, 2, 9, 4)?;
    let out = causal_linear_attention(&q, &k, &v, 1e-12)?;
    // Quadratic form: weights_ij = <φ(q_i), exp(k_j)> for j <= i, row-normalised.
    let qs = (candle_nn::ops::softmax(&q, 3)? * 0.5)?;
    let w = mm(&qs, &k.exp()?.t()?)?;
    let tri = Tensor::tril2(9, DType::F32, &DEV)?;
    let w = w.broadcast_mul(&tri)?;
    let w = w.broadcast_div(&w.sum_keepdim(3)?)?;
    let naive = mm(&w, &v)?;
    assert!(max_abs_diff(&out, &naive)? < 1e-4);
    Ok(())
}

#[test]
fn performer_approximates_softmax_attention() -> Result<()> {
    // Small-norm inputs keep the kernel well-behaved; more features ⇒ lower error.
    let (q, k, v) = qkv(6, 1, 2, 32, 16)?;
    let (q, k) = ((q * 0.3)?, (k * 0.3)?);
    let reference = scaled_dot_product_attention(&q, &k, &v, None, false, None, None)?;
    let err = |m| -> Result<f32> {
        let fa = FastAttention::new(16, Some(m), false, 11, &DEV)?;
        max_abs_diff(&fa.forward(&q, &k, &v)?, &reference)
    };
    let (coarse, fine) = (err(8)?, err(2048)?);
    assert!(fine < 0.1, "fine-grained FAVOR+ error too large: {fine}");
    assert!(
        fine < coarse,
        "more features should help: {fine} vs {coarse}"
    );
    Ok(())
}

#[test]
fn orthogonal_random_features_are_orthogonal_within_block() -> Result<()> {
    let m = gaussian_orthogonal_random_matrix(16, 16, 3, &DEV)?;
    let g = m.matmul(&m.t()?)?.to_vec2::<f32>()?;
    for (i, row) in g.iter().enumerate() {
        for (j, &x) in row.iter().enumerate() {
            if i != j {
                assert!(x.abs() < 1e-3, "rows {i},{j} not orthogonal: {x}");
            }
        }
    }
    Ok(())
}

#[test]
fn moore_penrose_pinv_inverts_well_conditioned_matrix() -> Result<()> {
    let mut rng = Rng::new(9);
    let noise = (randn(&mut rng, &[2, 8, 8])? * 0.05)?;
    let x = Tensor::eye(8, DType::F32, &DEV)?.broadcast_add(&noise)?;
    let z = moore_penrose_iter_pinv(&x, 10)?;
    let id = Tensor::eye(8, DType::F32, &DEV)?.broadcast_as((2, 8, 8))?;
    assert!(max_abs_diff(&mm(&x, &z)?, &id)? < 1e-4);
    Ok(())
}

#[test]
fn gqa_and_mqa_shapes() -> Result<()> {
    let x = randn(&mut Rng::new(1), &[2, 10, 32])?;
    for kv in [4, 2, 1] {
        let (_vm, vb) = vb();
        let attn = Attention::new(AttentionConfig::new(32, 4, 8).kv_heads(kv), vb)?;
        assert_eq!(attn.forward(&x, None)?.dims(), &[2, 10, 32]);
    }
    Ok(())
}

#[test]
fn cross_attention_shapes() -> Result<()> {
    let mut rng = Rng::new(1);
    let x = randn(&mut rng, &[2, 10, 32])?;
    let ctx = randn(&mut rng, &[2, 7, 24])?;
    let (_vm, vb) = vb();
    let attn = Attention::new(
        AttentionConfig::new(32, 4, 8).dim_context(24).rotary(true),
        vb,
    )?;
    assert_eq!(
        attn.forward_with_context(&x, Some(&ctx), None)?.dims(),
        &[2, 10, 32]
    );
    Ok(())
}

#[test]
fn causal_modules_do_not_leak_future() -> Result<()> {
    let (b, n, dim) = (2, 24, 32);
    let cases: Vec<(&str, Box<dyn SelfAttention>)> = {
        let mk = || vb().1;
        vec![
            (
                "mha",
                Box::new(Attention::new(
                    AttentionConfig::new(dim, 4, 8).causal(true),
                    mk(),
                )?),
            ),
            (
                "mha+rotary+gqa",
                Box::new(Attention::new(
                    AttentionConfig::new(dim, 4, 8)
                        .causal(true)
                        .rotary(true)
                        .kv_heads(2),
                    mk(),
                )?),
            ),
            (
                "mha+alibi",
                Box::new(Attention::new(
                    AttentionConfig::new(dim, 4, 8).causal(true).alibi(true),
                    mk(),
                )?),
            ),
            (
                "mha+x-transformers-extras",
                Box::new(Attention::new(
                    AttentionConfig::new(dim, 4, 8)
                        .causal(true)
                        .alibi(true)
                        .qk_norm(true)
                        .num_mem_kv(2)
                        .add_zero_kv(true)
                        .pre_talking_heads(true)
                        .sparse_topk(4)
                        .logit_softclamp(5.0)
                        .head_scale(true)
                        .gate_values(true)
                        .output_gate(true)
                        .head_learned_sink(true),
                    mk(),
                )?),
            ),
            (
                "memory_efficient",
                Box::new(MemoryEfficientAttention::new(dim, 4, 8, true, 8, 8, mk())?),
            ),
            (
                "linear",
                Box::new(LinearAttention::new(dim, 4, 8, true, mk())?),
            ),
            (
                "performer",
                Box::new(PerformerAttention::new(dim, 4, 8, Some(64), true, mk())?),
            ),
            (
                "local",
                Box::new(LocalMHA::new(
                    dim,
                    4,
                    8,
                    LocalAttentionConfig::new(8, true),
                    true,
                    mk(),
                )?),
            ),
            (
                "memory_compressed",
                Box::new(MemoryCompressedAttention::new(dim, 4, true, 3, mk())?),
            ),
            (
                "rela",
                Box::new(ReLA::new(dim, 4, 8, true, 2, false, mk())?),
            ),
            (
                "gau",
                Box::new(Gau::new(
                    dim,
                    16,
                    2.0,
                    false,
                    true,
                    false,
                    FlashNorm::LayerNorm,
                    mk(),
                )?),
            ),
            ("flash", Box::new(Flash::new(causal_flash(dim), mk())?)),
            (
                "long_short",
                Box::new(LongShortAttention::new(dim, 4, 8, true, 8, 4, 1, mk())?),
            ),
            (
                "taylor",
                Box::new(TaylorSeriesLinearAttn::new(causal_taylor(dim), mk())?),
            ),
            (
                "mha+mla",
                Box::new(Attention::new(mla_config(dim).causal(true), mk())?),
            ),
            (
                "infini",
                Box::new(InfiniAttention::new(dim, 4, 8, true, true, mk())?),
            ),
            (
                "sinkhorn",
                Box::new(SinkhornSelfAttention::new(
                    causal_sinkhorn(dim, n, false),
                    mk(),
                )?),
            ),
            (
                "reformer (exact shared-QK path)",
                Box::new(LshSelfAttention::new(
                    {
                        let mut cfg = LshConfig::new(dim, 4, 8);
                        cfg.causal = true;
                        cfg.use_full_attn = true;
                        cfg.num_mem_kv = 2;
                        cfg
                    },
                    mk(),
                )?),
            ),
            (
                "nsa (gqa, overlapping compression, diff top-k)",
                Box::new(SparseAttention::new(
                    {
                        let mut cfg = NsaConfig::new(dim, 8, 4, 8, 8, 4, 8, 2);
                        cfg.causal = true;
                        cfg.kv_heads = Some(2);
                        cfg.use_diff_topk = true;
                        cfg
                    },
                    mk(),
                )?),
            ),
            (
                "nsa (per-head selection)",
                Box::new(SparseAttention::new(
                    {
                        let mut cfg = NsaConfig::new(dim, 8, 4, 8, 4, 4, 4, 3);
                        cfg.causal = true;
                        cfg.query_heads_share_selected_kv = false;
                        cfg
                    },
                    mk(),
                )?),
            ),
            (
                "block_recurrent (states)",
                Box::new(BlockRecurrentAttention::new(
                    BlockRecurrentConfig::new(dim, 4, 8, 6, 3),
                    mk(),
                )?),
            ),
            (
                "block_recurrent (plain XL)",
                Box::new(BlockRecurrentAttention::new(
                    BlockRecurrentConfig::new(dim, 4, 8, 5, 0),
                    mk(),
                )?),
            ),
            (
                "sinkhorn+simple_sort+local_heads",
                Box::new(SinkhornSelfAttention::new(
                    causal_sinkhorn(dim, n, true),
                    mk(),
                )?),
            ),
        ]
    };
    for (name, m) in cases {
        assert_causal(|x| m.forward(x, None), b, n, dim).map_err(|e| e.context(name))?;
    }

    // Infini-attention across segments: memory only flows forward.
    let infini = InfiniAttention::new(dim, 4, 8, true, true, vb().1)?;
    assert_causal(|x| Ok(infini.forward_segments(x, 5, None)?.0), b, n, dim)
        .map_err(|e| e.context("infini segments"))?;

    // Perceiver AR: queries after a fixed prefix.
    let prefix = randn(&mut Rng::new(3), &[b, 10, dim])?;
    let par = CausalPrefixAttention::new(dim, 4, 32, Some(32), vb().1)?;
    assert_causal(|x| par.forward(x, &prefix, None), b, n, dim)
        .map_err(|e| e.context("perceiver_ar"))?;
    Ok(())
}

fn causal_sinkhorn(dim: usize, n: usize, simple: bool) -> SinkhornConfig {
    let mut cfg = SinkhornConfig::new(dim, 4, 8, 4, n);
    cfg.causal = true;
    cfg.n_top_buckets = 2;
    cfg.use_simple_sort_net = simple;
    cfg.n_local_attn_heads = usize::from(simple);
    cfg
}

fn mla_config(dim: usize) -> AttentionConfig {
    AttentionConfig::new(dim, 4, 8)
        .rotary(true)
        .latent_q(16)
        .latent_kv(12)
        .latent_rope_subheads(1)
}

#[test]
fn all_modules_preserve_shape() -> Result<()> {
    let (b, n, dim) = (2, 50, 32);
    let x = randn(&mut Rng::new(3), &[b, n, dim])?;
    let mask = padding_mask(b, n, 40)?;
    let mk = || vb().1;
    let with_mask: Vec<(&str, Box<dyn SelfAttention>)> = vec![
        (
            "mha",
            Box::new(Attention::new(AttentionConfig::new(dim, 4, 8), mk())?),
        ),
        (
            "memory_efficient",
            Box::new(MemoryEfficientAttention::new(
                dim,
                4,
                8,
                false,
                16,
                16,
                mk(),
            )?),
        ),
        (
            "linear",
            Box::new(LinearAttention::new(dim, 4, 8, false, mk())?),
        ),
        (
            "performer",
            Box::new(PerformerAttention::new(dim, 4, 8, None, false, mk())?),
        ),
        (
            "local",
            Box::new(LocalMHA::new(
                dim,
                4,
                8,
                LocalAttentionConfig::new(16, false),
                false,
                mk(),
            )?),
        ),
        (
            "fastformer",
            Box::new(Fastformer::new(dim, 4, 8, true, mk())?),
        ),
        (
            "memory_compressed",
            Box::new(MemoryCompressedAttention::new(dim, 4, false, 3, mk())?),
        ),
        (
            "rela",
            Box::new(ReLA::new(dim, 4, 8, false, 2, true, mk())?),
        ),
    ];
    for (name, m) in &with_mask {
        assert_eq!(m.forward(&x, Some(&mask))?.dims(), &[b, n, dim], "{name}");
    }
    let no_mask: Vec<(&str, Box<dyn SelfAttention>)> = vec![
        (
            "linformer",
            Box::new(LinformerAttention::new(dim, 64, 16, 4, 8, false, mk())?),
        ),
        (
            "nystrom",
            Box::new(NystromAttention::new(dim, 4, 8, 8, 6, true, 33, mk())?),
        ),
    ];
    for (name, m) in &no_mask {
        let y = m.forward(&x, None)?;
        assert_eq!(y.dims(), &[b, n, dim], "{name}");
        let finite = y
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .all(|v| v.is_finite());
        assert!(finite, "{name} produced non-finite values");
    }
    Ok(())
}

#[test]
fn linformer_rejects_too_long_sequences() -> Result<()> {
    let attn = LinformerAttention::new(32, 16, 8, 4, 8, true, vb().1)?;
    let x = randn(&mut Rng::new(1), &[1, 17, 32])?;
    assert!(attn.forward(&x, None).is_err());
    Ok(())
}

/// Changing the content of masked-out tokens must not change the outputs at kept positions.
#[test]
fn masked_tokens_do_not_affect_kept_positions() -> Result<()> {
    let (b, n, dim, keep) = (2, 30, 32, 24); // last 6 tokens masked: two whole blocks for cf = 3
    let mut rng = Rng::new(11);
    let x = randn(&mut rng, &[b, n, dim])?;
    let noise = randn(&mut rng, &[b, n - keep, dim])?;
    let x2 = Tensor::cat(&[&x.narrow(1, 0, keep)?, &noise], 1)?;
    let mask = padding_mask(b, n, keep)?;
    let mk = || vb().1;
    let cases: Vec<(&str, Box<dyn SelfAttention>)> = vec![
        (
            "mha",
            Box::new(Attention::new(
                AttentionConfig::new(dim, 4, 8).num_mem_kv(2),
                mk(),
            )?),
        ),
        (
            "memory_efficient",
            Box::new(MemoryEfficientAttention::new(dim, 4, 8, false, 8, 8, mk())?),
        ),
        (
            "linear",
            Box::new(LinearAttention::new(dim, 4, 8, false, mk())?),
        ),
        (
            "local",
            Box::new(LocalMHA::new(
                dim,
                4,
                8,
                LocalAttentionConfig::new(8, false),
                true,
                mk(),
            )?),
        ),
        (
            "nystrom",
            Box::new(NystromAttention::new(dim, 4, 8, 6, 6, false, 33, mk())?),
        ),
        (
            "fastformer",
            Box::new(Fastformer::new(dim, 4, 8, false, mk())?),
        ),
        (
            "memory_compressed",
            Box::new(MemoryCompressedAttention::new(dim, 4, false, 3, mk())?),
        ),
        (
            "rela",
            Box::new(ReLA::new(dim, 4, 8, false, 2, false, mk())?),
        ),
        (
            "gau",
            Box::new(Gau::new(
                dim,
                16,
                2.0,
                true,
                false,
                false,
                FlashNorm::LayerNorm,
                mk(),
            )?),
        ),
        (
            "flash",
            Box::new(Flash::new(FlashConfig::new(dim, 8, 16), mk())?),
        ),
        (
            "long_short",
            Box::new(LongShortAttention::new(dim, 4, 8, false, 8, 4, 2, mk())?),
        ),
        (
            "h_transformer",
            Box::new(HAttention1D::new(dim, 4, 8, 4, true, mk())?),
        ),
        (
            "agent",
            Box::new(AgentSelfAttention::new(dim, 5, 4, 8, true, true, mk())?),
        ),
        (
            "taylor",
            Box::new(TaylorSeriesLinearAttn::new(
                TaylorConfig::new(dim, 4, 4),
                mk(),
            )?),
        ),
        ("mha+mla", Box::new(Attention::new(mla_config(dim), mk())?)),
        (
            "perceiver",
            Box::new(PerceiverAttention::new(dim, None, 4, 8, false, true, mk())?),
        ),
    ];
    for (name, m) in cases {
        let y1 = m.forward(&x, Some(&mask))?.narrow(1, 0, keep)?;
        let y2 = m.forward(&x2, Some(&mask))?.narrow(1, 0, keep)?;
        let diff = max_abs_diff(&y1, &y2)?;
        assert!(
            diff < 1e-5,
            "{name}: masked tokens changed kept outputs by {diff}"
        );
    }
    Ok(())
}

#[test]
fn axial_attention_shapes() -> Result<()> {
    let mut rng = Rng::new(5);
    for (shape, dims, dim_index) in [
        (vec![2, 5, 6, 32], 2, -1isize),
        (vec![2, 32, 5, 6], 2, 1),
        (vec![1, 3, 4, 5, 32], 3, -1),
    ] {
        for sum in [true, false] {
            let attn = AxialAttention::new(32, dims, 4, None, dim_index, sum, vb().1)?;
            let x = randn(&mut rng, &shape)?;
            assert_eq!(attn.forward(&x)?.dims(), shape.as_slice());
        }
    }
    Ok(())
}

/// ISAB and bidirectional cross-attention: masked tokens must not affect kept outputs.
#[test]
fn set_and_bidirectional_masks_hide_tokens() -> Result<()> {
    let (b, n, dim, keep) = (2, 20, 32, 15);
    let mut rng = Rng::new(21);
    let x = randn(&mut rng, &[b, n, dim])?;
    let x2 = Tensor::cat(
        &[
            &x.narrow(1, 0, keep)?,
            &randn(&mut rng, &[b, n - keep, dim])?,
        ],
        1,
    )?;
    let mask = padding_mask(b, n, keep)?;

    for inverted in [false, true] {
        let isab = Isab::new(dim, 4, Some(5), true, inverted, vb().1)?;
        let (y1, l1) = isab.forward(&x, None, Some(&mask))?;
        let (y2, l2) = isab.forward(&x2, None, Some(&mask))?;
        assert!(
            max_abs_diff(&l1, &l2)? < 1e-5,
            "isab latents (inverted={inverted})"
        );
        assert!(max_abs_diff(&y1.narrow(1, 0, keep)?, &y2.narrow(1, 0, keep)?)? < 1e-5);
    }

    // Masked context tokens must not affect the sequence's output.
    let ctx = randn(&mut rng, &[b, n, dim])?;
    let ctx2 = Tensor::cat(
        &[
            &ctx.narrow(1, 0, keep)?,
            &randn(&mut rng, &[b, n - keep, dim])?,
        ],
        1,
    )?;
    let seq = randn(&mut rng, &[b, 9, dim])?;
    let bca = BidirectionalCrossAttention::new(dim, 4, 8, None, false, true, vb().1)?;
    let (o1, _) = bca.forward(&seq, &ctx, None, Some(&mask))?;
    let (o2, _) = bca.forward(&seq, &ctx2, None, Some(&mask))?;
    assert!(
        max_abs_diff(&o1, &o2)? < 1e-5,
        "bidirectional: masked context leaked"
    );
    Ok(())
}

#[test]
fn segformer_and_timesformer_shapes() -> Result<()> {
    let mut rng = Rng::new(8);
    let esa = EfficientSelfAttention::new(32, 4, 4, vb().1)?;
    let img = randn(&mut rng, &[1, 32, 9, 12])?;
    assert_eq!(esa.forward(&img)?.dims(), &[1, 32, 9, 12]);

    let ts = DividedSpaceTimeAttention::new(32, 4, 8, vb().1)?;
    let video = randn(&mut rng, &[2, 1 + 4 * 6, 32])?;
    for axis in [DividedAxis::Time, DividedAxis::Space] {
        assert_eq!(ts.forward(&video, 4, axis)?.dims(), &[2, 25, 32]);
    }
    assert!(
        ts.forward(&video, 5, DividedAxis::Time).is_err(),
        "bad frame count must error"
    );
    Ok(())
}

fn causal_flash(dim: usize) -> FlashConfig {
    let mut cfg = FlashConfig::new(dim, 8, 16);
    cfg.causal = true;
    cfg.rotary_dim = Some(16);
    cfg.shift_tokens = true;
    cfg
}

fn causal_taylor(dim: usize) -> TaylorConfig {
    let mut cfg = TaylorConfig::new(dim, 4, 4);
    cfg.causal = true;
    cfg.rotary_emb = true;
    cfg
}

/// Causal Taylor attention (not covered by parity: PyTorch needs a CUDA kernel) must equal the
/// non-causal module, with the same weights, run on each prefix.
#[test]
fn causal_taylor_matches_noncausal_on_prefixes() -> Result<()> {
    let (b, n, dim) = (2, 12, 32);
    let (_vm, vb) = vb();
    let causal = TaylorSeriesLinearAttn::new(causal_taylor(dim), vb.clone())?;
    let mut nc_cfg = causal_taylor(dim);
    nc_cfg.causal = false;
    let noncausal = TaylorSeriesLinearAttn::new(nc_cfg, vb)?; // same VarMap => same weights
    let x = randn(&mut Rng::new(31), &[b, n, dim])?;
    let full = causal.forward(&x, None)?;
    for t in [0, 4, n - 1] {
        let prefix = noncausal
            .forward(&x.narrow(1, 0, t + 1)?, None)?
            .narrow(1, t, 1)?;
        let diff = max_abs_diff(&full.narrow(1, t, 1)?, &prefix)?;
        assert!(diff < 1e-5, "position {t}: {diff}");
    }
    Ok(())
}

/// Masked context tokens (Perceiver cross-attention) and masked prefix tokens (Perceiver AR) must not
/// change any output.
#[test]
fn perceiver_context_masks_hide_tokens() -> Result<()> {
    let (b, n, j, keep, dim, ctx_dim) = (2, 6, 20, 14, 32, 24);
    let mut rng = Rng::new(17);
    let x = randn(&mut rng, &[b, n, dim])?;
    let mask = padding_mask(b, j, keep)?;
    let replace_tail = |t: &Tensor, rng: &mut Rng| -> Result<Tensor> {
        let d = t.dim(2)?;
        let noise = randn(rng, &[b, j - keep, d])?;
        Tensor::cat(&[&t.narrow(1, 0, keep)?, &noise], 1)
    };

    for (qckv, inverted) in [(false, false), (false, true), (true, false), (true, true)] {
        let cd = if qckv { dim } else { ctx_dim };
        let attn = PerceiverAttention::new(dim, Some(cd), 2, 16, qckv, true, vb().1)?;
        let ctx = randn(&mut rng, &[b, j, cd])?;
        let ctx2 = replace_tail(&ctx, &mut rng)?;
        let y1 = attn.forward_with_context(&x, Some(&ctx), Some(&mask), inverted)?;
        let y2 = attn.forward_with_context(&x, Some(&ctx2), Some(&mask), inverted)?;
        let diff = max_abs_diff(&y1, &y2)?;
        assert!(
            diff < 1e-5,
            "perceiver qckv={qckv} inverted={inverted}: {diff}"
        );
    }

    let par = CausalPrefixAttention::new(dim, 2, 64, Some(32), vb().1)?;
    let prefix = randn(&mut rng, &[b, j, dim])?;
    let prefix2 = replace_tail(&prefix, &mut rng)?;
    let y1 = par.forward(&x, &prefix, Some(&mask))?;
    let y2 = par.forward(&x, &prefix2, Some(&mask))?;
    let diff = max_abs_diff(&y1, &y2)?;
    assert!(
        diff < 1e-5,
        "perceiver_ar: masked prefix changed outputs by {diff}"
    );
    Ok(())
}

/// Running Infini-attention in two calls, passing the memory along, must equal one call.
#[test]
fn infini_memory_carries_across_calls() -> Result<()> {
    let (b, n, dim, seg) = (2, 20, 32, 4);
    let (mut vm, vb) = vb();
    let attn = InfiniAttention::new(dim, 4, 8, true, true, vb)?;
    // Spread the head gates so the memory actually contributes.
    let gates = Tensor::new(&[-2f32, -0.5, 0.5, 2.0], &DEV)?;
    vm.set_one("fastweight_mem.head_gates", gates)?;
    let x = randn(&mut Rng::new(23), &[b, n, dim])?;

    let (full, full_mem) = attn.forward_segments(&x, seg, None)?;
    let (first, mem) = attn.forward_segments(&x.narrow(1, 0, 12)?, seg, None)?;
    let (rest, rest_mem) = attn.forward_segments(&x.narrow(1, 12, n - 12)?, seg, mem.as_ref())?;
    let split = Tensor::cat(&[&first, &rest], 1)?;
    assert!(max_abs_diff(&full, &split)? < 1e-5);
    let (a, c) = (full_mem.unwrap(), rest_mem.unwrap());
    assert!(max_abs_diff(&a.kv, &c.kv)? < 1e-4);
    assert!(max_abs_diff(&a.norm, &c.norm)? < 1e-4);

    // The memory must matter: without it the later segments change.
    let (no_mem, _) = attn.forward_segments(&x.narrow(1, 12, n - 12)?, seg, None)?;
    assert!(max_abs_diff(&rest.narrow(1, 0, seg)?, &no_mem.narrow(1, 0, seg)?)? > 1e-3);
    Ok(())
}

/// Block-recurrent attention run in two calls, passing the XL memory and states along, must equal
/// one call (the split falls on a block boundary).
#[test]
fn block_recurrent_state_carries_across_calls() -> Result<()> {
    let (b, n, dim, w) = (2, 20, 32, 4);
    let attn = BlockRecurrentAttention::new(BlockRecurrentConfig::new(dim, 4, 8, w, 3), vb().1)?;
    let x = randn(&mut Rng::new(29), &[b, n, dim])?;
    let (full, full_mem, full_states) = attn.forward_blocks(&x, None, None)?;
    let (first, mem, states) = attn.forward_blocks(&x.narrow(1, 0, 8)?, None, None)?;
    let (rest, rest_mem, rest_states) =
        attn.forward_blocks(&x.narrow(1, 8, n - 8)?, mem.as_ref(), states.as_ref())?;
    assert!(max_abs_diff(&full, &Tensor::cat(&[&first, &rest], 1)?)? < 1e-5);
    assert!(max_abs_diff(&full_mem.unwrap(), &rest_mem.unwrap())? < 1e-5);
    assert!(max_abs_diff(&full_states.unwrap(), &rest_states.unwrap())? < 1e-4);
    // Without the carried state the continuation differs.
    let (cold, _, _) = attn.forward_blocks(&x.narrow(1, 8, n - 8)?, None, None)?;
    assert!(max_abs_diff(&rest, &cold)? > 1e-3);
    Ok(())
}

/// A random rotation matrix (Gram-Schmidt on random vectors), `(3, 3)` with det +1.
fn random_rotation(rng: &mut Rng) -> Result<Vec<f32>> {
    let v: Vec<f32> = rng.normal_tensor(1, 6, &DEV)?.flatten_all()?.to_vec1()?;
    let norm = |a: [f32; 3]| {
        let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        [a[0] / l, a[1] / l, a[2] / l]
    };
    let a = norm([v[0], v[1], v[2]]);
    let d = a[0] * v[3] + a[1] * v[4] + a[2] * v[5];
    let b = norm([v[3] - d * a[0], v[4] - d * a[1], v[5] - d * a[2]]);
    let c = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    Ok([a, b, c].concat())
}

/// IPA is invariant to a global rigid motion of all frames: `R_i -> R_i G`, `t_i -> t_i G + g`.
#[test]
fn ipa_is_invariant_to_global_rigid_motions() -> Result<()> {
    let (b, n, dim) = (2, 7, 32);
    let mut cfg = IpaConfig::new(dim);
    cfg.heads = 4;
    let attn = InvariantPointAttention::new(cfg, vb().1)?;
    let mut rng = Rng::new(41);
    let single = randn(&mut rng, &[b, n, dim])?;
    let pair = randn(&mut rng, &[b, n, n, dim])?;
    let mut rots = Vec::new();
    for _ in 0..b * n {
        rots.extend(random_rotation(&mut rng)?);
    }
    let rots = Tensor::from_vec(rots, (b, n, 3, 3), &DEV)?;
    let trans = (randn(&mut rng, &[b, n, 3])? * 3.0)?;
    let mask = padding_mask(b, n, 5)?;
    let out = attn.forward(&single, Some(&pair), &rots, &trans, Some(&mask))?;

    let g = Tensor::from_vec(random_rotation(&mut rng)?, (3, 3), &DEV)?;
    let shift = Tensor::new(&[[[5f32, -2.0, 7.0]]], &DEV)?;
    let rots2 = rots.broadcast_matmul(&g)?;
    let trans2 = trans.broadcast_matmul(&g)?.broadcast_add(&shift)?;
    let out2 = attn.forward(&single, Some(&pair), &rots2, &trans2, Some(&mask))?;
    let diff = max_abs_diff(&out, &out2)?;
    assert!(
        diff < 1e-3,
        "IPA changed under a global rigid motion by {diff}"
    );
    // ...but not to moving one residue's frame.
    let one = Tensor::cat(
        &[
            &trans.narrow(1, 0, 1)?.affine(1.0, 4.0)?,
            &trans.narrow(1, 1, n - 1)?,
        ],
        1,
    )?;
    let out3 = attn.forward(&single, Some(&pair), &rots, &one, Some(&mask))?;
    assert!(max_abs_diff(&out, &out3)? > 1e-3);
    Ok(())
}

/// The quaternion helpers used by the IPA transformer: unit quaternions map to rotation matrices
/// (orthonormal, det +1), the product composes rotations (`R(a ⊗ b) = R(a) R(b)`), and the product
/// is standardised to a non-negative real part.
#[test]
fn quaternion_helpers_compose_rotations() -> Result<()> {
    use attention_rs::ipa::{quaternion_multiply, quaternion_to_matrix};
    let mut rng = Rng::new(43);
    let unit = |t: Tensor| -> Result<Tensor> { t.broadcast_div(&t.sqr()?.sum_keepdim(1)?.sqrt()?) };
    let a = unit(randn(&mut rng, &[16, 4])?)?;
    let b = unit(randn(&mut rng, &[16, 4])?)?;
    let (ra, rb) = (quaternion_to_matrix(&a)?, quaternion_to_matrix(&b)?);
    let eye = Tensor::eye(3, DType::F32, &DEV)?
        .unsqueeze(0)?
        .broadcast_as((16, 3, 3))?;
    assert!(
        max_abs_diff(&ra.matmul(&ra.t()?)?, &eye)? < 1e-5,
        "not orthonormal"
    );
    // det via the scalar triple product of the rows
    let rows: Vec<Vec<Vec<f32>>> = ra.to_vec3()?;
    for m in rows {
        let (r0, r1, r2) = (&m[0], &m[1], &m[2]);
        let det = r0[0] * (r1[1] * r2[2] - r1[2] * r2[1]) - r0[1] * (r1[0] * r2[2] - r1[2] * r2[0])
            + r0[2] * (r1[0] * r2[1] - r1[1] * r2[0]);
        assert!((det - 1.0).abs() < 1e-4, "det {det}");
    }
    let ab = quaternion_multiply(&a, &b)?;
    assert!(
        max_abs_diff(&quaternion_to_matrix(&ab)?, &ra.matmul(&rb)?)? < 1e-5,
        "product does not compose"
    );
    let min_real: f32 = ab.narrow(1, 0, 1)?.flatten_all()?.min(0)?.to_scalar()?;
    assert!(min_real >= 0.0, "product not standardised");
    Ok(())
}
