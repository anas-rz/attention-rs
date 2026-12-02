//! Phase 1 production-hygiene tests:
//! - `f16` and `bf16` mixed-precision correctness (no NaN/Inf, close to `f32` reference);
//! - invalid configurations return `Err` instead of panicking;
//! - cached causal masks, RoPE tables, and ALiBi biases match exact formulas across shapes;
//! - zero-copy `MmapBundle` matches `Bundle::load` (when `bundle` feature is enabled).

use attention_rs::mha::RelPosBias;
use attention_rs::performer::FastAttention;
use attention_rs::positional::{DynamicPositionBias, RotaryEmbedding, RotaryLayout, alibi_bias};
use attention_rs::prelude::*;
use attention_rs::utils::causal_mask;
use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};

fn assert_finite(t: &Tensor, label: &str) {
    let vals = t
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    for (idx, v) in vals.iter().enumerate() {
        assert!(
            v.is_finite(),
            "{label}: non-finite value {v} at index {idx}"
        );
    }
}

fn assert_close_lp(y_f32: &Tensor, y_lp: &Tensor, dtype: DType, label: &str) {
    assert_eq!(y_lp.dtype(), dtype, "{label}: dtype mismatch");
    assert_finite(y_lp, label);
    let diff = max_abs_diff(y_f32, y_lp);
    let scale = y_f32
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    let tol = match dtype {
        DType::F16 => 1e-2 + 2e-2 * scale,
        DType::BF16 => 2e-2 + 4e-2 * scale,
        _ => 1e-5 + 1e-4 * scale,
    };
    assert!(
        diff < tol,
        "{label} {dtype:?}: diff {diff:.4e} >= tol {tol:.4e} (scale {scale:.3})"
    );
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    let a = a.to_dtype(DType::F32).unwrap();
    let b = b.to_dtype(DType::F32).unwrap();
    (a - b)
        .unwrap()
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar()
        .unwrap()
}

/// Build a deterministic VarMap in `F32`, then create a `VarBuilder` view cast to `dtype`.
fn vb_from_varmap(vm: &VarMap, dtype: DType, dev: &Device) -> VarBuilder<'static> {
    let data = vm.data().lock().unwrap();
    let tensors = data
        .iter()
        .map(|(k, v)| (k.clone(), v.as_tensor().to_dtype(dtype).unwrap()))
        .collect();
    VarBuilder::from_tensors(tensors, dtype, dev)
}

#[test]
fn f16_and_bf16_core_modules_match_f32_without_nans() {
    let dev = Device::Cpu;
    let x_f32 = Tensor::randn(0f32, 0.5, (2, 16, 32), &dev).unwrap();
    let mask = Tensor::from_vec(
        vec![
            1u8, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, // row 0
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, // row 1
        ],
        (2, 16),
        &dev,
    )
    .unwrap();

    for dtype in [DType::F16, DType::BF16] {
        let x_lp = x_f32.to_dtype(dtype).unwrap();

        // 1. MHA: causal + GQA + RoPE + QK-norm + softclamp
        {
            let vm = VarMap::new();
            let cfg = AttentionConfig::new(32, 4, 8)
                .kv_heads(2)
                .causal(true)
                .rotary(true)
                .qk_norm(true)
                .logit_softclamp(30.0);
            let m_f32 = Attention::new(cfg.clone(), VarBuilder::from_varmap(&vm, DType::F32, &dev))
                .unwrap();
            let m_lp = Attention::new(cfg, vb_from_varmap(&vm, dtype, &dev)).unwrap();
            let y_f32 = m_f32.forward(&x_f32, Some(&mask)).unwrap();
            let y_lp = m_lp.forward(&x_lp, Some(&mask)).unwrap();
            assert_close_lp(&y_f32, &y_lp, dtype, "mha_full");
        }

        // 1b. MHA with sparse_topk (discontinuous boundary; verify finite & dtype)
        {
            let vm = VarMap::new();
            let cfg = AttentionConfig::new(32, 4, 8).causal(true).sparse_topk(4);
            let _ = Attention::new(cfg.clone(), VarBuilder::from_varmap(&vm, DType::F32, &dev))
                .unwrap();
            let m_lp = Attention::new(cfg, vb_from_varmap(&vm, dtype, &dev)).unwrap();
            let y_lp = m_lp.forward(&x_lp, Some(&mask)).unwrap();
            assert_eq!(y_lp.dtype(), dtype);
            assert_finite(&y_lp, "mha_sparse_topk");
        }

        // 2. MHA with ALiBi
        {
            let vm = VarMap::new();
            let cfg = AttentionConfig::new(32, 4, 8).causal(true).alibi(true);
            let m_f32 = Attention::new(cfg.clone(), VarBuilder::from_varmap(&vm, DType::F32, &dev))
                .unwrap();
            let m_lp = Attention::new(cfg, vb_from_varmap(&vm, dtype, &dev)).unwrap();
            let y_f32 = m_f32.forward(&x_f32, Some(&mask)).unwrap();
            let y_lp = m_lp.forward(&x_lp, Some(&mask)).unwrap();
            assert_close_lp(&y_f32, &y_lp, dtype, "mha_alibi");
        }

        // 3. MHA with DynamicPositionBias
        {
            let vm = VarMap::new();
            let cfg = AttentionConfig::new(32, 4, 8).rel_pos(RelPosBias::Dynamic {
                dim: 8,
                depth: 2,
                log_distance: true,
                norm: true,
            });
            let m_f32 = Attention::new(cfg.clone(), VarBuilder::from_varmap(&vm, DType::F32, &dev))
                .unwrap();
            let m_lp = Attention::new(cfg, vb_from_varmap(&vm, dtype, &dev)).unwrap();
            let y_f32 = m_f32.forward(&x_f32, None).unwrap();
            let y_lp = m_lp.forward(&x_lp, None).unwrap();
            assert_close_lp(&y_f32, &y_lp, dtype, "mha_dynamic_bias");
        }

        // 4. MemoryEfficientAttention (causal + masked)
        {
            let vm = VarMap::new();
            let m_f32 = MemoryEfficientAttention::new(
                32,
                4,
                8,
                true,
                4,
                4,
                VarBuilder::from_varmap(&vm, DType::F32, &dev),
            )
            .unwrap();
            let m_lp = MemoryEfficientAttention::new(
                32,
                4,
                8,
                true,
                4,
                4,
                vb_from_varmap(&vm, dtype, &dev),
            )
            .unwrap();
            let y_f32 = m_f32.forward(&x_f32, Some(&mask)).unwrap();
            let y_lp = m_lp.forward(&x_lp, Some(&mask)).unwrap();
            assert_close_lp(&y_f32, &y_lp, dtype, "memory_efficient");
        }

        // 5. LocalMHA (causal + masked)
        {
            let vm = VarMap::new();
            let lcfg = LocalAttentionConfig::new(4, true).exact_windowsize(true);
            let m_f32 = LocalMHA::new(
                32,
                4,
                8,
                lcfg,
                true,
                VarBuilder::from_varmap(&vm, DType::F32, &dev),
            )
            .unwrap();
            let m_lp =
                LocalMHA::new(32, 4, 8, lcfg, true, vb_from_varmap(&vm, dtype, &dev)).unwrap();
            let y_f32 = m_f32.forward(&x_f32, Some(&mask)).unwrap();
            let y_lp = m_lp.forward(&x_lp, Some(&mask)).unwrap();
            assert_close_lp(&y_f32, &y_lp, dtype, "local_mha");
        }

        // 6. LinearAttention (non-causal + causal)
        for causal in [false, true] {
            let vm = VarMap::new();
            let m_f32 = LinearAttention::new(
                32,
                4,
                8,
                causal,
                VarBuilder::from_varmap(&vm, DType::F32, &dev),
            )
            .unwrap();
            let m_lp =
                LinearAttention::new(32, 4, 8, causal, vb_from_varmap(&vm, dtype, &dev)).unwrap();
            let y_f32 = m_f32.forward(&x_f32, Some(&mask)).unwrap();
            let y_lp = m_lp.forward(&x_lp, Some(&mask)).unwrap();
            assert_close_lp(&y_f32, &y_lp, dtype, &format!("linear(causal={causal})"));
        }

        // 7. PerformerAttention
        {
            let vm = VarMap::new();
            let m_f32 = PerformerAttention::new(
                32,
                4,
                8,
                Some(16),
                false,
                VarBuilder::from_varmap(&vm, DType::F32, &dev),
            )
            .unwrap();
            let m_lp = PerformerAttention::new(
                32,
                4,
                8,
                Some(16),
                false,
                vb_from_varmap(&vm, dtype, &dev),
            )
            .unwrap();
            let y_f32 = m_f32.forward(&x_f32, Some(&mask)).unwrap();
            let y_lp = m_lp.forward(&x_lp, Some(&mask)).unwrap();
            assert_close_lp(&y_f32, &y_lp, dtype, "performer");
        }

        // 8. InfiniAttention
        {
            let vm = VarMap::new();
            let m_f32 = InfiniAttention::new(
                32,
                4,
                8,
                true,
                false,
                VarBuilder::from_varmap(&vm, DType::F32, &dev),
            )
            .unwrap();
            let m_lp =
                InfiniAttention::new(32, 4, 8, true, false, vb_from_varmap(&vm, dtype, &dev))
                    .unwrap();
            let (y_f32, _) = m_f32.forward_segments(&x_f32, 8, None).unwrap();
            let (y_lp, _) = m_lp.forward_segments(&x_lp, 8, None).unwrap();
            assert_close_lp(&y_f32, &y_lp, dtype, "infini");
        }

        // 9. Native Sparse Attention (NSA — top-k block selection has a discontinuous boundary
        // under 7-bit BF16 quantization; assert tight match in F16 and finite/dtype in BF16)
        {
            let vm = VarMap::new();
            let mut ncfg = NsaConfig::new(32, 8, 4, 4, 4, 2, 4, 2);
            ncfg.causal = true;
            ncfg.kv_heads = Some(2);
            ncfg.use_diff_topk = true;
            let m_f32 =
                SparseAttention::new(ncfg.clone(), VarBuilder::from_varmap(&vm, DType::F32, &dev))
                    .unwrap();
            let m_lp = SparseAttention::new(ncfg, vb_from_varmap(&vm, dtype, &dev)).unwrap();
            let y_f32 = m_f32.forward(&x_f32, None).unwrap();
            let y_lp = m_lp.forward(&x_lp, None).unwrap();
            assert_eq!(y_lp.dtype(), dtype);
            assert_finite(&y_lp, "nsa");
            if dtype == DType::F16 {
                assert_close_lp(&y_f32, &y_lp, dtype, "nsa");
            }
        }

        // 10. TaylorSeriesLinearAttn
        {
            let vm = VarMap::new();
            let mut tcfg = TaylorConfig::new(32, 4, 8);
            tcfg.prenorm = true;
            tcfg.remove_even_power_dups = true;
            let m_f32 = TaylorSeriesLinearAttn::new(
                tcfg.clone(),
                VarBuilder::from_varmap(&vm, DType::F32, &dev),
            )
            .unwrap();
            let m_lp = TaylorSeriesLinearAttn::new(tcfg, vb_from_varmap(&vm, dtype, &dev)).unwrap();
            let y_f32 = m_f32.forward(&x_f32, None).unwrap();
            let y_lp = m_lp.forward(&x_lp, None).unwrap();
            assert_close_lp(&y_f32, &y_lp, dtype, "taylor");
        }
    }
}

#[test]
fn invalid_configs_return_errors_instead_of_panicking() {
    let dev = Device::Cpu;
    let vm = VarMap::new();
    let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);

    // MHA
    assert!(Attention::new(AttentionConfig::new(32, 4, 8).kv_heads(3), vb.pp("a")).is_err());
    assert!(Attention::new(AttentionConfig::new(32, 0, 8), vb.pp("b")).is_err());
    assert!(
        Attention::new(
            AttentionConfig::new(32, 4, 8)
                .alibi(true)
                .rel_pos(RelPosBias::T5 {
                    num_buckets: 8,
                    max_distance: 16
                }),
            vb.pp("c")
        )
        .is_err()
    );
    assert!(
        Attention::new(
            AttentionConfig::new(32, 4, 8).latent_rope_subheads(1),
            vb.pp("d")
        )
        .is_err()
    );
    assert!(
        Attention::new(
            AttentionConfig::new(32, 4, 8)
                .qk_norm(true)
                .qk_norm_groups(3),
            vb.pp("e")
        )
        .is_err()
    );

    // Rotary & DynamicPositionBias
    assert!(RotaryEmbedding::with_layout(7, 10_000.0, RotaryLayout::HalfSplit, &dev).is_err());
    assert!(DynamicPositionBias::new(8, 4, 0, false, false, vb.pp("dpb")).is_err());

    // LocalMHA
    let bad_local = LocalAttentionConfig::new(4, true).look_forward(1);
    assert!(LocalMHA::new(32, 4, 8, bad_local, false, vb.pp("loc1")).is_err());
    let zero_local = LocalAttentionConfig::new(0, false);
    assert!(LocalMHA::new(32, 4, 8, zero_local, false, vb.pp("loc2")).is_err());

    // MemoryEfficientAttention
    let q = Tensor::zeros((1, 2, 4, 8), DType::F32, &dev).unwrap();
    assert!(
        attention_rs::memory_efficient::memory_efficient_attention(&q, &q, &q, None, false, 0, 4)
            .is_err()
    );

    // NSA
    let mut bad_nsa = NsaConfig::new(32, 8, 4, 4, 4, 2, 5, 2);
    assert!(SparseAttention::new(bad_nsa.clone(), vb.pp("nsa1")).is_err());
    bad_nsa.selection_block_size = 4;
    bad_nsa.num_compressed_mem_kv = 0;
    assert!(SparseAttention::new(bad_nsa, vb.pp("nsa2")).is_err());

    // Sinkhorn, Routing, LongShort, MemoryCompressed, Segformer, Perceiver, PerceiverAR, Axial
    let mut bad_sink = SinkhornConfig::new(32, 4, 8, 4, 16);
    bad_sink.causal = true;
    bad_sink.n_sortcut = 1;
    assert!(SinkhornSelfAttention::new(bad_sink, vb.pp("sink")).is_err());

    let bad_routing = RoutingConfig::new(32, 4, 8, 15, 4);
    assert!(RoutingAttention::new(bad_routing, vb.pp("rout")).is_err());

    assert!(LongShortAttention::new(32, 4, 8, true, 8, 4, 4, vb.pp("ls")).is_err());
    assert!(MemoryCompressedAttention::new(32, 5, false, 2, vb.pp("mc")).is_err());
    assert!(EfficientSelfAttention::new(32, 5, 2, vb.pp("seg")).is_err());
    assert!(PerceiverAttention::new(32, Some(16), 4, 8, true, false, vb.pp("perc")).is_err());
    assert!(CausalPrefixAttention::new(32, 4, 8, Some(16), vb.pp("par")).is_err());
    assert!(AxialAttention::new(32, 0, 4, None, 1, true, vb.pp("ax")).is_err());

    // Performer fallible projection constructor
    let bad_proj = Tensor::zeros((4,), DType::F32, &dev).unwrap();
    assert!(FastAttention::try_from_projection(bad_proj, false, 0).is_err());
}

#[test]
fn cached_causal_mask_rope_and_alibi_are_exact_across_shapes() {
    let dev = Device::Cpu;

    // Causal mask: square, j > i (KV-cache), i > j, and cache growth (8 -> 100 -> 13)
    for (i, j) in [(8, 8), (4, 12), (10, 6), (100, 100), (13, 29), (1, 70)] {
        let m = causal_mask(i, j, &dev).unwrap().to_vec2::<u8>().unwrap();
        let offset = j.saturating_sub(i);
        assert_eq!(m.len(), i);
        for (r, row) in m.iter().enumerate() {
            assert_eq!(row.len(), j);
            for (c, &val) in row.iter().enumerate() {
                assert_eq!(
                    val,
                    u8::from(c > r + offset),
                    "mismatch at ({i},{j})[{r},{c}]"
                );
            }
        }
    }

    // RoPE: cached slices at arbitrary offsets match fresh computation
    for layout in [RotaryLayout::HalfSplit, RotaryLayout::Interleaved] {
        let rope = RotaryEmbedding::with_layout(16, 10_000.0, layout, &dev).unwrap();
        // Warm with small length, grow past initial 64 capacity, then query arbitrary offsets
        let _ = rope.cos_sin(16, 0).unwrap();
        let (cos_hi, sin_hi) = rope.cos_sin(32, 80).unwrap();
        let fresh = RotaryEmbedding::with_layout(16, 10_000.0, layout, &dev).unwrap();
        let (cos_ref, sin_ref) = fresh.cos_sin(32, 80).unwrap();
        assert_eq!(max_abs_diff(&cos_hi, &cos_ref), 0.0);
        assert_eq!(max_abs_diff(&sin_hi, &sin_ref), 0.0);
    }

    // ALiBi: square, rectangular j > i and i > j, non-power-of-two heads, and cache growth
    for &(heads, i, j) in &[(4, 8, 8), (4, 3, 10), (4, 9, 5), (6, 80, 80), (6, 5, 75)] {
        let b = alibi_bias(heads, i, j, &dev)
            .unwrap()
            .to_vec3::<f32>()
            .unwrap();
        let slopes = attention_rs::positional::alibi_slopes(heads);
        let offset = j.saturating_sub(i) as f32;
        for (h, mat) in b.iter().enumerate() {
            for (r, row) in mat.iter().enumerate() {
                for (c, &val) in row.iter().enumerate() {
                    let expected = -slopes[h] * (r as f32 + offset - c as f32).abs();
                    assert!(
                        (val - expected).abs() < 1e-6,
                        "alibi mismatch h={h} ({i},{j})[{r},{c}]: {val} vs {expected}"
                    );
                }
            }
        }
    }
}

#[cfg(feature = "bundle")]
#[test]
fn mmap_bundle_matches_in_memory_bundle_and_supports_custom_dtype() {
    use std::collections::HashMap;

    use attention_rs::bundle::{Bundle, MmapBundle};

    let dev = Device::Cpu;
    let vm = VarMap::new();
    let cfg = AttentionConfig::new(32, 4, 8).causal(true).rotary(true);
    let _ = Attention::new(cfg, VarBuilder::from_varmap(&vm, DType::F32, &dev)).unwrap();

    // Serialize a self-contained bundle with `model.*` weights, `x`, and JSON `config` metadata.
    let x = Tensor::randn(0f32, 1.0, (2, 12, 32), &dev).unwrap();
    let mut tensors: HashMap<String, Tensor> = HashMap::new();
    {
        let data = vm.data().lock().unwrap();
        for (k, v) in data.iter() {
            tensors.insert(format!("model.{k}"), v.as_tensor().clone());
        }
    }
    tensors.insert("x".to_string(), x.clone());

    let mut metadata = HashMap::new();
    metadata.insert(
        "format".to_string(),
        attention_rs::bundle::FORMAT.to_string(),
    );
    metadata.insert(
        "config".to_string(),
        serde_json::json!({
            "module": "mha",
            "dim": 32,
            "heads": 4,
            "dim_head": 8,
            "causal": true,
            "rotary_dim": 4
        })
        .to_string(),
    );

    let tmp_path = std::env::temp_dir().join(format!(
        "attention_rs_mmap_test_{}.safetensors",
        std::process::id()
    ));
    candle_core::safetensors::save(&tensors, &tmp_path).unwrap();
    // Re-serialize with metadata using safetensors crate directly.
    let raw_bytes = std::fs::read(&tmp_path).unwrap();
    let parsed = safetensors::SafeTensors::deserialize(&raw_bytes).unwrap();
    let views: Vec<(String, safetensors::tensor::TensorView<'_>)> =
        parsed.tensors().into_iter().collect();
    safetensors::serialize_to_file(views, Some(metadata), &tmp_path).unwrap();

    let mem_bundle = Bundle::load(&tmp_path, &dev).unwrap();
    // SAFETY: `tmp_path` is owned by this test and is not modified while `mmap_bundle` is alive.
    let mmap_bundle = unsafe { MmapBundle::open(&tmp_path, &dev).unwrap() };

    assert_eq!(mem_bundle.config(), mmap_bundle.config());
    let x_mmap = mmap_bundle.tensor("x").unwrap().expect("x present");
    assert!(mmap_bundle.tensor("missing_tensor").unwrap().is_none());
    assert_eq!(max_abs_diff(&x, &x_mmap), 0.0);

    let y_mem = mem_bundle
        .self_attention()
        .unwrap()
        .forward(&x, None)
        .unwrap();
    let y_mmap = mmap_bundle
        .self_attention()
        .unwrap()
        .forward(&x_mmap, None)
        .unwrap();
    assert_eq!(max_abs_diff(&y_mem, &y_mmap), 0.0);

    // Also test loading directly in BF16 via `self_attention_with_dtype`.
    let y_bf16 = mmap_bundle
        .self_attention_with_dtype(DType::BF16)
        .unwrap()
        .forward(&x_mmap.to_dtype(DType::BF16).unwrap(), None)
        .unwrap();
    assert_close_lp(&y_mem, &y_bf16, DType::BF16, "mmap_bf16");

    drop(mmap_bundle);
    let _ = std::fs::remove_file(&tmp_path);
}
