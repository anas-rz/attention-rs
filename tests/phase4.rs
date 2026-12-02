//! Phase 4 frontier serving, frontier architectures & training-readiness tests:
//! - PagedAttention (`PagedKvPool`, `BlockTable`, COW prefix forking, `paged_attention`);
//! - Symmetric INT8 `QuantizedKvCache` + `Attention::forward_cached_quantized`;
//! - Differential Attention (`DifferentialAttention`: causality, masks, KV cache, F16/BF16);
//! - Gated DeltaNet & GLA (`GatedDeltaNet`: causality, masks, constant-memory cache, F16/BF16);
//! - MMDiT Joint Multimodal Attention (`MmDitAttention`: 2D RoPE, cross-modal coupling, masks);
//! - Attention dropout (`train` vs `eval`) and finite-difference autograd `backward()` verification.

use attention_rs::mha::{AttendOptions, attend};
use attention_rs::positional::alibi_bias;
use attention_rs::prelude::*;
use candle_core::{DType, Device, Tensor, Var};
use candle_nn::{VarBuilder, VarMap};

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

fn assert_finite(t: &Tensor, label: &str) {
    let vals = t
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    for (i, v) in vals.iter().enumerate() {
        assert!(v.is_finite(), "{label}: non-finite {v} at {i}");
    }
}

#[test]
fn paged_attention_and_prefix_sharing_match_standard() {
    let dev = Device::Cpu;
    let (h, kvh, d, block_size) = (4, 2, 8, 4);
    let mut pool = PagedKvPool::new(16, kvh, block_size, d, DType::F32, &dev).unwrap();
    assert_eq!(pool.free_block_count(), 16);

    // Sequence 0: 7 tokens (1 full block + 3/4 tail); appended in chunks 5 + 2
    let k0 = Tensor::randn(0f32, 0.5, (1, kvh, 7, d), &dev).unwrap();
    let v0 = Tensor::randn(0f32, 0.5, (1, kvh, 7, d), &dev).unwrap();
    let mut t0 = BlockTable::new();
    pool.append(
        &mut t0,
        &k0.narrow(2, 0, 5).unwrap(),
        &v0.narrow(2, 0, 5).unwrap(),
    )
    .unwrap();
    pool.append(
        &mut t0,
        &k0.narrow(2, 5, 2).unwrap(),
        &v0.narrow(2, 5, 2).unwrap(),
    )
    .unwrap();
    assert_eq!(t0.seq_len(), 7);
    assert_eq!(t0.blocks().len(), 2);

    // Sequence 1: 10 tokens (2 full blocks + 2/4 tail), then fork with COW prefix sharing!
    let k1_prefix = Tensor::randn(0f32, 0.5, (1, kvh, 10, d), &dev).unwrap();
    let v1_prefix = Tensor::randn(0f32, 0.5, (1, kvh, 10, d), &dev).unwrap();
    let mut t1 = BlockTable::new();
    pool.append(&mut t1, &k1_prefix, &v1_prefix).unwrap();
    let blocks_before_fork = pool.used_block_count();

    let mut t2 = pool.fork_sequence(&t1).unwrap();
    // Full blocks (0, 1) are shared zero-copy; only the partial tail block (index 2) is copied!
    assert_eq!(t1.blocks()[0], t2.blocks()[0]);
    assert_eq!(t1.blocks()[1], t2.blocks()[1]);
    assert_ne!(t1.blocks()[2], t2.blocks()[2]);
    assert_eq!(pool.used_block_count(), blocks_before_fork + 1);

    // Append divergent suffixes to t1 (3 tokens) and t2 (1 token)
    let k1_suf = Tensor::randn(0f32, 0.5, (1, kvh, 3, d), &dev).unwrap();
    let v1_suf = Tensor::randn(0f32, 0.5, (1, kvh, 3, d), &dev).unwrap();
    let k2_suf = Tensor::randn(0f32, 0.5, (1, kvh, 1, d), &dev).unwrap();
    let v2_suf = Tensor::randn(0f32, 0.5, (1, kvh, 1, d), &dev).unwrap();
    pool.append(&mut t1, &k1_suf, &v1_suf).unwrap();
    pool.append(&mut t2, &k2_suf, &v2_suf).unwrap();

    let k1_full = Tensor::cat(&[&k1_prefix, &k1_suf], 2).unwrap();
    let v1_full = Tensor::cat(&[&v1_prefix, &v1_suf], 2).unwrap();
    let k2_full = Tensor::cat(&[&k1_prefix, &k2_suf], 2).unwrap();
    let v2_full = Tensor::cat(&[&v1_prefix, &v2_suf], 2).unwrap();

    // Batched decode (q_len = 1) and chunked verification (q_len = 3)
    for q_len in [1usize, 3] {
        let q = Tensor::randn(0f32, 0.5, (3, h, q_len, d), &dev).unwrap();
        for layout in [KvRepeatLayout::Contiguous, KvRepeatLayout::Interleaved] {
            let opts = PagedAttentionOptions {
                causal: true,
                kv_repeat_layout: layout,
                logit_softclamp: Some(30.0),
                alibi: true,
                scale: None,
            };
            let paged_out = paged_attention(&q, &pool, &[&t0, &t1, &t2], &opts).unwrap();
            let refs = [(&k0, &v0), (&k1_full, &v1_full), (&k2_full, &v2_full)];
            for (s, &(ks, vs)) in refs.iter().enumerate() {
                let qs = q.narrow(0, s, 1).unwrap();
                let bias = alibi_bias(h, q_len, ks.dim(2).unwrap(), &dev).unwrap();
                let expected = attend(
                    &qs,
                    ks,
                    vs,
                    None,
                    Some(&bias),
                    &AttendOptions {
                        causal: true,
                        kv_repeat_layout: layout,
                        logit_softclamp: Some(30.0),
                        backend: AttentionBackend::Eager,
                        ..Default::default()
                    },
                )
                .unwrap();
                let got = paged_out.narrow(0, s, 1).unwrap();
                assert!(
                    max_abs_diff(&expected, &got) < 1e-5,
                    "paged_attention mismatch seq={s} q_len={q_len} layout={layout:?}"
                );
            }
        }
    }

    // Free all sequences -> zero leaked physical blocks!
    pool.free_sequence(&mut t0);
    pool.free_sequence(&mut t1);
    pool.free_sequence(&mut t2);
    assert_eq!(pool.free_block_count(), 16);
    assert_eq!(pool.used_block_count(), 0);
}

#[test]
fn quantized_int8_kv_cache_accuracy_and_bf16() {
    let dev = Device::Cpu;
    let vm = VarMap::new();
    let cfg = AttentionConfig::huggingface(32, 4, 8).kv_heads(2);
    let attn = Attention::new(cfg.clone(), VarBuilder::from_varmap(&vm, DType::F32, &dev)).unwrap();
    let x = Tensor::randn(0f32, 0.5, (2, 16, 32), &dev).unwrap();
    let expected = attn.forward(&x, None).unwrap();

    // Pre-allocated INT8 quantized KV cache: prefill 6, decode 1+1+4+4
    let mut qcache = QuantizedKvCache::new(32);
    let mut outs = Vec::new();
    let mut pos = 0;
    for sz in [6usize, 1, 1, 4, 4] {
        outs.push(
            attn.forward_cached_quantized(&x.narrow(1, pos, sz).unwrap(), None, &mut qcache)
                .unwrap(),
        );
        pos += sz;
    }
    let got = Tensor::cat(&outs, 1).unwrap();
    assert_eq!(qcache.seq_len(), 16);
    assert_finite(&got, "quantized_kv_f32");
    let diff = max_abs_diff(&expected, &got);
    assert!(
        diff < 3e-2,
        "INT8 quantized KV cache diff too large: {diff}"
    );

    // Reset + reuse + dynamic mode + overflow check
    qcache.reset();
    assert_eq!(qcache.seq_len(), 0);
    let mut tiny = QuantizedKvCache::new(4);
    assert!(attn.forward_cached_quantized(&x, None, &mut tiny).is_err());

    // BF16 quantized KV cache
    let tensors: std::collections::HashMap<String, Tensor> = vm
        .data()
        .lock()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.as_tensor().to_dtype(DType::BF16).unwrap()))
        .collect();
    let attn_bf16 =
        Attention::new(cfg, VarBuilder::from_tensors(tensors, DType::BF16, &dev)).unwrap();
    let x_bf16 = x.to_dtype(DType::BF16).unwrap();
    let mut qcache_bf16 = QuantizedKvCache::new(0);
    let o1 = attn_bf16
        .forward_cached_quantized(&x_bf16.narrow(1, 0, 10).unwrap(), None, &mut qcache_bf16)
        .unwrap();
    let o2 = attn_bf16
        .forward_cached_quantized(&x_bf16.narrow(1, 10, 6).unwrap(), None, &mut qcache_bf16)
        .unwrap();
    let got_bf16 = Tensor::cat(&[&o1, &o2], 1).unwrap();
    assert_eq!(got_bf16.dtype(), DType::BF16);
    assert_finite(&got_bf16, "quantized_kv_bf16");
    assert!(max_abs_diff(&expected, &got_bf16) < 6e-2);
}

#[test]
fn differential_attention_causality_mask_cache_and_mixed_precision() {
    let dev = Device::Cpu;
    let vm = VarMap::new();
    let cfg = DiffAttentionConfig::new(32, 4, 4)
        .kv_heads(2)
        .causal(true)
        .rotary(true)
        .layer_idx(3);
    let diff_attn =
        DifferentialAttention::new(cfg.clone(), VarBuilder::from_varmap(&vm, DType::F32, &dev))
            .unwrap();
    let x = Tensor::randn(0f32, 0.5, (2, 12, 32), &dev).unwrap();
    let y = diff_attn.forward(&x, None).unwrap();
    assert_eq!(y.dims(), &[2, 12, 32]);

    // 1. Strict causality: mutating tokens 6..12 causes 0.0 change in outputs 0..6
    let x_pert = Tensor::cat(
        &[
            &x.narrow(1, 0, 6).unwrap(),
            &(x.narrow(1, 6, 6).unwrap() * -3.0).unwrap(),
        ],
        1,
    )
    .unwrap();
    let y_pert = diff_attn.forward(&x_pert, None).unwrap();
    assert_eq!(
        max_abs_diff(
            &y.narrow(1, 0, 6).unwrap(),
            &y_pert.narrow(1, 0, 6).unwrap()
        ),
        0.0
    );

    // 2. Mask invariance: mutating masked tokens causes 0.0 change in kept positions
    let mask = Tensor::from_vec(
        vec![
            1u8, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, // row 0
            1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, // row 1
        ],
        (2, 12),
        &dev,
    )
    .unwrap();
    let y_m1 = diff_attn.forward(&x, Some(&mask)).unwrap();
    let x_m2 = Tensor::cat(
        &[
            &x.narrow(1, 0, 8).unwrap(),
            &(x.narrow(1, 8, 4).unwrap() + 5.0).unwrap(),
        ],
        1,
    )
    .unwrap();
    let y_m2 = diff_attn.forward(&x_m2, Some(&mask)).unwrap();
    assert_eq!(
        max_abs_diff(
            &y_m1.narrow(0, 0, 1).unwrap().narrow(1, 0, 8).unwrap(),
            &y_m2.narrow(0, 0, 1).unwrap().narrow(1, 0, 8).unwrap()
        ),
        0.0
    );

    // 3. CachedAttention (KvCache): prefill + decode matches full forward
    let mut cache = diff_attn.new_cache(16).unwrap();
    let mut parts = Vec::new();
    let mut pos = 0;
    for sz in [5usize, 1, 1, 3, 2] {
        parts.push(
            diff_attn
                .forward_cached(&x.narrow(1, pos, sz).unwrap(), None, &mut cache)
                .unwrap(),
        );
        pos += sz;
    }
    let y_cached = Tensor::cat(&parts, 1).unwrap();
    assert!(max_abs_diff(&y, &y_cached) < 1e-5);

    // 4. F16 mixed precision
    let tensors: std::collections::HashMap<String, Tensor> = vm
        .data()
        .lock()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.as_tensor().to_dtype(DType::F16).unwrap()))
        .collect();
    let diff_f16 =
        DifferentialAttention::new(cfg, VarBuilder::from_tensors(tensors, DType::F16, &dev))
            .unwrap();
    let y_f16 = diff_f16
        .forward(&x.to_dtype(DType::F16).unwrap(), None)
        .unwrap();
    assert_eq!(y_f16.dtype(), DType::F16);
    assert_finite(&y_f16, "diff_attn_f16");
    assert!(max_abs_diff(&y, &y_f16) < 2e-2);
}

#[test]
fn gated_deltanet_and_gla_causality_mask_cache_and_f16() {
    let dev = Device::Cpu;
    let x = Tensor::randn(0f32, 0.5, (2, 12, 32), &dev).unwrap();

    for (name, cfg) in [
        (
            "gated_deltanet",
            GatedDeltaConfig::new(32, 4, 8).dim_value(6),
        ),
        ("gla", GatedDeltaConfig::gla(32, 4, 8)),
    ] {
        let vm = VarMap::new();
        let layer = GatedDeltaNet::new(cfg.clone(), VarBuilder::from_varmap(&vm, DType::F32, &dev))
            .unwrap();
        let y = layer.forward(&x, None).unwrap();
        assert_eq!(y.dims(), &[2, 12, 32]);

        // 1. Strict causality
        let x_pert = Tensor::cat(
            &[
                &x.narrow(1, 0, 5).unwrap(),
                &(x.narrow(1, 5, 7).unwrap() * -2.0).unwrap(),
            ],
            1,
        )
        .unwrap();
        let y_pert = layer.forward(&x_pert, None).unwrap();
        assert_eq!(
            max_abs_diff(
                &y.narrow(1, 0, 5).unwrap(),
                &y_pert.narrow(1, 0, 5).unwrap()
            ),
            0.0,
            "{name} leaked future"
        );

        // 2. Mask invariance (changing masked tokens leaves kept positions untouched)
        let mask = Tensor::from_vec(
            vec![
                1u8, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, // row 0
                1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, // row 1
            ],
            (2, 12),
            &dev,
        )
        .unwrap();
        let mut x_mut = x.clone();
        // Perturb position 2 of row 0 (which is masked)
        let delta = Tensor::zeros((2, 12, 32), DType::F32, &dev).unwrap();
        let bump = Tensor::full(7.0f32, (1, 1, 32), &dev).unwrap();
        delta
            .narrow(0, 0, 1)
            .unwrap()
            .slice_set(&bump, 1, 2)
            .unwrap();
        x_mut = (&x_mut + &delta).unwrap();
        let ym1 = layer.forward(&x, Some(&mask)).unwrap();
        let ym2 = layer.forward(&x_mut, Some(&mask)).unwrap();
        assert!(
            max_abs_diff(&ym1, &ym2) < 1e-6,
            "{name} masked token affected output"
        );

        // 3. Constant-memory CachedAttention matches single-shot forward
        let mut cache = layer.new_cache(0).unwrap();
        let mut parts = Vec::new();
        let mut pos = 0;
        for sz in [4usize, 1, 1, 3, 1, 2] {
            parts.push(
                layer
                    .forward_cached(&x.narrow(1, pos, sz).unwrap(), None, &mut cache)
                    .unwrap(),
            );
            pos += sz;
        }
        let y_cached = Tensor::cat(&parts, 1).unwrap();
        assert_eq!(cache.seq_len(), 12);
        assert!(max_abs_diff(&y, &y_cached) < 1e-5, "{name} cached mismatch");

        // 4. F16 mixed precision
        let tensors: std::collections::HashMap<String, Tensor> = vm
            .data()
            .lock()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.as_tensor().to_dtype(DType::F16).unwrap()))
            .collect();
        let layer_f16 =
            GatedDeltaNet::new(cfg, VarBuilder::from_tensors(tensors, DType::F16, &dev)).unwrap();
        let y_f16 = layer_f16
            .forward(&x.to_dtype(DType::F16).unwrap(), None)
            .unwrap();
        assert_eq!(y_f16.dtype(), DType::F16);
        assert_finite(&y_f16, name);
        assert!(max_abs_diff(&y, &y_f16) < 2e-2);
    }
}

#[test]
fn mmdit_joint_multimodal_attention_masks_and_2d_rope() {
    let dev = Device::Cpu;
    let vm = VarMap::new();
    let cfg = MmDitConfig::new(24, 32, 4, 8)
        .qk_norm(true)
        .rotary_2d_dim(8);
    let mmdit =
        MmDitAttention::new(cfg.clone(), VarBuilder::from_varmap(&vm, DType::F32, &dev)).unwrap();
    let text = Tensor::randn(0f32, 0.5, (2, 6, 24), &dev).unwrap();
    let image = Tensor::randn(0f32, 0.5, (2, 12, 32), &dev).unwrap(); // 3 x 4 spatial grid
    let (out_t, out_i) = mmdit
        .forward(&text, &image, None, None, Some((3, 4)))
        .unwrap();
    assert_eq!(out_t.dims(), &[2, 6, 24]);
    assert_eq!(out_i.dims(), &[2, 12, 32]);

    // Missing grid_b when rotary_2d_dim is set returns Err
    assert!(mmdit.forward(&text, &image, None, None, None).is_err());

    // Cross-modal coupling: perturbing text changes image output and vice versa
    let (_, out_i2) = mmdit
        .forward(&(&text * 2.0).unwrap(), &image, None, None, Some((3, 4)))
        .unwrap();
    assert!(max_abs_diff(&out_i, &out_i2) > 1e-3);

    // Per-stream mask invariance
    let mask_t =
        Tensor::from_vec(vec![1u8, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0], (2, 6), &dev).unwrap();
    let (mt1, mi1) = mmdit
        .forward(&text, &image, Some(&mask_t), None, Some((3, 4)))
        .unwrap();
    let text_pert = Tensor::cat(
        &[
            &text.narrow(1, 0, 4).unwrap(),
            &(text.narrow(1, 4, 2).unwrap() + 10.0).unwrap(),
        ],
        1,
    )
    .unwrap();
    let (mt2, mi2) = mmdit
        .forward(&text_pert, &image, Some(&mask_t), None, Some((3, 4)))
        .unwrap();
    // Row 0 kept text tokens 0..4 and ALL image tokens are unaffected by masked text tokens 4..6!
    assert_eq!(
        max_abs_diff(
            &mt1.narrow(0, 0, 1).unwrap().narrow(1, 0, 4).unwrap(),
            &mt2.narrow(0, 0, 1).unwrap().narrow(1, 0, 4).unwrap()
        ),
        0.0
    );
    assert_eq!(
        max_abs_diff(&mi1.narrow(0, 0, 1).unwrap(), &mi2.narrow(0, 0, 1).unwrap()),
        0.0
    );
}

#[test]
fn attention_dropout_train_vs_eval_and_validation() {
    let dev = Device::Cpu;
    let vm = VarMap::new();
    let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
    assert!(Attention::new(AttentionConfig::new(32, 4, 8).dropout(-0.1), vb.pp("bad1")).is_err());
    assert!(Attention::new(AttentionConfig::new(32, 4, 8).dropout(1.0), vb.pp("bad2")).is_err());

    let attn = Attention::new(
        AttentionConfig::new(32, 4, 8).causal(true).dropout(0.5),
        vb.pp("ok"),
    )
    .unwrap();
    let x = Tensor::randn(0f32, 1.0, (2, 16, 32), &dev).unwrap();
    let eval1 = attn.forward(&x, None).unwrap();
    let eval2 = attn.forward_train(&x, None, None, false).unwrap();
    assert_eq!(max_abs_diff(&eval1, &eval2), 0.0);

    let train_out = attn.forward_train(&x, None, None, true).unwrap();
    assert_finite(&train_out, "dropout_train");
    assert!(max_abs_diff(&eval1, &train_out) > 1e-4);
}

/// Verify Candle autograd `backward()` produces finite non-None gradients for all parameters AND
/// agrees with central finite differences `(L(x + eps) - L(x - eps)) / (2 * eps)` on sampled inputs.
fn check_autograd(
    name: &str,
    vm: &VarMap,
    x_init: &Tensor,
    forward_fn: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
) {
    let x_var = Var::from_tensor(x_init).unwrap();
    let y = forward_fn(x_var.as_tensor()).unwrap();
    // Weighted scalar loss so gradients are non-trivial even after norms
    let weights = Tensor::arange(1u32, (y.elem_count() + 1) as u32, y.device())
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .reshape(y.shape())
        .unwrap();
    let loss = (y.mul(&weights).unwrap().sum_all().unwrap() / (y.elem_count() as f64)).unwrap();
    let grads = loss.backward().unwrap();

    // 1. Every trainable parameter has a finite gradient
    let data = vm.data().lock().unwrap();
    assert!(!data.is_empty(), "{name}: VarMap is empty");
    for (param_name, var) in data.iter() {
        let g = grads
            .get(var.as_tensor())
            .unwrap_or_else(|| panic!("{name}: missing gradient for parameter `{param_name}`"));
        assert_finite(g, &format!("{name} grad({param_name})"));
    }
    drop(data);

    // 2. Central finite-difference check on 6 spread-out coordinates of `x`
    let gx: Vec<f32> = grads
        .get(x_var.as_tensor())
        .unwrap_or_else(|| panic!("{name}: missing input gradient"))
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    let x_flat: Vec<f32> = x_init.flatten_all().unwrap().to_vec1().unwrap();
    let eps = 1e-3f32;
    let eval_loss = |vals: &[f32]| -> f32 {
        let t = Tensor::from_slice(vals, x_init.shape(), x_init.device()).unwrap();
        let out = forward_fn(&t).unwrap();
        (out.mul(&weights).unwrap().sum_all().unwrap() / (out.elem_count() as f64))
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    };
    let step = (x_flat.len() / 6).max(1);
    for idx in (0..x_flat.len()).step_by(step).take(6) {
        let mut plus = x_flat.clone();
        let mut minus = x_flat.clone();
        plus[idx] += eps;
        minus[idx] -= eps;
        let num_grad = (eval_loss(&plus) - eval_loss(&minus)) / (2.0 * eps);
        let ana_grad = gx[idx];
        let tol = 1e-2 + 3e-2 * num_grad.abs().max(ana_grad.abs());
        assert!(
            (num_grad - ana_grad).abs() < tol,
            "{name} gradcheck mismatch at idx={idx}: analytic={ana_grad:.5e}, numeric={num_grad:.5e} (tol={tol:.5e})"
        );
    }
}

#[test]
fn autograd_backward_matches_finite_differences_across_core_modules() {
    let dev = Device::Cpu;
    let x = Tensor::randn(0f32, 0.4, (1, 8, 16), &dev).unwrap();

    // 1. MHA (causal + GQA + RoPE + QK-norm + softclamp + output_gate)
    {
        let vm = VarMap::new();
        let m = Attention::new(
            AttentionConfig::huggingface(16, 4, 4)
                .kv_heads(2)
                .qk_norm(true)
                .logit_softclamp(30.0)
                .output_gate(true),
            VarBuilder::from_varmap(&vm, DType::F32, &dev),
        )
        .unwrap();
        check_autograd("mha", &vm, &x, |inp| m.forward(inp, None));
    }

    // 2. MemoryEfficientAttention (causal)
    {
        let vm = VarMap::new();
        let m = MemoryEfficientAttention::new(
            16,
            2,
            8,
            true,
            4,
            4,
            VarBuilder::from_varmap(&vm, DType::F32, &dev),
        )
        .unwrap();
        check_autograd("memory_efficient", &vm, &x, |inp| m.forward(inp, None));
    }

    // 3. LocalMHA (causal)
    {
        let vm = VarMap::new();
        let lcfg = LocalAttentionConfig::new(4, true).exact_windowsize(true);
        let m = LocalMHA::new(
            16,
            2,
            8,
            lcfg,
            true,
            VarBuilder::from_varmap(&vm, DType::F32, &dev),
        )
        .unwrap();
        check_autograd("local_mha", &vm, &x, |inp| m.forward(inp, None));
    }

    // 4. LinearAttention (non-causal & causal chunkwise)
    for causal in [false, true] {
        let vm = VarMap::new();
        let m = LinearAttention::new(
            16,
            2,
            8,
            causal,
            VarBuilder::from_varmap(&vm, DType::F32, &dev),
        )
        .unwrap();
        check_autograd(&format!("linear(causal={causal})"), &vm, &x, |inp| {
            m.forward(inp, None)
        });
    }

    // 5. DifferentialAttention
    {
        let vm = VarMap::new();
        let m = DifferentialAttention::new(
            DiffAttentionConfig::new(16, 2, 4).causal(true).rotary(true),
            VarBuilder::from_varmap(&vm, DType::F32, &dev),
        )
        .unwrap();
        check_autograd("diff_attn", &vm, &x, |inp| m.forward(inp, None));
    }

    // 6. GatedDeltaNet (DeltaNet & GLA)
    for (name, cfg) in [
        ("gated_deltanet", GatedDeltaConfig::new(16, 2, 8)),
        ("gla", GatedDeltaConfig::gla(16, 2, 8)),
    ] {
        let vm = VarMap::new();
        let m = GatedDeltaNet::new(cfg, VarBuilder::from_varmap(&vm, DType::F32, &dev)).unwrap();
        check_autograd(name, &vm, &x, |inp| m.forward(inp, None));
    }

    // 7. MmDitAttention
    {
        let vm = VarMap::new();
        let m = MmDitAttention::new(
            MmDitConfig::new(16, 16, 2, 8).rotary_2d_dim(8),
            VarBuilder::from_varmap(&vm, DType::F32, &dev),
        )
        .unwrap();
        let img = Tensor::randn(0f32, 0.4, (1, 4, 16), &dev).unwrap(); // 2 x 2 grid
        check_autograd("mmdit", &vm, &x, |inp| {
            let (oa, ob) = m.forward(inp, &img, None, None, Some((2, 2)))?;
            Tensor::cat(&[&oa, &ob], 1)
        });
    }
}
