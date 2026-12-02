//! Phase 3 hardware-speed & programmability tests:
//! - AttentionBackend dispatch & FlashDecoding split-K exactness (CPU parallel + F16/BF16);
//! - Chunkwise parallel causal linear attention exactness across chunk sizes;
//! - FlexAttention (`BlockMask` + `ScoreMod`) across causal, ALiBi+softcap, sliding window,
//!   Prefix-LM, packed multi-document causal, StreamingLLM, and custom score mods.

use attention_rs::backend::resolve_backend;
use attention_rs::linear::chunkwise_causal_linear_attention;
use attention_rs::mha::{AttendOptions, attend};
use attention_rs::positional::alibi_bias;
use attention_rs::prelude::*;
use attention_rs::utils::{
    MASK_VALUE, masked_fill, mm, repeat_kv_with_layout, scaled_dot_product_attention,
    softmax_last_dim_f32,
};
use candle_core::{DType, Device, Tensor};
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

#[test]
fn backend_dispatch_and_flash_decoding_match_eager() {
    let dev = Device::Cpu;
    let q_dec = Tensor::randn(0f32, 0.5, (2, 8, 1, 16), &dev).unwrap();
    let k_long = Tensor::randn(0f32, 0.5, (2, 2, 1024, 16), &dev).unwrap();
    let v_long = Tensor::randn(0f32, 0.5, (2, 2, 1024, 16), &dev).unwrap();

    // Auto picks FlashDecoding for single-token decode over long KV (>= 1024) on CPU
    let auto_opts = AttendOptions {
        causal: true,
        kv_repeat_layout: KvRepeatLayout::Contiguous,
        backend: AttentionBackend::Auto,
        ..Default::default()
    };
    assert!(matches!(
        resolve_backend(&q_dec, &k_long, None, None, &auto_opts).unwrap(),
        ResolvedBackend::FlashDecoding { .. }
    ));

    // Exotic options cleanly fall back to Eager
    let exotic_opts = AttendOptions {
        causal: true,
        sparse_topk: Some(8),
        backend: AttentionBackend::Auto,
        ..Default::default()
    };
    assert_eq!(
        resolve_backend(&q_dec, &k_long, None, None, &exotic_opts).unwrap(),
        ResolvedBackend::Eager
    );

    // Exact match between Eager and FlashDecoding across splits, layouts, bias, mask, softcap
    let q = Tensor::randn(0f32, 0.5, (2, 4, 3, 8), &dev).unwrap();
    let k = Tensor::randn(0f32, 0.5, (2, 2, 257, 8), &dev).unwrap();
    let v = Tensor::randn(0f32, 0.5, (2, 2, 257, 8), &dev).unwrap();
    let bias = alibi_bias(4, 3, 257, &dev).unwrap();
    let mask_vec: Vec<u8> = (0..2 * 257).map(|idx| u8::from(idx % 17 != 0)).collect();
    let mask = Tensor::from_vec(mask_vec, (2, 257), &dev).unwrap();

    for layout in [KvRepeatLayout::Interleaved, KvRepeatLayout::Contiguous] {
        let eager_opts = AttendOptions {
            causal: true,
            kv_repeat_layout: layout,
            logit_softclamp: Some(30.0),
            backend: AttentionBackend::Eager,
            ..Default::default()
        };
        let expected = attend(&q, &k, &v, Some(&mask), Some(&bias), &eager_opts).unwrap();

        for num_splits in [0, 1, 4, 9] {
            let fd_opts = AttendOptions {
                backend: AttentionBackend::FlashDecoding { num_splits },
                ..eager_opts.clone()
            };
            let got = attend(&q, &k, &v, Some(&mask), Some(&bias), &fd_opts).unwrap();
            let diff = max_abs_diff(&expected, &got);
            assert!(
                diff < 1e-5,
                "FlashDecoding splits={num_splits} layout={layout:?}: diff {diff}"
            );
        }

        // Also test F16 & BF16 FlashDecoding
        for dtype in [DType::F16, DType::BF16] {
            let ql = q.to_dtype(dtype).unwrap();
            let kl = k.to_dtype(dtype).unwrap();
            let vl = v.to_dtype(dtype).unwrap();
            let fd_opts = AttendOptions {
                backend: AttentionBackend::FlashDecoding { num_splits: 5 },
                ..eager_opts.clone()
            };
            let got = attend(&ql, &kl, &vl, Some(&mask), Some(&bias), &fd_opts).unwrap();
            assert_eq!(got.dtype(), dtype);
            let diff = max_abs_diff(&expected, &got);
            let tol = if dtype == DType::F16 { 1e-2 } else { 3e-2 };
            assert!(diff < tol, "FlashDecoding {dtype:?}: diff {diff} >= {tol}");
        }
    }

    // Long single-token decode via Auto (triggers FlashDecoding) vs Eager
    let eager_long = attend(
        &q_dec,
        &k_long,
        &v_long,
        None,
        None,
        &AttendOptions {
            backend: AttentionBackend::Eager,
            ..auto_opts.clone()
        },
    )
    .unwrap();
    let auto_long = attend(&q_dec, &k_long, &v_long, None, None, &auto_opts).unwrap();
    assert!(max_abs_diff(&eager_long, &auto_long) < 1e-5);

    // Chunked backend via AttentionConfig::backend
    let vm = VarMap::new();
    let x = Tensor::randn(0f32, 0.5, (2, 20, 32), &dev).unwrap();
    let cfg_eager = AttentionConfig::huggingface(32, 4, 8)
        .kv_heads(2)
        .backend(AttentionBackend::Eager);
    let cfg_chunked = cfg_eager.clone().backend(AttentionBackend::Chunked {
        q_bucket: 6,
        k_bucket: 7,
    });
    let m_eager =
        Attention::new(cfg_eager, VarBuilder::from_varmap(&vm, DType::F32, &dev)).unwrap();
    let m_chunked =
        Attention::new(cfg_chunked, VarBuilder::from_varmap(&vm, DType::F32, &dev)).unwrap();
    let y_e = m_eager.forward(&x, None).unwrap();
    let y_c = m_chunked.forward(&x, None).unwrap();
    assert!(max_abs_diff(&y_e, &y_c) < 1e-5);
}

#[test]
fn chunkwise_causal_linear_matches_exact_across_chunk_sizes() {
    let dev = Device::Cpu;
    let (b, h, n, d, e) = (2, 4, 135, 16, 12); // non-multiple of 64!
    let q = Tensor::randn(0f32, 0.3, (b, h, n, d), &dev)
        .unwrap()
        .abs()
        .unwrap();
    let k = Tensor::randn(0f32, 0.3, (b, h, n, d), &dev)
        .unwrap()
        .abs()
        .unwrap();
    let v = Tensor::randn(0f32, 0.5, (b, h, n, e), &dev).unwrap();

    // Reference exact causal linear attention via explicit O(n²) masked dot product
    let sim = mm(&q, &k.t().unwrap()).unwrap();
    let mask = attention_rs::utils::causal_mask(n, n, &dev).unwrap();
    let sim = masked_fill(&sim, &mask, 0.0).unwrap();
    let num = mm(&sim, &v).unwrap();
    let den = sim
        .sum_keepdim(candle_core::D::Minus1)
        .unwrap()
        .maximum(1e-4)
        .unwrap();
    let exact = num.broadcast_div(&den).unwrap();

    for chunk_size in [1, 7, 16, 64, 135, 256] {
        let got = chunkwise_causal_linear_attention(&q, &k, &v, chunk_size, 1e-4).unwrap();
        let diff = max_abs_diff(&exact, &got);
        assert!(
            diff < 1e-4,
            "chunkwise causal linear chunk_size={chunk_size}: diff {diff}"
        );
    }

    // Long prefill (> chunk_size = 64) + decode with RecurrentCache on LinearAttention
    let vm = VarMap::new();
    let lin = LinearAttention::new(
        32,
        4,
        8,
        true,
        VarBuilder::from_varmap(&vm, DType::F32, &dev),
    )
    .unwrap();
    let x = Tensor::randn(0f32, 0.2, (1, 140, 32), &dev).unwrap();
    let full = lin.forward(&x, None).unwrap();
    let mut cache = lin.new_cache(0).unwrap();
    let p1 = lin
        .forward_cached(&x.narrow(1, 0, 100).unwrap(), None, &mut cache)
        .unwrap();
    let p2 = lin
        .forward_cached(&x.narrow(1, 100, 39).unwrap(), None, &mut cache)
        .unwrap();
    let p3 = lin
        .forward_cached(&x.narrow(1, 139, 1).unwrap(), None, &mut cache)
        .unwrap();
    let got = Tensor::cat(&[&p1, &p2, &p3], 1).unwrap();
    assert!(max_abs_diff(&full, &got) < 1e-4);
}

#[test]
fn flex_attention_block_mask_and_score_mod_match_reference() {
    let dev = Device::Cpu;
    let (b, h, kvh, n, d) = (2, 4, 2, 24, 8);
    let q = Tensor::randn(0f32, 0.5, (b, h, n, d), &dev).unwrap();
    let k = Tensor::randn(0f32, 0.5, (b, kvh, n, d), &dev).unwrap();
    let v = Tensor::randn(0f32, 0.5, (b, kvh, n, d), &dev).unwrap();

    // 1. Causal BlockMask + ChainMod(AlibiMod, SoftcapMod) matches mha::attend
    let causal_bm = BlockMask::causal(n, n, 6, 6).unwrap();
    assert!(causal_bm.sparsity() > 0.3);
    assert_eq!(causal_bm.tile_kind(0, 3), Some(TileKind::Empty));
    assert_eq!(causal_bm.tile_kind(3, 0), Some(TileKind::Full));
    assert_eq!(causal_bm.tile_kind(1, 1), Some(TileKind::Partial));

    let alibi = alibi_bias(h, n, n, &dev).unwrap();
    let score_mod = ChainMod(AlibiMod::new(h), SoftcapMod::new(30.0));
    for layout in [KvRepeatLayout::Interleaved, KvRepeatLayout::Contiguous] {
        let ref_out = attend(
            &q,
            &k,
            &v,
            None,
            Some(&alibi),
            &AttendOptions {
                causal: true,
                kv_repeat_layout: layout,
                logit_softclamp: Some(30.0),
                backend: AttentionBackend::Eager,
                ..Default::default()
            },
        )
        .unwrap();
        let flex_out = flex_attention(
            &q,
            &k,
            &v,
            &causal_bm,
            &score_mod,
            &FlexOptions {
                kv_repeat_layout: layout,
                scale: None,
            },
        )
        .unwrap();
        assert!(
            max_abs_diff(&ref_out, &flex_out) < 1e-5,
            "flex causal+ALiBi+softcap layout={layout:?}"
        );

        // Also check F16 stability
        let flex_f16 = flex_attention(
            &q.to_dtype(DType::F16).unwrap(),
            &k.to_dtype(DType::F16).unwrap(),
            &v.to_dtype(DType::F16).unwrap(),
            &causal_bm,
            &score_mod,
            &FlexOptions {
                kv_repeat_layout: layout,
                scale: None,
            },
        )
        .unwrap();
        assert_eq!(flex_f16.dtype(), DType::F16);
        assert!(max_abs_diff(&ref_out, &flex_f16) < 1e-2);
    }

    // 2. Prefix-LM mask matches dense reference
    let prefix_len = 8;
    let prefix_bm = BlockMask::prefix_lm(n, prefix_len, 4, 4).unwrap();
    let flex_prefix = flex_attention(
        &q,
        &k,
        &v,
        &prefix_bm,
        &NoopMod,
        &FlexOptions {
            kv_repeat_layout: KvRepeatLayout::Contiguous,
            scale: None,
        },
    )
    .unwrap();
    let k_rep = repeat_kv_with_layout(&k, h / kvh, KvRepeatLayout::Contiguous).unwrap();
    let v_rep = repeat_kv_with_layout(&v, h / kvh, KvRepeatLayout::Contiguous).unwrap();
    let blocked: Vec<u8> = (0..n)
        .flat_map(|r| {
            (0..n).map(move |c| u8::from(!(c <= r || (r < prefix_len && c < prefix_len))))
        })
        .collect();
    let cond = Tensor::from_vec(blocked, (1, 1, n, n), &dev).unwrap();
    let sim = (mm(&q, &k_rep.t().unwrap()).unwrap() * (d as f64).powf(-0.5)).unwrap();
    let sim = masked_fill(&sim, &cond, MASK_VALUE).unwrap();
    let ref_prefix = mm(&softmax_last_dim_f32(&sim).unwrap(), &v_rep).unwrap();
    assert!(max_abs_diff(&ref_prefix, &flex_prefix) < 1e-5);

    // 3. Packed multi-document causal BlockMask matches varlen_scaled_dot_product_attention
    let doc_ids: Vec<usize> = [0; 6].into_iter().chain([1; 10]).chain([2; 8]).collect();
    let doc_bm = BlockMask::document_causal(&doc_ids, 4, 4).unwrap();
    assert!(doc_bm.sparsity() > 0.6);
    let flex_doc = flex_attention(
        &q.narrow(0, 0, 1).unwrap(),
        &k.narrow(0, 0, 1).unwrap(),
        &v.narrow(0, 0, 1).unwrap(),
        &doc_bm,
        &NoopMod,
        &FlexOptions {
            kv_repeat_layout: KvRepeatLayout::Contiguous,
            scale: None,
        },
    )
    .unwrap()
    .squeeze(0)
    .unwrap()
    .transpose(0, 1)
    .unwrap();
    let varlen_doc = varlen_scaled_dot_product_attention(
        &q.narrow(0, 0, 1)
            .unwrap()
            .squeeze(0)
            .unwrap()
            .transpose(0, 1)
            .unwrap(),
        &k.narrow(0, 0, 1)
            .unwrap()
            .squeeze(0)
            .unwrap()
            .transpose(0, 1)
            .unwrap(),
        &v.narrow(0, 0, 1)
            .unwrap()
            .squeeze(0)
            .unwrap()
            .transpose(0, 1)
            .unwrap(),
        &[0, 6, 16, 24],
        &[0, 6, 16, 24],
        &VarlenOptions {
            causal: true,
            kv_repeat_layout: KvRepeatLayout::Contiguous,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(max_abs_diff(&varlen_doc, &flex_doc) < 1e-5);

    // 4. StreamingLLM + sliding window + FnScoreMod + all-masked row outputs clean zeros
    let stream_bm = BlockMask::streaming_llm(n, n, 2, 4, 4, 4).unwrap();
    assert!(stream_bm.sparsity() > 0.5);
    let custom_mod = FnScoreMod(|scores: Tensor, qs, ks, _, _| {
        let shift = ((qs as f64 - ks as f64) * 1e-3).clamp(-0.1, 0.1);
        scores + shift
    });
    let stream_out =
        flex_attention(&q, &k, &v, &stream_bm, &custom_mod, &FlexOptions::default()).unwrap();
    assert_eq!(stream_out.dims(), &[b, h, n, d]);

    // Sliding window non-causal with full window matches dense SDPA
    let full_sw = BlockMask::sliding_window(n, n, n, false, 6, 6).unwrap();
    assert_eq!(full_sw.empty_blocks(), 0);
    let sw_out = flex_attention(
        &q,
        &k_rep,
        &v_rep,
        &full_sw,
        &NoopMod,
        &FlexOptions::default(),
    )
    .unwrap();
    let sdpa_out =
        scaled_dot_product_attention(&q, &k_rep, &v_rep, None, false, None, None).unwrap();
    assert!(max_abs_diff(&sdpa_out, &sw_out) < 1e-5);

    // All-masked query rows produce exact 0.0 (no NaNs)
    let partial_empty = BlockMask::from_fn(8, 8, 4, 4, |qr, kr| qr >= 4 && kr <= qr).unwrap();
    let q8 = q.narrow(2, 0, 8).unwrap();
    let k8 = k.narrow(2, 0, 8).unwrap();
    let v8 = v.narrow(2, 0, 8).unwrap();
    let out8 = flex_attention(
        &q8,
        &k8,
        &v8,
        &partial_empty,
        &NoopMod,
        &FlexOptions::default(),
    )
    .unwrap();
    let first4: Vec<f32> = out8
        .narrow(2, 0, 4)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    assert!(first4.iter().all(|&v| v == 0.0));
}
