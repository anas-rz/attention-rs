//! Phase 2 production serving & ecosystem compatibility tests:
//! - `CachedAttention` (`KvCache`, `MlaCache` + matrix absorption, `SlidingWindowCache`, `RecurrentCache`);
//! - HuggingFace/Llama GQA contiguous layout, Linear/NTK/YaRN/Llama3 RoPE scaling, 2D RoPE;
//! - Variable-length packed sequence attention (`varlen_scaled_dot_product_attention`) + pack/unpack.

use attention_rs::mha::RelPosBias;
use attention_rs::prelude::*;
use attention_rs::utils::{repeat_kv_with_layout, scaled_dot_product_attention};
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

/// Run `layer` incrementally (prefill `chunks[0]`, then decode remaining chunks) and concatenate.
fn run_chunked<M: CachedAttention>(
    layer: &M,
    x: &Tensor,
    mask: Option<&Tensor>,
    chunk_sizes: &[usize],
    max_seq_len: usize,
) -> (Tensor, M::Cache) {
    let mut cache = layer.new_cache(max_seq_len).unwrap();
    let mut outs = Vec::new();
    let mut pos = 0;
    for &sz in chunk_sizes {
        let xc = x.narrow(1, pos, sz).unwrap();
        let mc = mask.map(|m| m.narrow(1, pos, sz).unwrap());
        outs.push(layer.forward_cached(&xc, mc.as_ref(), &mut cache).unwrap());
        pos += sz;
    }
    assert_eq!(pos, x.dim(1).unwrap());
    (Tensor::cat(&outs, 1).unwrap(), cache)
}

#[test]
fn mha_kv_cache_matches_full_forward_across_variants() {
    let dev = Device::Cpu;
    let x = Tensor::randn(0f32, 0.5, (2, 16, 32), &dev).unwrap();
    let chunks = [6, 1, 1, 3, 1, 4]; // prefill 6, single-token decodes, chunked decodes

    let configs = vec![
        (
            "vanilla_causal",
            AttentionConfig::new(32, 4, 8).causal(true),
        ),
        (
            "hf_gqa_llama3_rope",
            AttentionConfig::huggingface(32, 4, 8)
                .kv_heads(2)
                .rotary_theta(500_000.0)
                .rotary_scaling(RopeScaling::llama3(8.0, 8192)),
        ),
        (
            "yarn_rope_gqa",
            AttentionConfig::huggingface(32, 4, 8)
                .kv_heads(2)
                .rotary_scaling(RopeScaling::yarn(4.0, 2048)),
        ),
        (
            "alibi_mqa",
            AttentionConfig::new(32, 4, 8)
                .causal(true)
                .kv_heads(1)
                .alibi(true),
        ),
        (
            "t5_mem_kv_qk_norm",
            AttentionConfig::new(32, 4, 8)
                .causal(true)
                .kv_heads(2)
                .qk_norm(true)
                .qk_norm_dim_scale(true)
                .num_mem_kv(2)
                .rel_pos(RelPosBias::T5 {
                    num_buckets: 16,
                    max_distance: 32,
                }),
        ),
        (
            "dynamic_bias_softclamp_sink_gates",
            AttentionConfig::new(32, 4, 8)
                .causal(true)
                .logit_softclamp(30.0)
                .head_learned_sink(true)
                .head_scale(true)
                .gate_values(true)
                .output_gate(true)
                .rel_pos(RelPosBias::Dynamic {
                    dim: 8,
                    depth: 2,
                    log_distance: true,
                    norm: true,
                }),
        ),
    ];

    for (name, cfg) in configs {
        let vm = VarMap::new();
        let attn = Attention::new(cfg, VarBuilder::from_varmap(&vm, DType::F32, &dev)).unwrap();
        let expected = attn.forward(&x, None).unwrap();

        // Pre-allocated KvCache
        let (got, mut cache) = run_chunked(&attn, &x, None, &chunks, 32);
        assert_eq!(cache.seq_len(), 16);
        let diff = max_abs_diff(&expected, &got);
        assert!(diff < 1e-5, "{name} pre-allocated diff {diff}");

        // Cache reuse via reset()
        cache.reset();
        assert_eq!(cache.seq_len(), 0);
        let mut outs = Vec::new();
        for t in 0..16 {
            outs.push(
                attn.forward_cached(&x.narrow(1, t, 1).unwrap(), None, &mut cache)
                    .unwrap(),
            );
        }
        let got_reset = Tensor::cat(&outs, 1).unwrap();
        assert!(
            max_abs_diff(&expected, &got_reset) < 1e-5,
            "{name} reset token-by-token mismatch"
        );

        // Dynamic capacity KvCache (max_seq_len = 0)
        let (got_dyn, dyn_cache) = run_chunked(&attn, &x, None, &chunks, 0);
        assert_eq!(dyn_cache.seq_len(), 16);
        assert!(
            max_abs_diff(&expected, &got_dyn) < 1e-5,
            "{name} dynamic KvCache mismatch"
        );
    }

    // Masked prompt followed by unmasked decode tokens
    let vm = VarMap::new();
    let attn = Attention::new(
        AttentionConfig::huggingface(32, 4, 8).kv_heads(2),
        VarBuilder::from_varmap(&vm, DType::F32, &dev),
    )
    .unwrap();
    // Row 0 keeps all prompt tokens; row 1 masks tokens 0..2 (left-padding style).
    let full_mask = Tensor::from_vec(
        vec![
            1u8, 1, 1, 1, 1, 1, 1, 1, 1, 1, // row 0
            0, 0, 1, 1, 1, 1, 1, 1, 1, 1, // row 1
        ],
        (2, 10),
        &dev,
    )
    .unwrap();
    let x10 = x.narrow(1, 0, 10).unwrap();
    let expected = attn.forward(&x10, Some(&full_mask)).unwrap();
    let mut cache = attn.new_cache(16).unwrap();
    let prompt_mask = full_mask.narrow(1, 0, 6).unwrap();
    let p_out = attn
        .forward_cached(
            &x10.narrow(1, 0, 6).unwrap(),
            Some(&prompt_mask),
            &mut cache,
        )
        .unwrap();
    let mut parts = vec![p_out];
    for t in 6..10 {
        // Subsequent decode steps pass None (all new tokens are valid).
        parts.push(
            attn.forward_cached(&x10.narrow(1, t, 1).unwrap(), None, &mut cache)
                .unwrap(),
        );
    }
    let got = Tensor::cat(&parts, 1).unwrap();
    assert!(
        max_abs_diff(&expected, &got) < 1e-5,
        "masked prompt + unmasked decode mismatch"
    );

    // Overflow returns Err instead of panicking
    let mut tiny = attn.new_cache(4).unwrap();
    assert!(attn.forward_cached(&x10, None, &mut tiny).is_err());
}

#[test]
fn mla_compressed_cache_and_matrix_absorption_match_full_forward() {
    let dev = Device::Cpu;
    let x = Tensor::randn(0f32, 0.5, (2, 14, 32), &dev).unwrap();
    let chunks = [5, 1, 1, 3, 1, 3];

    // 1. DeepSeek-V2/V3 style MLA: latent_q + latent_kv + decoupled RoPE subheads -> matrix absorption!
    {
        let vm = VarMap::new();
        let cfg = AttentionConfig::new(32, 4, 8)
            .causal(true)
            .latent_q(16)
            .latent_kv(12)
            .latent_rope_subheads(2)
            .rotary(true)
            .logit_softclamp(40.0);
        let attn = Attention::new(cfg, VarBuilder::from_varmap(&vm, DType::F32, &dev)).unwrap();
        let expected = attn.forward(&x, None).unwrap();

        let mut cache = MlaCache::new(32);
        let mut outs = Vec::new();
        let mut pos = 0;
        for &sz in &chunks {
            outs.push(
                attn.forward_cached_mla(&x.narrow(1, pos, sz).unwrap(), None, &mut cache)
                    .unwrap(),
            );
            pos += sz;
        }
        let got = Tensor::cat(&outs, 1).unwrap();
        assert_eq!(cache.seq_len(), 14);
        let diff = max_abs_diff(&expected, &got);
        assert!(diff < 1e-5, "MLA absorbed decoupled RoPE diff {diff}");
    }

    // 2. MLA + GQA contiguous layout without RoPE -> matrix absorption with GQA!
    {
        let vm = VarMap::new();
        let cfg = AttentionConfig::new(32, 4, 8)
            .causal(true)
            .kv_heads(2)
            .kv_repeat_layout(KvRepeatLayout::Contiguous)
            .latent_kv(10)
            .alibi(true)
            .head_learned_sink(true);
        let attn = Attention::new(cfg, VarBuilder::from_varmap(&vm, DType::F32, &dev)).unwrap();
        let expected = attn.forward(&x, None).unwrap();

        let mut cache = MlaCache::new(0); // dynamic MlaCache
        let mut outs = Vec::new();
        for t in 0..14 {
            outs.push(
                attn.forward_cached_mla(&x.narrow(1, t, 1).unwrap(), None, &mut cache)
                    .unwrap(),
            );
        }
        let got = Tensor::cat(&outs, 1).unwrap();
        let diff = max_abs_diff(&expected, &got);
        assert!(diff < 1e-5, "MLA absorbed GQA diff {diff}");
    }

    // 3. MLA with qk_norm + mem_kv -> compressed MlaCache fallback decompression!
    {
        let vm = VarMap::new();
        let cfg = AttentionConfig::new(32, 4, 8)
            .causal(true)
            .latent_kv(12)
            .latent_rope_subheads(1)
            .rotary(true)
            .qk_norm(true)
            .num_mem_kv(2);
        let attn = Attention::new(cfg, VarBuilder::from_varmap(&vm, DType::F32, &dev)).unwrap();
        let expected = attn.forward(&x, None).unwrap();

        let mut cache = MlaCache::new(32);
        let mut outs = Vec::new();
        let mut pos = 0;
        for &sz in &chunks {
            outs.push(
                attn.forward_cached_mla(&x.narrow(1, pos, sz).unwrap(), None, &mut cache)
                    .unwrap(),
            );
            pos += sz;
        }
        let got = Tensor::cat(&outs, 1).unwrap();
        let diff = max_abs_diff(&expected, &got);
        assert!(diff < 1e-5, "MLA fallback qk_norm+mem_kv diff {diff}");
    }
}

#[test]
fn sliding_window_cache_and_streaming_sinks() {
    let dev = Device::Cpu;

    // Verify bounded capacity + StreamingLLM sink preservation directly on SlidingWindowCache
    let mut sink_cache = SlidingWindowCache::with_sinks(4, 2).unwrap();
    for t in 0..12u32 {
        let tok = Tensor::full(t as f32, (1, 1, 1, 2), &dev).unwrap();
        let (k_ctx, _) = sink_cache.append(&tok, &tok).unwrap();
        if t < 6 {
            assert_eq!(k_ctx.dim(2).unwrap(), (t + 1) as usize);
        } else {
            // 2 pinned sinks + 4 previous window tokens + 1 new token = 7 seen during step,
            // trimmed to 2 + 4 = 6 stored afterwards.
            assert_eq!(k_ctx.dim(2).unwrap(), 7);
            assert_eq!(sink_cache.cached_len(), 6);
        }
    }
    assert_eq!(sink_cache.total_seen(), 12);
    // Append one final token and verify positions [0, 1, 8, 9, 10, 11, 12]
    let tok12 = Tensor::full(12.0f32, (1, 1, 1, 2), &dev).unwrap();
    let (k_final, _) = sink_cache.append(&tok12, &tok12).unwrap();
    let kept: Vec<f32> = k_final
        .squeeze(0)
        .unwrap()
        .squeeze(0)
        .unwrap()
        .narrow(1, 0, 1)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    assert_eq!(kept, vec![0.0, 1.0, 8.0, 9.0, 10.0, 11.0, 12.0]);

    // LocalMHA (causal, exact window, no rotary): cached decoding matches full LocalMHA::forward
    let vm = VarMap::new();
    let lcfg = LocalAttentionConfig::new(4, true).exact_windowsize(true);
    let local = LocalMHA::new(
        32,
        4,
        8,
        lcfg,
        false,
        VarBuilder::from_varmap(&vm, DType::F32, &dev),
    )
    .unwrap();
    let x = Tensor::randn(0f32, 0.5, (2, 16, 32), &dev).unwrap();
    let expected = local.forward(&x, None).unwrap();
    let (got, cache) = run_chunked(&local, &x, None, &[5, 1, 1, 1, 4, 1, 3], 0);
    assert_eq!(cache.cached_len(), 4);
    assert_eq!(cache.total_seen(), 16);
    let diff = max_abs_diff(&expected, &got);
    assert!(diff < 1e-5, "LocalMHA sliding cache diff {diff}");

    // Attention::forward_cached_sliding matches full forward while total_seen <= window_size
    let vm2 = VarMap::new();
    let attn = Attention::new(
        AttentionConfig::huggingface(32, 4, 8).kv_heads(2),
        VarBuilder::from_varmap(&vm2, DType::F32, &dev),
    )
    .unwrap();
    let x8 = x.narrow(1, 0, 8).unwrap();
    let exp8 = attn.forward(&x8, None).unwrap();
    let mut sc = SlidingWindowCache::with_sinks(8, 2).unwrap();
    let o1 = attn
        .forward_cached_sliding(&x8.narrow(1, 0, 5).unwrap(), None, &mut sc)
        .unwrap();
    let o2 = attn
        .forward_cached_sliding(&x8.narrow(1, 5, 1).unwrap(), None, &mut sc)
        .unwrap();
    let o3 = attn
        .forward_cached_sliding(&x8.narrow(1, 6, 2).unwrap(), None, &mut sc)
        .unwrap();
    let got8 = Tensor::cat(&[&o1, &o2, &o3], 1).unwrap();
    assert!(max_abs_diff(&exp8, &got8) < 1e-5);
    // Continue beyond window: memory stays bounded at sink_tokens + window_size = 10
    for t in 8..16 {
        let _ = attn
            .forward_cached_sliding(&x.narrow(1, t, 1).unwrap(), None, &mut sc)
            .unwrap();
    }
    assert_eq!(sc.total_seen(), 16);
    assert_eq!(sc.cached_len(), 10);
}

#[test]
fn recurrent_caches_match_full_causal_forward() {
    let dev = Device::Cpu;
    let x = Tensor::randn(0f32, 0.3, (2, 12, 32), &dev).unwrap();
    let chunks = [4, 1, 1, 3, 1, 2];

    // 1. Causal LinearAttention (unmasked & masked)
    {
        let vm = VarMap::new();
        let lin = LinearAttention::new(
            32,
            4,
            8,
            true,
            VarBuilder::from_varmap(&vm, DType::F32, &dev),
        )
        .unwrap();
        let expected = lin.forward(&x, None).unwrap();
        let (got, cache) = run_chunked(&lin, &x, None, &chunks, 0);
        assert_eq!(cache.seq_len(), 12);
        let diff = max_abs_diff(&expected, &got);
        assert!(diff < 1e-5, "LinearAttention recurrent cache diff {diff}");

        let mask = Tensor::from_vec(
            vec![
                1u8, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, // row 0
                1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, // row 1
            ],
            (2, 12),
            &dev,
        )
        .unwrap();
        let exp_m = lin.forward(&x, Some(&mask)).unwrap();
        let (got_m, _) = run_chunked(&lin, &x, Some(&mask), &chunks, 0);
        assert!(
            max_abs_diff(&exp_m, &got_m) < 1e-5,
            "LinearAttention masked recurrent cache mismatch"
        );
    }

    // 2. Causal PerformerAttention (Stabilizer::None)
    {
        let vm = VarMap::new();
        let perf = PerformerAttention::new(
            32,
            4,
            8,
            Some(16),
            true,
            VarBuilder::from_varmap(&vm, DType::F32, &dev),
        )
        .unwrap();
        let expected = perf.forward(&x, None).unwrap();
        let (got, cache) = run_chunked(&perf, &x, None, &chunks, 0);
        assert_eq!(cache.seq_len(), 12);
        let diff = max_abs_diff(&expected, &got);
        assert!(
            diff < 1e-5,
            "PerformerAttention recurrent cache diff {diff}"
        );
    }

    // 3. Causal TaylorSeriesLinearAttn (with RoPE, one_headed_kv, gates, prenorm, dedup)
    {
        let vm = VarMap::new();
        let mut tcfg = TaylorConfig::new(32, 4, 8);
        tcfg.causal = true;
        tcfg.one_headed_kv = true;
        tcfg.rotary_emb = true;
        tcfg.gate_value_heads = true;
        tcfg.prenorm = true;
        tcfg.remove_even_power_dups = true;
        let taylor =
            TaylorSeriesLinearAttn::new(tcfg, VarBuilder::from_varmap(&vm, DType::F32, &dev))
                .unwrap();
        let expected = taylor.forward(&x, None).unwrap();
        let (got, cache) = run_chunked(&taylor, &x, None, &chunks, 0);
        assert_eq!(cache.seq_len(), 12);
        let diff = max_abs_diff(&expected, &got);
        assert!(
            diff < 1e-5,
            "TaylorSeriesLinearAttn recurrent cache diff {diff}"
        );
    }

    // 4. InfiniAttention via CachedAttention matches forward_segments
    {
        let vm = VarMap::new();
        let inf = InfiniAttention::new(
            32,
            4,
            8,
            true,
            true,
            VarBuilder::from_varmap(&vm, DType::F32, &dev),
        )
        .unwrap();
        let (expected, _) = inf.forward_segments(&x, 4, None).unwrap();
        let (got, _) = run_chunked(&inf, &x, None, &[4, 4, 4], 0);
        assert!(
            max_abs_diff(&expected, &got) < 1e-6,
            "InfiniAttention CachedAttention mismatch"
        );
    }
}

#[test]
fn huggingface_gqa_rope_scaling_and_2d_rope() {
    let dev = Device::Cpu;

    // 1. GQA layout: Interleaved [0, 1, 0, 1] vs Contiguous [0, 0, 1, 1]
    let kv = Tensor::from_vec(vec![10f32, 20.0], (1, 2, 1, 1), &dev).unwrap();
    let inter = repeat_kv_with_layout(&kv, 2, KvRepeatLayout::Interleaved)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let contig = repeat_kv_with_layout(&kv, 2, KvRepeatLayout::Contiguous)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert_eq!(inter, vec![10.0, 20.0, 10.0, 20.0]);
    assert_eq!(contig, vec![10.0, 10.0, 20.0, 20.0]);

    // 2. All RoPE scaling strategies preserve 1D relative-position dot-product invariance
    let q_base = Tensor::randn(0f32, 1.0, (1, 1, 1, 16), &dev).unwrap();
    let k_base = Tensor::randn(0f32, 1.0, (1, 1, 1, 16), &dev).unwrap();
    let scalings = [
        RopeScaling::None,
        RopeScaling::Linear { factor: 4.0 },
        RopeScaling::Ntk { factor: 4.0 },
        RopeScaling::yarn(4.0, 2048),
        RopeScaling::llama3(8.0, 8192),
    ];
    for scaling in scalings {
        let rope =
            RotaryEmbedding::from_config(16, 10_000.0, RotaryLayout::HalfSplit, scaling, &dev)
                .unwrap();
        if matches!(scaling, RopeScaling::Yarn { .. }) {
            assert!(rope.mscale() > 1.0);
        } else {
            assert_eq!(rope.mscale(), 1.0);
        }
        // Dot product at (pos 3, pos 10) must equal dot product at (pos 20, pos 27) (delta = -7)
        let dot = |p1: usize, p2: usize| -> f32 {
            let qr = rope.rotate(&q_base, p1).unwrap();
            let kr = rope.rotate(&k_base, p2).unwrap();
            (qr * kr)
                .unwrap()
                .sum_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
        };
        let d1 = dot(3, 10);
        let d2 = dot(20, 27);
        assert!(
            (d1 - d2).abs() < 1e-4,
            "RoPE {scaling:?} violated relative invariance: {d1} vs {d2}"
        );
    }

    // 3. 2D RoPE satisfies exact 2D relative-position invariance (r1 - r2, c1 - c2)
    for layout in [RotaryLayout::HalfSplit, RotaryLayout::Interleaved] {
        let (h, w, d) = (5, 6, 16);
        let rope2d = RotaryEmbedding2D::new(12, 10_000.0, layout, &dev).unwrap(); // partial 2D RoPE (12 of 16 dims)
        let q_vec = Tensor::randn(0f32, 1.0, (1, 1, d), &dev).unwrap();
        let k_vec = Tensor::randn(0f32, 1.0, (1, 1, d), &dev).unwrap();
        let q_grid = q_vec
            .broadcast_as((1, h * w, d))
            .unwrap()
            .contiguous()
            .unwrap();
        let k_grid = k_vec
            .broadcast_as((1, h * w, d))
            .unwrap()
            .contiguous()
            .unwrap();
        let qr = rope2d.rotate_2d(&q_grid, h, w).unwrap();
        let kr = rope2d.rotate_2d(&k_grid, h, w).unwrap();
        let dot2d = |r1: usize, c1: usize, r2: usize, c2: usize| -> f32 {
            let a = qr.narrow(1, r1 * w + c1, 1).unwrap();
            let b = kr.narrow(1, r2 * w + c2, 1).unwrap();
            (a * b)
                .unwrap()
                .sum_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
        };
        // Same 2D offset (dr = +2, dc = -1): (3, 2) vs (1, 3) and (4, 4) vs (2, 5)
        let a = dot2d(3, 2, 1, 3);
        let b = dot2d(4, 4, 2, 5);
        assert!(
            (a - b).abs() < 1e-4,
            "RotaryEmbedding2D ({layout:?}) violated 2D relative invariance: {a} vs {b}"
        );
        // Different 2D offset should differ
        let c = dot2d(3, 2, 0, 0);
        assert!((a - c).abs() > 1e-3);
    }
}

#[test]
fn varlen_packed_attention_matches_per_sequence_and_isolates_documents() {
    let dev = Device::Cpu;
    let lengths = [5usize, 9, 3, 1];
    let max_len = 9;
    let (b, h, kvh, d) = (lengths.len(), 4, 2, 8);

    // Build padded batch + right-padded mask
    let q_pad = Tensor::randn(0f32, 1.0, (b, max_len, h, d), &dev).unwrap();
    let k_pad = Tensor::randn(0f32, 1.0, (b, max_len, kvh, d), &dev).unwrap();
    let v_pad = Tensor::randn(0f32, 1.0, (b, max_len, kvh, d), &dev).unwrap();
    let mut mask_vec = Vec::with_capacity(b * max_len);
    for &l in &lengths {
        for pos in 0..max_len {
            mask_vec.push(u8::from(pos < l));
        }
    }
    let mask = Tensor::from_vec(mask_vec, (b, max_len), &dev).unwrap();

    let (q_packed, cu_q) = pack_sequences(&q_pad, &mask).unwrap();
    let (k_packed, cu_k) = pack_sequences(&k_pad, &mask).unwrap();
    let (v_packed, _) = pack_sequences(&v_pad, &mask).unwrap();
    assert_eq!(cu_q, vec![0, 5, 14, 17, 18]);
    assert_eq!(cu_k, cu_q);

    for causal in [false, true] {
        for layout in [KvRepeatLayout::Interleaved, KvRepeatLayout::Contiguous] {
            let opts = VarlenOptions {
                causal,
                kv_repeat_layout: layout,
                alibi: true,
                ..Default::default()
            };
            let out_packed = varlen_scaled_dot_product_attention(
                &q_packed, &k_packed, &v_packed, &cu_q, &cu_k, &opts,
            )
            .unwrap();
            let out_pad = unpack_sequences(&out_packed, &cu_q, max_len).unwrap();
            assert_eq!(out_pad.dims(), &[b, max_len, h, d]);

            // Compare each sequence independently against scaled_dot_product_attention
            for (s, &len) in lengths.iter().enumerate() {
                let qs = q_pad
                    .narrow(0, s, 1)
                    .unwrap()
                    .narrow(1, 0, len)
                    .unwrap()
                    .transpose(1, 2)
                    .unwrap();
                let ks = repeat_kv_with_layout(
                    &k_pad
                        .narrow(0, s, 1)
                        .unwrap()
                        .narrow(1, 0, len)
                        .unwrap()
                        .transpose(1, 2)
                        .unwrap(),
                    h / kvh,
                    layout,
                )
                .unwrap();
                let vs = repeat_kv_with_layout(
                    &v_pad
                        .narrow(0, s, 1)
                        .unwrap()
                        .narrow(1, 0, len)
                        .unwrap()
                        .transpose(1, 2)
                        .unwrap(),
                    h / kvh,
                    layout,
                )
                .unwrap();
                let bias = attention_rs::positional::alibi_bias(h, len, len, &dev)
                    .unwrap()
                    .unsqueeze(0)
                    .unwrap();
                let ref_s =
                    scaled_dot_product_attention(&qs, &ks, &vs, None, causal, Some(&bias), None)
                        .unwrap()
                        .transpose(1, 2)
                        .unwrap()
                        .squeeze(0)
                        .unwrap();
                let got_s = out_pad
                    .narrow(0, s, 1)
                    .unwrap()
                    .squeeze(0)
                    .unwrap()
                    .narrow(0, 0, len)
                    .unwrap();
                let diff = max_abs_diff(&ref_s, &got_s);
                assert!(
                    diff < 1e-5,
                    "varlen mismatch seq {s} causal={causal} layout={layout:?}: {diff}"
                );
            }
        }
    }

    // Strict document isolation: mutating sequence 1's values causes 0.0 change in sequences 0, 2, 3
    let v_mut = {
        let mut parts = Vec::new();
        for s in 0..lengths.len() {
            let start = cu_k[s];
            let len = cu_k[s + 1] - start;
            let seg = v_packed.narrow(0, start, len).unwrap();
            parts.push(if s == 1 { (&seg * -10.0).unwrap() } else { seg });
        }
        Tensor::cat(&parts, 0).unwrap()
    };
    let opts = VarlenOptions {
        causal: true,
        logit_softclamp: Some(30.0),
        sliding_window: Some(3),
        ..Default::default()
    };
    let o1 =
        varlen_scaled_dot_product_attention(&q_packed, &k_packed, &v_packed, &cu_q, &cu_k, &opts)
            .unwrap();
    let o2 = varlen_scaled_dot_product_attention(&q_packed, &k_packed, &v_mut, &cu_q, &cu_k, &opts)
        .unwrap();
    for s in [0, 2, 3] {
        let start = cu_q[s];
        let len = cu_q[s + 1] - start;
        assert_eq!(
            max_abs_diff(
                &o1.narrow(0, start, len).unwrap(),
                &o2.narrow(0, start, len).unwrap()
            ),
            0.0,
            "cross-document leakage into sequence {s}"
        );
    }
    assert!(
        max_abs_diff(
            &o1.narrow(0, cu_q[1], cu_q[2] - cu_q[1]).unwrap(),
            &o2.narrow(0, cu_q[1], cu_q[2] - cu_q[1]).unwrap()
        ) > 1e-2
    );
}
