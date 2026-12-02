//! Parity with lucidrains' PyTorch implementations.
//!
//! Fixtures in `parity/fixtures/*.safetensors` are produced by `parity/generate.py`. Each one has the
//! PyTorch module's weights (`model.*`), its inputs, its output, and a JSON config. Here the Rust
//! module is built from those weights (any missing or misnamed parameter is an error) and its output
//! is compared with PyTorch's.
//!
//! The fixtures are generated locally and are not committed. If `parity/fixtures/` does not exist,
//! these tests are skipped (with a note on stderr), unless `PARITY_REQUIRED=1` is set, which turns the
//! missing fixtures into failures (use it in CI after running the generator).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use attention_rs::bundle;
use attention_rs::prelude::*;
use candle_core::{DType, Device, Result, Tensor};
use candle_nn::VarBuilder;
use serde_json::Value;

const ABS_TOL: f32 = 1e-5;
const REL_TOL: f32 = 1e-4;

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("parity/fixtures")
}

/// `false` (and a note on stderr) when the fixtures have not been generated and are not required.
fn fixtures_available() -> bool {
    if fixtures_dir().is_dir() {
        return true;
    }
    let required = std::env::var("PARITY_REQUIRED").is_ok_and(|v| v == "1");
    assert!(
        !required,
        "PARITY_REQUIRED=1 but {} is missing",
        fixtures_dir().display()
    );
    eprintln!(
        "skipping parity test: no fixtures (run `parity/.venv/bin/python parity/generate.py`)"
    );
    false
}

struct Fixture {
    cfg: Value,
    tensors: HashMap<String, Tensor>,
}

impl Fixture {
    fn load(name: &str) -> Fixture {
        let path = fixtures_dir().join(format!("{name}.safetensors"));
        let bytes = std::fs::read(&path)
            .unwrap_or_else(|e| panic!("{}: {e} (run parity/generate.py)", path.display()));
        let (_, meta) = safetensors::SafeTensors::read_metadata(&bytes).expect("header");
        let cfg = meta
            .metadata()
            .as_ref()
            .and_then(|m| m.get("config"))
            .expect("config metadata");
        let tensors = candle_core::safetensors::load_buffer(&bytes, &Device::Cpu).expect("tensors");
        Fixture {
            cfg: serde_json::from_str(cfg).expect("config json"),
            tensors,
        }
    }

    fn get(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }

    fn usize(&self, key: &str) -> usize {
        self.cfg[key]
            .as_u64()
            .unwrap_or_else(|| panic!("config.{key}")) as usize
    }

    fn opt_usize(&self, key: &str) -> Option<usize> {
        self.cfg
            .get(key)
            .and_then(Value::as_u64)
            .map(|v| v as usize)
    }

    fn bool(&self, key: &str) -> bool {
        self.cfg.get(key).and_then(Value::as_bool).unwrap_or(false)
    }

    /// VarBuilder over the PyTorch `state_dict` (the `model.` prefix is stripped).
    fn var_builder(&self) -> VarBuilder<'static> {
        let weights: HashMap<String, Tensor> = self
            .tensors
            .iter()
            .filter_map(|(k, v)| k.strip_prefix("model.").map(|k| (k.to_string(), v.clone())))
            .collect();
        VarBuilder::from_tensors(weights, DType::F32, &Device::Cpu)
    }
}

/// Build the Rust counterpart of the fixture's PyTorch module and run it.
/// Build the module and return its output(s): modules such as ISAB or bidirectional cross-attention
/// return a second tensor, compared against the fixture's `output2`.
fn run(fx: &Fixture) -> Result<Vec<Tensor>> {
    match fx.cfg["module"].as_str().expect("module") {
        "isab" | "bidirectional" | "segformer" | "timesformer" | "agent" | "infini"
        | "block_recurrent" | "af2_axial" | "af2_triangle_mult" | "ipa" | "af2_outer_mean"
        | "af2_evoformer" | "ipa_block" | "ipa_transformer" => run_multi(fx),
        _ => {
            let out = run_one(fx)?;
            // Residual modules are compared as `out - x` so the residual can't hide errors.
            let out = if fx.bool("subtract_input") {
                (out - fx.get("x").expect("x"))?
            } else {
                out
            };
            Ok(vec![out])
        }
    }
}

/// Modules with two outputs or non-`SelfAttention` signatures.
fn run_multi(fx: &Fixture) -> Result<Vec<Tensor>> {
    let vb = fx.var_builder();
    let (dim, heads) = (fx.usize("dim"), fx.usize("heads"));
    let x = fx.get("x").expect("x");
    match fx.cfg["module"].as_str().expect("module") {
        "isab" => {
            let isab = Isab::new(
                dim,
                heads,
                fx.opt_usize("num_latents"),
                fx.bool("latent_self_attend"),
                fx.bool("inverted_attention"),
                vb,
            )?;
            let (out, latents) = isab.forward(x, fx.get("latents"), fx.get("mask"))?;
            Ok(vec![out, latents])
        }
        "bidirectional" => {
            let attn = BidirectionalCrossAttention::new(
                dim,
                heads,
                fx.usize("dim_head"),
                fx.opt_usize("context_dim"),
                fx.bool("talking_heads"),
                fx.bool("prenorm"),
                vb,
            )?;
            let ctx = fx.get("context").expect("context");
            let (out, cout) = attn.forward(x, ctx, fx.get("mask"), fx.get("context_mask"))?;
            Ok(vec![out, cout])
        }
        "agent" => {
            let attn = AgentSelfAttention::new(
                dim,
                fx.usize("num_agent_tokens"),
                heads,
                fx.usize("dim_head"),
                fx.bool("talking_heads"),
                fx.bool("gate"),
                vb,
            )?;
            let (out, gathered) = attn.forward_with_agents(x, fx.get("mask"), None)?;
            assert_bundle_layer_matches(fx, &out)?;
            Ok(vec![out, gathered])
        }
        "infini" => {
            let attn = InfiniAttention::new(
                dim,
                heads,
                fx.usize("dim_head"),
                fx.bool("use_mem_delta_rule"),
                fx.bool("learned_delta_update"),
                vb,
            )?;
            let (out, mem) = attn.forward_segments(x, fx.usize("segment_len"), None)?;
            let mem = mem.expect("at least one segment");
            assert_bundle_layer_matches(fx, &out)?;
            Ok(vec![out, mem.kv, mem.norm])
        }
        "block_recurrent" => {
            let mut cfg = BlockRecurrentConfig::new(
                dim,
                heads,
                fx.usize("dim_head"),
                fx.usize("block_width"),
                fx.usize("num_state_vectors"),
            );
            cfg.qk_rmsnorm = fx.bool("qk_rmsnorm");
            cfg.xpos_scale_base = fx.usize("xpos_scale_base") as f64;
            let attn = BlockRecurrentAttention::new(cfg, vb)?;
            let (out, mem, states) = attn.forward_blocks(x, None, None)?;
            assert_bundle_layer_matches(fx, &out)?;
            let mut outs = vec![out, mem.expect("at least one full block")];
            outs.extend(states);
            Ok(outs)
        }
        "af2_axial" => {
            let attn = AlphaFoldAxialAttention::new(
                dim,
                heads,
                fx.usize("dim_head"),
                fx.bool("row_attn"),
                fx.bool("accept_edges"),
                fx.bool("global_query_attn"),
                vb,
            )?;
            Ok(vec![attn.forward(x, fx.get("edges"), fx.get("mask"))?])
        }
        "af2_triangle_mult" => {
            let outgoing = fx.cfg["mix"].as_str() == Some("outgoing");
            let m = TriangleMultiplicativeModule::new(dim, fx.usize("hidden_dim"), outgoing, vb)?;
            Ok(vec![m.forward(x, fx.get("mask"))?])
        }
        "ipa" => {
            let mut cfg = IpaConfig::new(dim);
            cfg.heads = heads;
            cfg.scalar_key_dim = fx.usize("scalar_key_dim");
            cfg.scalar_value_dim = fx.usize("scalar_value_dim");
            cfg.point_key_dim = fx.usize("point_key_dim");
            cfg.point_value_dim = fx.usize("point_value_dim");
            cfg.pairwise_repr_dim = fx
                .bool("pairwise")
                .then(|| fx.opt_usize("pairwise_repr_dim").unwrap_or(dim));
            let attn = InvariantPointAttention::new(cfg, vb)?;
            Ok(vec![attn.forward(
                x,
                fx.get("pairwise"),
                fx.get("rotations").expect("rotations"),
                fx.get("translations").expect("translations"),
                fx.get("mask"),
            )?])
        }
        "af2_outer_mean" => {
            let m = OuterMean::new(dim, fx.usize("hidden_dim"), vb)?;
            Ok(vec![m.forward(x, fx.get("mask"))?])
        }
        "af2_evoformer" => {
            let block = EvoformerBlock::new(
                dim,
                heads,
                fx.usize("dim_head"),
                fx.bool("global_column_attn"),
                vb,
            )?;
            let (pair, msa) = block.forward(
                x,
                fx.get("msa").expect("msa"),
                fx.get("mask"),
                fx.get("msa_mask"),
            )?;
            Ok(vec![pair, msa])
        }
        "ipa_block" | "ipa_transformer" => {
            let mut cfg = IpaConfig::new(dim);
            cfg.heads = heads;
            cfg.scalar_key_dim = 8;
            cfg.scalar_value_dim = 8;
            cfg.point_key_dim = 4;
            cfg.point_value_dim = 4;
            cfg.pairwise_repr_dim = fx.opt_usize("pairwise_repr_dim");
            let pair = fx.get("pairwise");
            if fx.cfg["module"].as_str() == Some("ipa_block") {
                let block = IpaBlock::new(cfg, 1, 3, fx.bool("post_norm"), vb)?;
                return Ok(vec![block.forward(
                    x,
                    pair,
                    fx.get("rotations").expect("rotations"),
                    fx.get("translations").expect("translations"),
                    fx.get("mask"),
                )?]);
            }
            let predict = fx.bool("predict_points");
            let t = IpaTransformer::new(cfg, fx.usize("depth"), predict, vb)?;
            let out = t.forward(x, pair, None, None)?;
            if predict {
                Ok(vec![t.predict_points(&out)?])
            } else {
                Ok(vec![out.0, out.1, out.2])
            }
        }
        "segformer" => {
            let attn = EfficientSelfAttention::new(dim, heads, fx.usize("reduction_ratio"), vb)?;
            Ok(vec![attn.forward(x)?])
        }
        "timesformer" => {
            let attn = DividedSpaceTimeAttention::new(dim, heads, fx.usize("dim_head"), vb)?;
            let axis = match fx.cfg["axis"].as_str().expect("axis") {
                "time" => DividedAxis::Time,
                "space" => DividedAxis::Space,
                other => panic!("unknown axis {other}"),
            };
            Ok(vec![attn.forward(x, fx.usize("frames"), axis)?])
        }
        other => panic!("unknown module {other}"),
    }
}

/// Single-output modules. Sequence layers are built by the library's bundle loader, the same code
/// that loads layers trained in PyTorch, so these cases test it too. The rest (cross-attention,
/// N-D inputs, recorded LSH rotations) use the typed APIs.
fn run_one(fx: &Fixture) -> Result<Tensor> {
    let vb = fx.var_builder();
    let x = fx.get("x").expect("x");
    let mask = fx.get("mask");
    let context = fx.get("context");
    match fx.cfg["module"].as_str().expect("module") {
        "mha" if fx.opt_usize("dim_context").is_some() => {
            let attn = Attention::new(bundle::attention_config(&fx.cfg)?, vb)?;
            attn.forward_with_context(x, Some(context.expect("context")), fx.get("context_mask"))
        }
        "reformer" if fx.get("rotations").is_some() => {
            let attn = LshSelfAttention::new(bundle::lsh_config(&fx.cfg)?, vb)?;
            attn.forward_with_rotations(x, mask, fx.get("rotations"))
        }
        "perceiver" if context.is_some() || fx.bool("inverted") => {
            let attn = PerceiverAttention::new(
                fx.usize("dim"),
                fx.opt_usize("dim_context"),
                fx.usize("heads"),
                fx.usize("dim_head"),
                fx.bool("queries_contribute_kv"),
                fx.bool("prenorm"),
                vb,
            )?;
            let inverted = fx.bool("inverted");
            match context {
                Some(ctx) => {
                    attn.forward_with_context(x, Some(ctx), fx.get("context_mask"), inverted)
                }
                None => attn.forward_with_context(x, None, mask, inverted),
            }
        }
        "perceiver_ar" => {
            let dim_head = fx.usize("dim_head");
            let attn = CausalPrefixAttention::new(
                fx.usize("dim"),
                fx.usize("heads"),
                dim_head,
                Some(32.max(dim_head / 2)),
                vb,
            )?;
            attn.forward(x, context.expect("context"), fx.get("context_mask"))
        }
        "axial" => {
            let dim_index = fx.cfg["dim_index"].as_i64().expect("dim_index") as isize;
            let attn = AxialAttention::new(
                fx.usize("dim"),
                fx.usize("num_dimensions"),
                fx.usize("heads"),
                None,
                dim_index,
                fx.bool("sum_axial_out"),
                vb,
            )?;
            attn.forward(x)
        }
        _ => bundle::build_self_attention(&fx.cfg, vb)?.forward(x, mask),
    }
}

/// Multi-output modules that are also sequence layers: the bundle loader's layer must give the
/// typed API's first output.
fn assert_bundle_layer_matches(fx: &Fixture, expected: &Tensor) -> Result<()> {
    let layer = bundle::build_self_attention(&fx.cfg, fx.var_builder())?;
    let got = layer.forward(fx.get("x").expect("x"), fx.get("mask"))?;
    let diff: f32 = (got - expected)?
        .abs()?
        .flatten_all()?
        .max(0)?
        .to_scalar()?;
    assert!(
        diff <= 1e-6,
        "bundle layer differs from the typed API by {diff}"
    );
    Ok(())
}

fn check(name: &str) {
    if !fixtures_available() {
        return;
    }
    let fx = Fixture::load(name);
    let got = run(&fx).unwrap_or_else(|e| panic!("{name}: {e}"));
    for (idx, got) in got.iter().enumerate() {
        let key = if idx == 0 {
            "output".to_string()
        } else {
            format!("output{}", idx + 1)
        };
        let expected = fx
            .get(&key)
            .unwrap_or_else(|| panic!("{name}: fixture has no `{key}`"));
        assert_eq!(got.dims(), expected.dims(), "{name}/{key}: shape");
        let max_abs = |t: &Tensor| -> f32 {
            t.abs()
                .and_then(|t| t.flatten_all()?.max(0)?.to_scalar())
                .unwrap()
        };
        let diff = max_abs(&(got - expected).unwrap());
        let tol = ABS_TOL + REL_TOL * max_abs(expected);
        eprintln!("{name}/{key}: max |rust - torch| = {diff:.2e} (tol {tol:.2e})");
        assert!(
            diff <= tol,
            "{name}/{key}: max abs diff {diff:e} > tol {tol:e}"
        );
    }
    // Every output stored by the generator must have been compared.
    let stored = fx
        .tensors
        .keys()
        .filter(|k| k.starts_with("output"))
        .count();
    assert_eq!(
        stored,
        got.len(),
        "{name}: fixture has {stored} outputs, Rust produced {}",
        got.len()
    );
}

macro_rules! parity_tests {
    ($($name:ident),* $(,)?) => {
        const CASES: &[&str] = &[$(stringify!($name)),*];
        $( #[test] fn $name() { check(stringify!($name)); } )*
    };
}

parity_tests!(
    mha,
    mha_causal_rotary_gqa,
    mha_causal_alibi_mqa,
    mha_full_rotary,
    mha_cross,
    mha_qk_norm,
    mha_qk_norm_groups_scale,
    mha_qk_norm_dim_scale,
    mha_mem_kv,
    mha_mem_kv_qk_norm_gqa,
    mha_zero_kv,
    mha_talking_heads,
    mha_pre_talking_heads_gqa,
    mha_sparse_topk,
    mha_sparse_topk_causal,
    mha_softclamp,
    mha_head_scale,
    mha_gate_values,
    mha_output_gate,
    mha_both_gates_cross,
    mha_attn_sink,
    mha_attn_sink_topk_talking,
    mha_t5_bias,
    mha_t5_bias_causal_mem,
    mha_dynamic_bias,
    mha_dynamic_bias_log_norm,
    memory_efficient,
    memory_efficient_causal,
    linear,
    linear_causal,
    performer,
    performer_causal,
    linformer,
    linformer_share_kv,
    nystrom,
    nystrom_mask,
    nystrom_no_residual,
    local_mha,
    local_mha_causal,
    local_mha_causal_windows,
    local_mha_padded_mask,
    fastformer,
    fastformer_rotary,
    memory_compressed,
    memory_compressed_causal,
    rela,
    rela_causal_mem_squared,
    axial_2d,
    axial_2d_channels_first,
    axial_3d_sequential,
    isab,
    isab_self_attend_inverted,
    isab_external_latents,
    bidirectional,
    bidirectional_talking_prenorm,
    segformer,
    segformer_uneven,
    timesformer_time,
    timesformer_space,
    gau,
    gau_causal_laplace_scalenorm,
    flash,
    flash_causal_rotary_shift,
    flash_per_group_laplace_scalenorm,
    long_short,
    long_short_heads,
    long_short_causal,
    h_transformer,
    h_transformer_levels_rotary,
    agent,
    agent_plain,
    taylor,
    taylor_all_options,
    mha_mla,
    mha_mla_kv_qk_norm_mem,
    mha_mla_two_rope_heads,
    infini,
    infini_delta_rule,
    infini_learned_update,
    infini_delta_learned,
    perceiver_cross,
    perceiver_cross_inverted_qkv,
    perceiver_self,
    perceiver_ar,
    perceiver_ar_partial_rotary,
    sinkhorn,
    sinkhorn_top2_local_heads,
    sinkhorn_sortcut_kv_bucket,
    sinkhorn_simple_sort,
    sinkhorn_causal,
    sinkhorn_causal_simple_local,
    routing,
    routing_causal_local_rotary_mem,
    routing_shared_qk,
    routing_causal_shared_qk_local,
    reformer,
    reformer_causal_rotary_per_head,
    reformer_mem_one_value_no_cross,
    reformer_causal_mem,
    reformer_full_attn,
    nsa,
    nsa_causal_gqa_overlap_diff_topk,
    nsa_per_head_padded,
    nsa_causal_per_head_padded,
    nsa_causal_no_selection,
    block_recurrent,
    block_recurrent_xpos_no_qk_norm,
    block_recurrent_plain_xl,
    af2_triangle_attn_row,
    af2_triangle_attn_col,
    af2_msa_row_attn,
    af2_msa_col_global_attn,
    af2_triangle_mult_outgoing,
    af2_triangle_mult_ingoing,
    ipa,
    ipa_no_pairwise,
    af2_outer_mean,
    af2_outer_mean_masked,
    af2_evoformer,
    af2_evoformer_global_column,
    ipa_block_post_norm,
    ipa_block_pre_norm,
    ipa_transformer,
    ipa_transformer_points,
);

/// Every fixture on disk must have a test, so new Python cases can't be silently skipped.
#[test]
fn every_fixture_is_tested() {
    if !fixtures_available() {
        return;
    }
    let mut on_disk: Vec<String> = std::fs::read_dir(fixtures_dir())
        .expect("fixtures dir")
        .filter_map(|e| {
            let p = e.ok()?.path();
            if p.extension()? != "safetensors" {
                return None;
            }
            Some(p.file_stem()?.to_str()?.to_string())
        })
        .filter(|name| !name.starts_with("bridge_")) // tested by tests/bridge.rs
        .collect();
    on_disk.sort();
    let mut listed: Vec<String> = CASES.iter().map(|s| s.to_string()).collect();
    listed.sort();
    assert_eq!(on_disk, listed, "fixtures on disk vs. parity_tests! list");
}
