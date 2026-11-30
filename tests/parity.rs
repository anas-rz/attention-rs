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

use attention_rs::mha::RelPosBias;
use attention_rs::performer::Stabilizer;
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

/// Map the fixture's extra x-transformers kwargs (`xt`) onto `AttentionConfig`.
/// Unknown keys panic, so a case can never silently test less than it claims.
fn apply_xt_options(mut cfg: AttentionConfig, fx: &Fixture) -> AttentionConfig {
    let Some(xt) = fx.cfg.get("xt").and_then(Value::as_object) else {
        return cfg;
    };
    let as_bool = |v: &Value| v.as_bool().expect("bool");
    let as_usize = |v: &Value| v.as_u64().expect("int") as usize;
    let as_f64 = |v: &Value| v.as_f64().expect("number");
    for (key, v) in xt {
        cfg = match key.as_str() {
            "qk_norm" => cfg.qk_norm(as_bool(v)),
            "qk_norm_groups" => cfg.qk_norm_groups(as_usize(v)),
            "qk_norm_scale" => cfg.qk_norm_scale(as_f64(v)),
            "qk_norm_dim_scale" => cfg.qk_norm_dim_scale(as_bool(v)),
            "num_mem_kv" => cfg.num_mem_kv(as_usize(v)),
            "add_zero_kv" => cfg.add_zero_kv(as_bool(v)),
            "pre_talking_heads" => cfg.pre_talking_heads(as_bool(v)),
            "post_talking_heads" => cfg.post_talking_heads(as_bool(v)),
            "sparse_topk" => cfg.sparse_topk(as_usize(v)),
            // x-transformers splits this into a flag and a value; the flag alone means 50.
            "softclamp_logits" => {
                let value = xt.get("logit_softclamp_value").map(as_f64).unwrap_or(50.0);
                if as_bool(v) {
                    cfg.logit_softclamp(value)
                } else {
                    cfg
                }
            }
            "logit_softclamp_value" => cfg,
            "head_scale" => cfg.head_scale(as_bool(v)),
            "gate_values" => cfg.gate_values(as_bool(v)),
            "output_gate" => cfg.output_gate(as_bool(v)),
            "head_learned_sink" => cfg.head_learned_sink(as_bool(v)),
            // Like softclamp: a flag plus a dimension.
            "use_latent_q" if as_bool(v) => {
                cfg.latent_q(as_usize(xt.get("dim_latent_q").expect("dim_latent_q")))
            }
            "use_latent_kv" if as_bool(v) => {
                cfg.latent_kv(as_usize(xt.get("dim_latent_kv").expect("dim_latent_kv")))
            }
            "use_latent_q" | "use_latent_kv" | "dim_latent_q" | "dim_latent_kv" => cfg,
            "latent_rope_subheads" => cfg.latent_rope_subheads(as_usize(v)),
            other => panic!("x-transformers option `{other}` is not mapped in tests/parity.rs"),
        };
    }
    cfg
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

fn flash_norm(fx: &Fixture) -> FlashNorm {
    match fx.cfg["norm"].as_str().expect("norm") {
        "layer" => FlashNorm::LayerNorm,
        "scale" => FlashNorm::ScaleNorm,
        other => panic!("unknown norm {other}"),
    }
}

fn run_one(fx: &Fixture) -> Result<Tensor> {
    let vb = fx.var_builder();
    let (dim, heads) = (fx.usize("dim"), fx.usize("heads"));
    let dim_head = fx.opt_usize("dim_head").unwrap_or(dim / heads);
    let causal = fx.bool("causal");
    let x = fx.get("x").expect("x");
    let mask = fx.get("mask");

    let module = fx.cfg["module"].as_str().expect("module");
    let m: Box<dyn SelfAttention> = match module {
        "mha" => {
            let mut cfg = AttentionConfig::new(dim, heads, dim_head).causal(causal);
            if let Some(kv) = fx.opt_usize("kv_heads") {
                cfg = cfg.kv_heads(kv);
            }
            if let Some(r) = fx.opt_usize("rotary_dim") {
                cfg = cfg.rotary_dim(r);
            }
            if fx.bool("alibi") {
                cfg = cfg.alibi(true);
            }
            if let Some(rp) = fx.cfg.get("rel_pos") {
                let get = |k: &str| rp[k].as_u64().expect(k) as usize;
                let flag = |k: &str| rp[k].as_bool().expect(k);
                cfg = cfg.rel_pos(match rp["kind"].as_str().expect("kind") {
                    "t5" => RelPosBias::T5 {
                        num_buckets: get("num_buckets"),
                        max_distance: get("max_distance"),
                    },
                    "dynamic" => RelPosBias::Dynamic {
                        dim: get("dim"),
                        depth: get("depth"),
                        log_distance: flag("log_distance"),
                        norm: flag("norm"),
                    },
                    other => panic!("unknown rel_pos kind {other}"),
                });
            }
            cfg = apply_xt_options(cfg, fx);
            if let Some(dc) = fx.opt_usize("dim_context") {
                let attn = Attention::new(cfg.dim_context(dc), vb)?;
                let ctx = fx.get("context").expect("context");
                return attn.forward_with_context(x, Some(ctx), fx.get("context_mask"));
            }
            Box::new(Attention::new(cfg, vb)?)
        }
        "memory_efficient" => Box::new(MemoryEfficientAttention::new(
            dim,
            heads,
            dim_head,
            causal,
            fx.usize("q_bucket_size"),
            fx.usize("k_bucket_size"),
            vb,
        )?),
        "linear" => Box::new(LinearAttention::new(dim, heads, dim_head, causal, vb)?),
        "performer" => {
            let mut p = PerformerAttention::new(
                dim,
                heads,
                dim_head,
                Some(fx.usize("nb_features")),
                causal,
                vb,
            )?;
            // Reproduce performer-pytorch exactly (see `FastAttention::set_causal_key_stabilizer`).
            p.fast_attention_mut()
                .set_causal_key_stabilizer(Stabilizer::PerSequence);
            Box::new(p)
        }
        "linformer" => Box::new(LinformerAttention::new(
            dim,
            fx.usize("seq_len"),
            fx.usize("k"),
            heads,
            dim_head,
            fx.bool("share_kv"),
            vb,
        )?),
        "nystrom" => Box::new(NystromAttention::new(
            dim,
            heads,
            dim_head,
            fx.usize("num_landmarks"),
            fx.usize("pinv_iterations"),
            fx.bool("residual"),
            fx.usize("residual_conv_kernel"),
            vb,
        )?),
        "local_mha" => {
            let cfg = LocalAttentionConfig::new(fx.usize("window_size"), causal)
                .exact_windowsize(fx.bool("exact_windowsize"));
            Box::new(LocalMHA::new(dim, heads, dim_head, cfg, true, vb)?)
        }
        "fastformer" => Box::new(Fastformer::new(
            dim,
            heads,
            dim_head,
            fx.bool("rotary"),
            vb,
        )?),
        "memory_compressed" => Box::new(MemoryCompressedAttention::new(
            dim,
            heads,
            causal,
            fx.usize("compression_factor"),
            vb,
        )?),
        "rela" => Box::new(ReLA::new(
            dim,
            heads,
            dim_head,
            causal,
            fx.usize("num_memory_kv"),
            fx.bool("relu_squared"),
            vb,
        )?),
        "axial" => {
            let dim_index = fx.cfg["dim_index"].as_i64().expect("dim_index") as isize;
            let attn = AxialAttention::new(
                dim,
                fx.usize("num_dimensions"),
                heads,
                None,
                dim_index,
                fx.bool("sum_axial_out"),
                vb,
            )?;
            return attn.forward(x);
        }
        "gau" => Box::new(Gau::new(
            dim,
            fx.usize("query_key_dim"),
            2.0,
            fx.bool("add_residual"),
            causal,
            fx.bool("laplace"),
            flash_norm(fx),
            vb,
        )?),
        "flash" => {
            let mut cfg = FlashConfig::new(dim, fx.usize("group_size"), fx.usize("query_key_dim"));
            cfg.causal = causal;
            cfg.rotary_dim = fx.opt_usize("rotary_dim");
            cfg.norm = flash_norm(fx);
            cfg.shift_tokens = fx.bool("shift_tokens");
            cfg.laplace_attn_fn = fx.bool("laplace");
            cfg.reduce_group_non_causal_attn = fx.bool("reduce_group");
            Box::new(Flash::new(cfg, vb)?)
        }
        "long_short" => Box::new(LongShortAttention::new(
            dim,
            heads,
            dim_head,
            causal,
            fx.usize("window_size"),
            fx.usize("segment_size"),
            fx.usize("r"),
            vb,
        )?),
        "h_transformer" => Box::new(HAttention1D::new(
            dim,
            heads,
            dim_head,
            fx.usize("block_size"),
            fx.bool("rotary"),
            vb,
        )?),
        "taylor" => {
            let mut cfg = TaylorConfig::new(dim, heads, dim_head);
            cfg.one_headed_kv = fx.bool("one_headed_kv");
            cfg.rotary_emb = fx.bool("rotary_emb");
            cfg.gate_value_heads = fx.bool("gate_value_heads");
            cfg.prenorm = fx.bool("prenorm");
            cfg.shift_tokens = fx.bool("shift_tokens");
            cfg.remove_even_power_dups = fx.bool("remove_even_power_dups");
            Box::new(TaylorSeriesLinearAttn::new(cfg, vb)?)
        }
        "sinkhorn" => {
            let mut cfg =
                SinkhornConfig::new(dim, heads, dim_head, fx.usize("bucket_size"), fx.usize("n"));
            cfg.kv_bucket_size = fx.opt_usize("kv_bucket_size");
            cfg.causal = causal;
            cfg.n_sortcut = fx.usize("n_sortcut");
            cfg.use_simple_sort_net = fx.bool("simple_sort_net");
            cfg.n_local_attn_heads = fx.usize("n_local_attn_heads");
            cfg.n_top_buckets = fx.usize("n_top_buckets");
            Box::new(SinkhornSelfAttention::new(cfg, vb)?)
        }
        "routing" => {
            let mut cfg =
                RoutingConfig::new(dim, heads, dim_head, fx.usize("n"), fx.usize("window_size"));
            cfg.causal = causal;
            cfg.local_attn_heads = fx.usize("local_attn_heads");
            cfg.local_attn_window_size = fx.opt_usize("local_attn_window_size");
            cfg.local_attn_radius_blocks = fx.opt_usize("local_attn_radius_blocks").unwrap_or(1);
            cfg.num_mem_kv = fx.opt_usize("num_mem_kv").unwrap_or(0);
            cfg.shared_qk = fx.bool("shared_qk");
            cfg.rotary = fx.bool("rotary");
            Box::new(RoutingAttention::new(cfg, vb)?)
        }
        "reformer" => {
            let mut cfg = LshConfig::new(dim, heads, dim_head);
            cfg.bucket_size = fx.usize("bucket_size");
            cfg.n_hashes = fx.usize("n_hashes");
            cfg.causal = causal;
            cfg.random_rotations_per_head = fx.bool("rotations_per_head");
            cfg.attend_across_buckets = fx.bool("attend_across_buckets");
            cfg.num_mem_kv = fx.usize("num_mem_kv");
            cfg.one_value_head = fx.bool("one_value_head");
            cfg.use_full_attn = fx.bool("use_full_attn");
            cfg.rotary = fx.bool("rotary");
            let attn = LshSelfAttention::new(cfg, vb)?;
            return attn.forward_with_rotations(x, mask, fx.get("rotations"));
        }
        "nsa" => {
            let mut cfg = NsaConfig::new(
                dim,
                dim_head,
                heads,
                fx.usize("sliding_window_size"),
                fx.usize("compress_block_size"),
                fx.usize("compress_block_sliding_stride"),
                fx.usize("selection_block_size"),
                fx.usize("num_selected_blocks"),
            );
            cfg.kv_heads = fx.opt_usize("kv_heads");
            cfg.num_compressed_mem_kv = fx.opt_usize("num_compressed_mem_kv").unwrap_or(1);
            cfg.causal = causal;
            cfg.use_diff_topk = fx.bool("use_diff_topk");
            cfg.query_heads_share_selected_kv = fx
                .cfg
                .get("share_selected_kv")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            Box::new(SparseAttention::new(cfg, vb)?)
        }
        "perceiver" => {
            let attn = PerceiverAttention::new(
                dim,
                fx.opt_usize("dim_context"),
                heads,
                dim_head,
                fx.bool("queries_contribute_kv"),
                fx.bool("prenorm"),
                vb,
            )?;
            let inverted = fx.bool("inverted");
            return match fx.get("context") {
                Some(ctx) => {
                    attn.forward_with_context(x, Some(ctx), fx.get("context_mask"), inverted)
                }
                None => attn.forward_with_context(x, None, mask, inverted),
            };
        }
        "perceiver_ar" => {
            let attn =
                CausalPrefixAttention::new(dim, heads, dim_head, Some(32.max(dim_head / 2)), vb)?;
            let prefix = fx.get("context").expect("context");
            return attn.forward(x, prefix, fx.get("context_mask"));
        }
        other => panic!("unknown module {other}"),
    };
    m.forward(x, mask)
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
        .collect();
    on_disk.sort();
    let mut listed: Vec<String> = CASES.iter().map(|s| s.to_string()).collect();
    listed.sort();
    assert_eq!(on_disk, listed, "fixtures on disk vs. parity_tests! list");
}
