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

/// Build the Rust counterpart of the fixture's PyTorch module and run it.
fn run(fx: &Fixture) -> Result<Tensor> {
    let vb = fx.var_builder();
    let (dim, heads, dim_head) = (fx.usize("dim"), fx.usize("heads"), fx.usize("dim_head"));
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
        other => panic!("unknown module {other}"),
    };
    m.forward(x, mask)
}

fn check(name: &str) {
    if !fixtures_available() {
        return;
    }
    let fx = Fixture::load(name);
    let expected = fx.get("output").expect("output");
    let got = run(&fx).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!(got.dims(), expected.dims(), "{name}: shape");
    let diff: f32 = (&got - expected)
        .and_then(|d| d.abs()?.flatten_all()?.max(0)?.to_scalar())
        .unwrap();
    let scale: f32 = expected
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar()
        .unwrap();
    let tol = ABS_TOL + REL_TOL * scale;
    eprintln!("{name}: max |rust - torch| = {diff:.2e} (tol {tol:.2e})");
    assert!(diff <= tol, "{name}: max abs diff {diff:e} > tol {tol:e}");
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
