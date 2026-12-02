//! The PyTorch → Rust path end to end. `parity/generate.py` builds each sequence module with
//! `attention_rs_bridge.SelfAttention(config)`, runs it, and writes it with `save_bundle` to
//! `parity/fixtures/bridge_*.safetensors`. Here each bundle is loaded with [`Bundle::load`], built
//! with [`Bundle::self_attention`], and must reproduce the PyTorch output.
//!
//! Skipped without fixtures, like the parity tests (`PARITY_REQUIRED=1` makes that a failure).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use attention_rs::bundle::{Bundle, SELF_ATTENTION_MODULES};
use candle_core::{Device, Tensor};

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("parity/fixtures")
}

fn max_abs(t: &Tensor) -> f32 {
    t.abs()
        .and_then(|t| t.flatten_all()?.max(0)?.to_scalar())
        .unwrap()
}

#[test]
fn bundles_from_pytorch_reproduce_its_outputs() {
    let dir = fixtures_dir();
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map(|entries| {
            entries
                .filter_map(|e| Some(e.ok()?.path()))
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("bridge_") && n.ends_with(".safetensors"))
                })
                .collect()
        })
        .unwrap_or_default();
    if paths.is_empty() {
        let required = std::env::var("PARITY_REQUIRED").is_ok_and(|v| v == "1");
        assert!(
            !required,
            "PARITY_REQUIRED=1 but there are no bridge bundles in {}",
            dir.display()
        );
        eprintln!(
            "skipping bridge test: no bundles (run `parity/.venv/bin/python parity/generate.py`)"
        );
        return;
    }
    paths.sort();

    let mut modules = BTreeSet::new();
    for path in &paths {
        let name = path.file_stem().unwrap().to_string_lossy();
        let bundle = Bundle::load(path, &Device::Cpu).unwrap_or_else(|e| panic!("{name}: {e}"));
        modules.insert(bundle.config()["module"].as_str().unwrap().to_string());
        let layer = bundle
            .self_attention()
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let x = bundle.tensor("x").expect("x");
        let expected = bundle.tensor("output").expect("output");
        let got = layer
            .forward(x, bundle.tensor("mask"))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(got.dims(), expected.dims(), "{name}: shape");
        let diff = max_abs(&(got - expected).unwrap());
        let tol = 1e-5 + 1e-4 * max_abs(expected);
        eprintln!("{name}: max |rust - torch| = {diff:.2e} (tol {tol:.2e})");
        assert!(diff <= tol, "{name}: max abs diff {diff:e} > tol {tol:e}");
    }

    // Every module the loader supports must have a bundle.
    let missing: Vec<_> = SELF_ATTENTION_MODULES
        .iter()
        .filter(|m| !modules.contains(**m))
        .collect();
    assert!(missing.is_empty(), "no bridge bundle for {missing:?}");
}
