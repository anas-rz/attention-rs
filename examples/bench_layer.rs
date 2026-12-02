//! Time one layer from a bundle written by `bench/bench.py` (the Rust half of the benchmark).
//!
//! The bundle holds the layer config, its weights, an input `x` and PyTorch's `output` for it. The
//! layer is built with `Bundle::self_attention`, its output is checked against PyTorch's, then the
//! forward pass is timed. Prints one JSON line. Threads: `RAYON_NUM_THREADS`.
//!
//! `ATTN_DEVICE=cuda` runs on the first CUDA GPU (build with `--features cuda`); each timed forward
//! pass then ends with a device synchronize, so the time covers the GPU work, not just the launch.
//!
//! ```sh
//! RAYON_NUM_THREADS=4 cargo run --release --example bench_layer -- bench/bundles/mha_n1024.safetensors
//! ATTN_DEVICE=cuda cargo run --release --features cuda --example bench_layer -- bench/bundles/mha_n1024.safetensors
//! ```

use std::time::Instant;

use attention_rs::bundle::Bundle;
use candle_core::{Device, Result, Tensor};
use serde_json::json;

fn max_abs(t: &Tensor) -> Result<f32> {
    t.abs()?.flatten_all()?.max(0)?.to_scalar()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let Some(path) = args.get(1) else {
        eprintln!("usage: bench_layer <bundle.safetensors> [min_seconds] [max_iters]");
        std::process::exit(2);
    };
    let min_secs: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let max_iters: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(50);

    let device = match std::env::var("ATTN_DEVICE").as_deref() {
        Ok("cuda") => Device::new_cuda(0)?,
        _ => Device::Cpu,
    };
    let bundle = Bundle::load(path, &device)?;
    let layer = bundle.self_attention()?;
    let x = bundle.tensor("x").expect("x");
    let mask = bundle.tensor("mask");

    // Same computation as PyTorch? (Skipped for configs with run-to-run randomness, e.g. LSH.)
    let out = layer.forward(x, mask)?;
    let compare = bundle.config()["bench_compare"].as_bool().unwrap_or(true);
    let (max_diff, tol) = match (compare, bundle.tensor("output")) {
        (true, Some(expected)) => {
            let diff = max_abs(&(&out - expected)?)?;
            (Some(diff), Some(1e-5 + 1e-4 * max_abs(expected)?))
        }
        _ => (None, None),
    };

    // Warm up, then time until both `min_secs` and 5 iterations have passed (at most `max_iters`).
    for _ in 0..2 {
        layer.forward(x, mask)?;
    }
    device.synchronize()?;
    let mut times = Vec::new();
    let start = Instant::now();
    while times.len() < max_iters && (times.len() < 5 || start.elapsed().as_secs_f64() < min_secs) {
        let t = Instant::now();
        let y = layer.forward(x, mask)?;
        device.synchronize()?;
        drop(y);
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);
    let median = times[times.len() / 2];
    println!(
        "{}",
        json!({
            "median_ms": median,
            "iters": times.len(),
            "threads": candle_core::utils::get_num_threads(),
            "device": if device.is_cuda() { "cuda" } else { "cpu" },
            "max_diff": max_diff,
            "tol": tol,
            "matches": max_diff.zip(tol).map(|(d, t)| d <= t),
        })
    );
    Ok(())
}
