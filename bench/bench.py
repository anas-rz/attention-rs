"""Benchmark attention layers: PyTorch (lucidrains) vs. Rust (attention-rs on candle), f32, CPU or GPU.

For each case and sequence length, the layer is built once in PyTorch with
`attention_rs_bridge.SelfAttention`. It is saved as a bundle, together with an input and its PyTorch
output, and then timed in PyTorch. `examples/bench_layer.rs` loads the same bundle, checks that its
output matches PyTorch's, and times the Rust forward pass. Both sides run the same weights on the
same input, with the same number of threads (`torch.set_num_threads` / `RAYON_NUM_THREADS`).

    parity/.venv/bin/python bench/bench.py                    # all cases, threads 1 and 4
    parity/.venv/bin/python bench/bench.py --quick            # short sequences only
    parity/.venv/bin/python bench/bench.py --cases mha linear --lengths 1024 --threads 4
    parity/.venv/bin/python bench/bench.py --char-lm char_lm.safetensors   # also the example model

Writes bench/results.json and bench/RESULTS.md (included in docs/benchmarks.md).

GPU (`--device cuda`): needs a CUDA build of PyTorch and builds the Rust side with `--features cuda`.
Both sides synchronize the device after every timed forward pass. Thread counts don't apply. Writes
bench/results_gpu.json and bench/RESULTS_gpu.md instead. Extra cargo arguments can be passed with
`--cargo-arg` (e.g. a `--config` patch).
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import attention_rs_bridge as bridge  # noqa: E402
from attention_rs_bridge.builders import perturb_extras  # noqa: E402

BUNDLES = Path(__file__).parent / "bundles"
DIM, HEADS, DIM_HEAD, BATCH = 512, 8, 64, 1
H = dict(dim=DIM, heads=HEADS, dim_head=DIM_HEAD)

# name -> (config, sequence lengths). Lengths are left out where the reference is impractically
# slow or the module needs a fixed length.
CASES = {
    "mha": (dict(module="mha", causal=False, rotary_dim=32, **H), None),
    "mha_causal_gqa": (dict(module="mha", causal=True, kv_heads=2, rotary_dim=32, **H), None),
    "memory_efficient": (dict(module="memory_efficient", causal=True, q_bucket_size=512, k_bucket_size=1024, **H), None),
    "linear": (dict(module="linear", causal=False, **H), None),
    "linear_causal": (dict(module="linear", causal=True, **H), None),
    "performer": (dict(module="performer", causal=False, nb_features=256, **H), None),
    "linformer": (dict(module="linformer", k=256, share_kv=False, **H), None),  # seq_len = n
    "nystrom": (dict(module="nystrom", num_landmarks=256, pinv_iterations=6, residual=True, residual_conv_kernel=33, **H), None),
    "local_mha": (dict(module="local_mha", window_size=128, causal=True, exact_windowsize=True, **H), None),
    "flash": (dict(module="flash", group_size=256, query_key_dim=128, causal=True, norm="layer", shift_tokens=False,
                   laplace=False, reduce_group=True, rotary_dim=32, dim=DIM, heads=1), None),
    "h_transformer": (dict(module="h_transformer", block_size=32, rotary=False, **H), None),
    "reformer": (dict(module="reformer", causal=False, bucket_size=64, n_hashes=4, rotations_per_head=False,
                      attend_across_buckets=True, num_mem_kv=0, one_value_head=False, use_full_attn=False,
                      rotary=False, bench_compare=False, **H), None),
    "nsa": (dict(module="nsa", causal=True, sliding_window_size=64, compress_block_size=32,
                 compress_block_sliding_stride=16, selection_block_size=64, num_selected_blocks=4, **H), None),
}
DEFAULT_LENGTHS = (256, 1024, 4096)


def config_for(cfg, n):
    cfg = dict(cfg, n=n)
    if cfg["module"] == "linformer":
        cfg["seq_len"] = n
    return cfg


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def time_torch(layer, x, min_secs, max_iters):
    with torch.inference_mode():
        for _ in range(2):
            layer(x)
        sync()
        times, start = [], time.perf_counter()
        while len(times) < max_iters and (len(times) < 5 or time.perf_counter() - start < min_secs):
            t = time.perf_counter()
            layer(x)
            sync()
            times.append((time.perf_counter() - t) * 1e3)
    return statistics.median(times), len(times)


DEVICE = "cpu"
CARGO_ARGS = []


def rust_binary(name):
    features = ["--features", "cuda"] if DEVICE == "cuda" else []
    subprocess.run(["cargo", "build", "--release", "--quiet", "--example", name, *features, *CARGO_ARGS],
                   cwd=ROOT, check=True)
    return ROOT / "target" / "release" / "examples" / name


def time_rust(binary, args, threads):
    env = dict(os.environ, RAYON_NUM_THREADS=str(threads), ATTN_DEVICE=DEVICE)
    out = subprocess.run([str(binary), *map(str, args)], env=env, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip())
    return json.loads(out.stdout.strip().splitlines()[-1])


def bench_layers(args, binary, results):
    BUNDLES.mkdir(exist_ok=True)
    for name in args.cases:
        cfg0, lengths = CASES[name]
        for n in lengths or args.lengths:
            cfg = config_for(cfg0, n)
            torch.manual_seed(0)
            layer = bridge.SelfAttention(cfg)
            perturb_extras(layer, std=0.05)  # zero-initialised extras would make some paths trivial
            layer.eval()
            x = torch.randn(BATCH, n, DIM)
            with torch.inference_mode():
                ref = layer(x)
            path = BUNDLES / f"{name}_n{n}.safetensors"
            bridge.save_bundle(path, layer, cfg, tensors={"x": x, "output": ref})
            if DEVICE == "cuda":
                layer, x = layer.to("cuda"), x.to("cuda")
            for threads in args.threads:
                torch.set_num_threads(threads)
                row = dict(case=name, module=cfg["module"], n=n, threads=threads, torch_ms=None, torch_iters=None,
                           rust_ms=None, rust_iters=None, max_diff=None, matches=None, error=None)
                try:
                    row["torch_ms"], row["torch_iters"] = time_torch(layer, x, args.min_secs, args.max_iters)
                except Exception as e:  # e.g. out of GPU memory: record it and go on
                    row["error"] = f"torch: {type(e).__name__}: {str(e).splitlines()[0][:120]}"
                if DEVICE == "cuda":
                    torch.cuda.empty_cache()  # leave the GPU memory to the Rust process
                try:
                    rust = time_rust(binary, [path, args.min_secs, args.max_iters], threads)
                    row.update(rust_ms=rust["median_ms"], rust_iters=rust["iters"], max_diff=rust["max_diff"],
                               matches=rust["matches"])
                except Exception as e:
                    row["error"] = (row["error"] + "; " if row["error"] else "") + f"rust: {str(e).splitlines()[-1][:160]}"
                results.append(row)
                where = "gpu" if DEVICE == "cuda" else f"threads={threads}"
                if row["error"]:
                    print(f"{name:18s} n={n:5d} {where}  ERROR {row['error']}", flush=True)
                    continue
                ratio = row["torch_ms"] / row["rust_ms"]
                check = {True: "match", False: "MISMATCH", None: "not compared"}[row["matches"]]
                print(f"{name:18s} n={n:5d} {where}  torch {row['torch_ms']:9.2f} ms  rust {row['rust_ms']:9.2f} ms"
                      f"  rust speed-up {ratio:5.2f}x  ({check})", flush=True)
            if DEVICE == "cuda":
                del layer, x
                torch.cuda.empty_cache()


def bench_char_lm(args, results):
    """The example model (examples/char_lm): one forward pass over a full 128-character window."""
    sys.path.insert(0, str(ROOT / "examples" / "char_lm"))
    from train import CharLM  # noqa: E402

    state, cfg, _ = bridge.load_bundle(args.char_lm)
    model = CharLM(len(cfg["vocab"]), cfg["dim"], cfg["depth"], cfg["max_len"], cfg["attention"])
    model.load_state_dict(state)
    model.eval()
    ids = torch.randint(len(cfg["vocab"]), (1, cfg["max_len"]), generator=torch.Generator().manual_seed(0))
    if DEVICE == "cuda":
        model, ids = model.to("cuda"), ids.to("cuda")
    binary = rust_binary("char_lm")
    for threads in args.threads:
        torch.set_num_threads(threads)
        torch_ms, torch_iters = time_torch(model, ids, args.min_secs, args.max_iters)
        rust = time_rust(binary, ["bench", args.char_lm, args.min_secs, args.max_iters], threads)
        results.append(dict(case="char_lm (whole model)", module=cfg["attention"]["module"], n=cfg["max_len"],
                            threads=threads, torch_ms=torch_ms, torch_iters=torch_iters, rust_ms=rust["median_ms"],
                            rust_iters=rust["iters"], max_diff=None, matches=None, error=None))
        print(f"char_lm            n={cfg['max_len']:5d} {'gpu' if DEVICE == 'cuda' else f'threads={threads}'}  torch {torch_ms:9.2f} ms  "
              f"rust {rust['median_ms']:9.2f} ms  rust speed-up {torch_ms / rust['median_ms']:5.2f}x", flush=True)


def machine():
    cpu = platform.processor()
    try:
        cpu = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    rustc = subprocess.run(["rustc", "--version"], capture_output=True, text=True).stdout.strip()
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else None
    return dict(cpu=cpu, logical_cpus=os.cpu_count(), device=DEVICE, gpu=gpu, torch=torch.__version__, rustc=rustc,
                date=time.strftime("%Y-%m-%d"), dim=DIM, heads=HEADS, dim_head=DIM_HEAD, batch=BATCH)


def write_report(results, info):
    gpu = info["device"] == "cuda"
    suffix = "_gpu" if gpu else ""
    (Path(__file__).parent / f"results{suffix}.json").write_text(json.dumps(dict(machine=info, results=results), indent=1))
    where = (f"GPU: {info['gpu']} (CUDA), host {info['cpu']}" if gpu
             else f"{info['cpu']} ({info['logical_cpus']} logical CPUs)")
    lines = [
        f"Measured {info['date']} on {where}, torch {info['torch']}, {info['rustc']}. "
        f"{'GPU' if gpu else 'CPU'}, f32, batch {info['batch']}, "
        f"`dim = {info['dim']}`, {info['heads']} heads × {info['dim_head']} (FLASH: one head). "
        "Times are medians of a forward pass. A **speed-up** above 1 means Rust is faster.",
        "",
        "| Case | Module | n | " + ("" if gpu else "Threads | ") + "PyTorch (ms) | Rust (ms) | Speed-up | Same output |",
        "|---|---|---:|" + ("" if gpu else "---:|") + "---:|---:|---:|---|",
    ]
    fmt = lambda v: "—" if v is None else f"{v:.2f}"
    for r in results:
        same = {True: "✅", False: "❌", None: "—"}[r["matches"]]
        speed = f"{r['torch_ms'] / r['rust_ms']:.2f}×" if r["torch_ms"] and r["rust_ms"] else "—"
        if r.get("error"):
            same = "error: " + r["error"].replace("|", "/")
        lines.append(f"| `{r['case']}` | `{r['module']}` | {r['n']} | " + ("" if gpu else f"{r['threads']} | ")
                     + f"{fmt(r['torch_ms'])} | {fmt(r['rust_ms'])} | {speed} | {same} |")
    (Path(__file__).parent / f"RESULTS{suffix}.md").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", nargs="*", default=list(CASES), choices=list(CASES))
    p.add_argument("--lengths", nargs="*", type=int, default=list(DEFAULT_LENGTHS))
    p.add_argument("--threads", nargs="*", type=int, default=[1, 4])
    p.add_argument("--min-secs", type=float, default=1.0)
    p.add_argument("--max-iters", type=int, default=30)
    p.add_argument("--quick", action="store_true", help="lengths 256 and 1024 only")
    p.add_argument("--char-lm", help="also time the example model from this bundle")
    p.add_argument("--no-report", action="store_true", help="don't overwrite results.json / RESULTS.md")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--cargo-arg", action="append", default=[], help="extra argument for cargo build (repeatable)")
    args = p.parse_args()
    if args.quick:
        args.lengths = [256, 1024]
    global DEVICE, CARGO_ARGS
    DEVICE, CARGO_ARGS = args.device, args.cargo_arg
    if DEVICE == "cuda":
        if not torch.cuda.is_available():
            sys.exit("--device cuda needs a CUDA build of PyTorch")
        args.threads = args.threads[:1]  # thread counts don't apply; one run per case

    results = []
    if args.cases:
        bench_layers(args, rust_binary("bench_layer"), results)
    if args.char_lm:
        bench_char_lm(args, results)
    if not args.no_report:
        write_report(results, machine())
        suffix = "_gpu" if DEVICE == "cuda" else ""
        print(f"wrote bench/results{suffix}.json and bench/RESULTS{suffix}.md")


if __name__ == "__main__":
    main()
