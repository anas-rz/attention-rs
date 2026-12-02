# Benchmarks: Rust vs. PyTorch

How fast are the Rust ports compared with the PyTorch modules they were ported from, for the same
layer, weights and input?

## Method

`bench/bench.py` does the following for each case and sequence length:

1. builds the layer in PyTorch with `attention_rs_bridge.SelfAttention(config)`;
2. saves it as a bundle with a random input and PyTorch's output;
3. times the PyTorch forward pass;
4. runs `examples/bench_layer.rs` on the same bundle. That binary loads the layer with
   `Bundle::self_attention`, **checks that its output matches PyTorch's**, and times the Rust
   forward pass.

So the two timings are for the same computation, not just the same architecture.

- **Settings.** CPU, f32, batch 1, `dim = 512`, 8 heads of 64, unless a case says otherwise.
  Times are the median of at least 5 timed runs (at least one second in total, at most 30 runs),
  after 2 warm-up runs. Model loading isn't timed.
- **Threads.** PyTorch uses `torch.set_num_threads(t)`. Rust uses `RAYON_NUM_THREADS=t`, which
  candle's CPU backend reads.
- **PyTorch** runs eagerly under `torch.inference_mode()`, using the MKL BLAS its CPU wheels ship
  with, and without `torch.compile`.
- **Rust** is a `--release` build, using candle's default CPU backend: the pure-Rust `gemm` crate,
  not MKL.
- The **whole-model** row times one forward pass of the [example language model](bridge.md#example-a-character-level-language-model)
  over its full 128-character window.

To run it yourself:

```sh
parity/.venv/bin/python bench/bench.py                       # every case, n = 256 / 1024 / 4096, 1 and 4 threads
parity/.venv/bin/python bench/bench.py --quick               # n = 256 / 1024
parity/.venv/bin/python bench/bench.py --cases mha nsa --lengths 2048 --threads 8
parity/.venv/bin/python bench/bench.py --char-lm char_lm.safetensors   # adds the whole-model rows
```

The results are written to `bench/results.json` and `bench/RESULTS.md`; the table below is the
latter.

## Summary

In every row where the outputs were compared, Rust's matched PyTorch's. Reformer's LSH rows aren't
compared, because PyTorch draws new random rotations on every call. **On this CPU, PyTorch is
faster for nearly every layer.** Rust is closest for exact attention and small models.

| Kind of layer | Rust speed vs. PyTorch (1 thread) | (4 threads) |
|---|---|---|
| Exact attention (`mha`, `mha_causal_gqa`, `memory_efficient`) | 0.7–1.3× | 0.4–1.0× |
| Whole example model (3 blocks, `dim = 128`, 128 tokens) | 0.9× | 0.8× |
| Efficient attention (linear, Performer, Linformer, Nyström, local, FLASH, H-Transformer) | 0.4–0.8× | 0.25–0.65× |
| Content-routed (Reformer, NSA) | 0.4–0.65× | 0.2–0.3× |
| Causal linear attention | 0.2–0.4× | 0.1–0.25× |

### Why PyTorch is faster here

These explanations are inferred from the measurements, not from a profiler.

- **Matrix multiply backend.** PyTorch's CPU wheels use MKL. candle's default CPU backend uses the
  pure-Rust `gemm` crate. On one thread, exact attention, which is dominated by large matrix
  multiplies, is roughly even. On four threads, PyTorch pulls ahead, so MKL scales better across
  cores here. candle has an `mkl` feature, which hasn't been tried with this crate yet.
- **Per-operation overhead.** The efficient-attention layers do many small reshapes, gathers,
  concatenations and masks rather than a few big matrix multiplies. Each candle CPU operation
  allocates a new tensor, and many need a `contiguous()` copy. The ports follow the PyTorch
  code's order of operations so the outputs match, and no layer has been optimised for speed.
- **Layers that don't use the threads.** NSA's Rust time barely changes from 1 to 4 threads
  (about 17 s at both for n = 4096), and Reformer's changes little. Their per-block and per-head
  loops run one after another, so the extra cores go unused. Causal linear attention has the
  largest gap, because of how its prefix sums are computed. These three are where optimising the
  ports would pay off most.

So Rust's advantage for serving is deployment (a single binary with no Python runtime, and a
small memory footprint), not raw CPU speed, at least until those hot spots are optimised. GPU
backends weren't measured.

### How reliable these numbers are

These numbers came from a laptop with a browser and a desktop session running, which used about
two of its eight logical CPUs. That load slows both sides, and it affects the 4-thread rows most,
since they need every physical core.

An earlier run, on a quieter machine and cut short by a suspend, was 1.3–2× faster on both sides.
Its Rust/PyTorch ratios agreed with the table below to within about ±0.15 for most 1-thread rows;
a few 4-thread rows differed by up to 3×. Treat each ratio as a rough figure, and compare kinds
of layers rather than individual rows. For precise numbers, rerun `bench/bench.py` on an idle
machine.

## Results

--8<-- "bench/RESULTS.md"
