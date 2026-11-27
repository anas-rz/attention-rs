# attention-rs

Attention mechanisms in Rust on [candle](https://github.com/huggingface/candle), ported from
[Phil Wang (lucidrains)](https://github.com/lucidrains)'s PyTorch implementations.

```rust
use attention_rs::prelude::*;
use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};

let dev = Device::Cpu;
let vm = VarMap::new();
let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);

let attn = Attention::new(
    AttentionConfig::new(512, 8, 64).causal(true).rotary(true).kv_heads(2), // GQA + RoPE
    vb.pp("attn"),
)?;
let x = Tensor::randn(0f32, 1., (2, 128, 512), &dev)?;
let y = attn.forward(&x, None)?; // (2, 128, 512)
```

Every module implements `SelfAttention::forward(x, mask)`. `x` is `(batch, seq, dim)` and `mask` is an
optional `(batch, seq)` `u8` key mask (`1` = keep). Parameter names follow lucidrains (`to_q`, `to_kv`,
`to_out`, …), so converted PyTorch checkpoints can be loaded through `VarBuilder`.

## Implemented

| Module | Paper | lucidrains repo | Causal | Mask |
|---|---|---|---|---|
| `mha::Attention` — MHA / MQA / GQA, RoPE, ALiBi, cross-attn | Vaswani '17, Shazeer '19, Ainslie '23 | `x-transformers` | ✅ | ✅ |
| `memory_efficient::MemoryEfficientAttention` (exact, chunked online softmax) | Rabe & Staats '21 | `memory-efficient-attention-pytorch` | ✅ | ✅ |
| `linear::LinearAttention` | Shen '18, Katharopoulos '20 | `linear-attention-transformer` | ✅ | ✅ |
| `performer::PerformerAttention` (FAVOR+, orthogonal random features) | Choromanski '20 | `performer-pytorch` | ✅ | ✅ |
| `linformer::LinformerAttention` | Wang '20 | `linformer` | — | — |
| `nystrom::NystromAttention` (+ iterative pinv, conv residual) | Xiong '21 | `nystrom-attention` | — | ✅ |
| `local::LocalMHA` (windowed, look-back/forward) | Beltagy '20 | `local-attention` | ✅ | ✅ |

Weight names and shapes match the PyTorch `state_dict`s, so lucidrains checkpoints load directly
through `VarBuilder` (including Performer's `fast_attention.projection_matrix` and Nyström's
Conv2d-shaped `res_conv.weight`).

### Conventions matched to lucidrains

- **GQA/MQA** repeats kv heads as `(r kvh)`: query head `i` uses kv head `i % kv_heads`, as in
  x-transformers (not the HF/Llama `i / n_rep` order).
- **RoPE in `mha::Attention`** follows x-transformers: interleaved pairs, rotating `dim_head / 2`
  features by default (`rotary_dim` changes this). `local::LocalMHA` uses local-attention's
  half-split layout, with positions counted inside each look-around window.
- **Self-attention masks in `mha::Attention`** also zero the outputs at masked query positions.

### Deliberate deviations

- **Performer, causal:** performer-pytorch stabilizes key features with a max over the whole
  sequence. Together with the `+eps` term, that lets future tokens affect past outputs. By default
  causal keys here are unshifted. `fast_attention_mut().set_causal_key_stabilizer(Stabilizer::PerSequence)`
  restores the exact PyTorch behaviour; the parity test uses it.
- **Local attention, non-multiple lengths:** keys in the autopadded tail are always masked;
  local-attention only masks them when a key mask is passed.

## Tests

`cargo test` runs two suites.

**Parity with PyTorch** ([tests/parity.rs](tests/parity.rs)): 20 fixtures generated from the
lucidrains packages. Each one loads the PyTorch weights into the Rust module, runs the same inputs,
and requires `max |rust - torch| <= 1e-5 + 1e-4 * max |torch|`. The observed differences are 1e-7 or
less. The cases cover masks, causal mode, GQA/MQA, rotary, ALiBi, cross-attention, shared kv, landmark
padding, and exact vs. whole-window local attention.

The fixtures are generated locally and git-ignored. Without them the parity tests are skipped, so
plain `cargo test` needs no Python. To generate them and run parity:

```sh
python -m venv parity/.venv
parity/.venv/bin/pip install -r parity/requirements.txt
parity/.venv/bin/python parity/generate.py            # all cases
parity/.venv/bin/python parity/generate.py mha_cross  # or selected ones
PARITY_REQUIRED=1 cargo test --test parity -- --nocapture --test-threads 1
```

`PARITY_REQUIRED=1` turns missing fixtures into failures instead of skips; use it in CI.

To add a case, add it to `CASES` in [parity/generate.py](parity/generate.py) and its name to
`parity_tests!` in `tests/parity.rs`. A guard test fails if a fixture on disk has no test.

### Parity test log

Last run: 2026-11-27, torch 2.14.0+cpu, f32 on CPU, batch 2, `dim = 32`, 4 heads × 8 dims.
Tolerance is `1e-5 + 1e-4 · max|torch|`. Result: **20 / 20 cases pass**, worst difference 4.5e-7.

| Case | Reference | max \|rust − torch\| | Tolerance | Result |
|---|---|---|---|---|
| `linear` | linear-attention-transformer 0.19.1 | 2.98e-08 | 3.03e-05 | ✅ |
| `linear_causal` | linear-attention-transformer 0.19.1 | 1.04e-07 | 8.98e-05 | ✅ |
| `linformer` | linformer 0.2.3 | 5.96e-08 | 4.61e-05 | ✅ |
| `linformer_share_kv` | linformer 0.2.3 | 8.94e-08 | 5.61e-05 | ✅ |
| `local_mha` | local-attention 1.11.2 | 5.96e-08 | 3.54e-05 | ✅ |
| `local_mha_causal` | local-attention 1.11.2 | 1.19e-07 | 1.08e-04 | ✅ |
| `local_mha_causal_windows` | local-attention 1.11.2 | 5.96e-08 | 9.04e-05 | ✅ |
| `local_mha_padded_mask` | local-attention 1.11.2 | 5.96e-08 | 4.00e-05 | ✅ |
| `memory_efficient` | memory-efficient-attention-pytorch 0.1.6 | 4.47e-08 | 2.84e-05 | ✅ |
| `memory_efficient_causal` | memory-efficient-attention-pytorch 0.1.6 | 8.94e-08 | 8.70e-05 | ✅ |
| `mha` | x-transformers 2.32.5 | 7.45e-08 | 3.57e-05 | ✅ |
| `mha_causal_alibi_mqa` | x-transformers 2.32.5 | 9.87e-08 | 8.23e-05 | ✅ |
| `mha_causal_rotary_gqa` | x-transformers 2.32.5 | 7.45e-08 | 9.63e-05 | ✅ |
| `mha_cross` | x-transformers 2.32.5 | 7.45e-08 | 4.13e-05 | ✅ |
| `mha_full_rotary` | x-transformers 2.32.5 | 1.19e-07 | 1.17e-04 | ✅ |
| `nystrom` | nystrom-attention 0.0.14 | 1.79e-07 | 8.66e-05 | ✅ |
| `nystrom_mask` | nystrom-attention 0.0.14 | 1.79e-07 | 8.15e-05 | ✅ |
| `nystrom_no_residual` | nystrom-attention 0.0.14 | 4.47e-07 | 3.92e-05 | ✅ |
| `performer` | performer-pytorch 1.1.4 | 5.96e-08 | 4.18e-05 | ✅ |
| `performer_causal` | performer-pytorch 1.1.4 | 2.38e-07 | 1.22e-04 | ✅ |

`linear-attention-transformer` was an editable install of commit `24ecf20`. The causal Performer
case runs with `Stabilizer::PerSequence` so it matches PyTorch exactly.

**Property tests** ([tests/attention.rs](tests/attention.rs)):
- memory-efficient attention gives the same result as standard attention (causal and masked);
- local attention with a full-size window gives the same result as full attention, and with a small
  window only sees its window;
- linear attention matches its quadratic form (non-causal and causal);
- FAVOR+ error goes down as more random features are added, and its features are orthogonal;
- the Moore–Penrose iteration inverts a well-conditioned matrix;
- every causal module passes a "changing future tokens doesn't change past outputs" check.

## Adding a new attention type

See [WORKFLOW.md](WORKFLOW.md).

## Roadmap

Next batches from lucidrains:

- **x-transformers attention features:** talking heads, memory key/values, QK-norm, cosine-sim
  attention, sparse top-k, gated/residual attention, attention-on-attention
- **Sparse / routing:** Reformer (LSH), Routing Transformer, Sinkhorn, BigBird / block-sparse
- **Vision:** ViT, axial attention, halo attention, Cross-ViT
- **Others:** Perceiver (latent cross-attn), Memorizing Transformers (kNN memory), Flash-style
  kernels on CUDA/Metal
