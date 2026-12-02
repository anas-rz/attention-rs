<div align="center">

# attention-rs

**Ship frontier attention in pure Rust on [candle](https://github.com/huggingface/candle) — in 5 minutes, not 5 months.**

38+ paper-exact architectures · 124/124 PyTorch parity (`~1e-7`) · 5 serving KV caches · CUDA FlashAttention-2 & Metal SDPA · Drag-and-drop AutoTransformer Studio + 1-click Google Colab

[![CI](https://github.com/anas-rz/attention-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/anas-rz/attention-rs/actions/workflows/ci.yml)
[![Docs](https://github.com/anas-rz/attention-rs/actions/workflows/docs.yml/badge.svg)](https://anas-rz.github.io/attention-rs/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anas-rz/attention-rs/blob/main/notebooks/auto_transformer_colab.ipynb)
[![PyTorch Parity](https://img.shields.io/badge/PyTorch_parity-124%2F124_passing_(~1e--7)-2ea44f)](https://anas-rz.github.io/attention-rs/parity-log/)
[![Tests](https://img.shields.io/badge/tests-170%2B_passing_(incl._autograd)-2ea44f)](https://anas-rz.github.io/attention-rs/testing/)
[![Rust](https://img.shields.io/badge/Rust-2024_%7C_candle_0.11-dea584)](Cargo.toml)

[**🧩 AutoTransformer Studio**](https://anas-rz.github.io/attention-rs/studio/) · [**🤖 Local CPU LLM Control (Zero Code)**](https://anas-rz.github.io/attention-rs/llm-friendly/) · [**🔬 42-Mechanism Explorer**](https://anas-rz.github.io/attention-rs/visualizer/) · [**🗺️ 28-Model Atlas**](https://anas-rz.github.io/attention-rs/models/) · [**📄 llms.txt**](llms.txt)

</div>

---

## What you get in one crate (4–6 months of ML infra, free & open-source)

| Included Deliverable | What It Solves For You | Engineering Time Saved |
|---|---|---|
| **1. Core Attention Engine (38+ architectures)** | Llama-3/4 GQA & iRoPE, Amazon Ergo 3:1 SWA+NoPE, DeepSeek-V3 MLA & NSA, Qwen3-Next Gated DeltaNet, Diff Attention, MMDiT, FlexAttention, AlphaFold2 Evoformer + 3D IPA, and 25+ lucidrains classics behind one `SelfAttention` trait. | **10–16 weeks** |
| **2. Production Serving & Kernel Kit** | 5 drop-in caches (`KvCache`, `SlidingWindowCache` + StreamingLLM sinks, zero-decompression `MlaCache`, INT8 `QuantizedKvCache`, `RecurrentCache`), vLLM COW `PagedKvPool`, ragged `varlen`, CUDA FlashAttention-2, Metal SDPA, split-K `FlashDecoding`. | **4–8 weeks** |
| **3. AutoTransformer Studio + `ATDS v1` + Local CPU LLM Control** | Drag-and-drop AutoML for Text, Image, Audio, Video & Multimodal **plus** text-only control (`examples/llm_agent.rs`, `llms.txt`, `local_llm_agent.py`) so tiny 0.5B–3B CPU LLMs (Ollama / llama.cpp / CPU Colab) can train, fine-tune, save `.safetensors`, and HTTP-serve models with zero code. | **2–4 weeks** |
| **Bonus 1 · 42-Mechanism Offline Explorer** | Zero-dependency interactive browser lab (live tokens, temperature `τ`, BertViz arcs, Compare Mode, Quiz Mode). Open [`docs/assets/attention-viz/offline.html`](docs/assets/attention-viz/offline.html) with zero server. | **Included free** |
| **Bonus 2 · 28-Model Real-World Atlas** | Live `4K–1M` KV cache simulator for Amazon Ergo 1.1T, DeepSeek-V3, Llama 3.1/4, Qwen3-Next, Gemma 3, gpt-oss, FLUX.1 & AlphaFold2 with 1-click Rust recipes ([offline HTML](docs/assets/model-atlas/offline.html)). | **Included free** |
| **Bonus 3 · Zero-Copy PyTorch → Rust Bridge** | Train any of 23 sequence modules in Python and memory-map load into Rust via `MmapBundle` in 2 lines. | **23/23 verified E2E** |

## Every reason Rust ML projects stall — eliminated

| Common Blocker | How `attention-rs` Eliminates It |
|---|---|
| *“Will numerical differences break my pretrained weights?”* | **124/124 PyTorch parity fixtures** load real PyTorch weights and verify `~1e-7` relative accuracy. |
| *“Will `F16`/`BF16` silently explode to `NaN`?”* | `F32`-accumulated softmax/online-softmax/norms + `F16`-safe clamping verified by automated mixed-precision tests. |
| *“Will `backward()` silently drop gradients?”* | Automatically switches to differentiable softmax when `track_op()` is active — verified by **central finite-difference gradient tests** across 8 core modules. |
| *“Will causal linear attention crawl on long contexts?”* | **Chunkwise parallel causal scan:** **86.6× faster than earlier Rust** and **13.9× faster than PyTorch CPU** at `n = 4096` (`160.9 ms` vs `2,237.2 ms`, `max_diff = 1.31e-6`). |
| *“What if I don’t have a local GPU or hate dataset glue code?”* | Standardized **`ATDS v1`** (`manifest.json` + `.safetensors`) + `prepare_data.py` templates + **1-click Google Colab `.ipynb`** export straight from the Studio. |
| *“Will this bloat my binary or lock me in?”* | `default-features = false` depends **only** on `candle-core` + `candle-nn`. Plain `.safetensors` weights, standard HF/lucidrains parameter names, zero library panics. |

**Zero-Risk Guarantee:** Evaluate all 3 interactive labs in **10 seconds** without installing anything · verify locally in **60 seconds** with zero Python (`cargo test`) · deploy with **zero lock-in** (plain `.safetensors` + 2 core crates).

**Parity notes & benchmarks:** Every deliberate divergence from PyTorch (including upstream bugs fixed vs. preserved for checkpoint compatibility) is documented in [Differences from PyTorch](https://anas-rz.github.io/attention-rs/deviations/), and [Benchmarks](https://anas-rz.github.io/attention-rs/benchmarks/) report full reproducible Rust vs. PyTorch timings across CPU and GPU.

## Pick your attention in 10 seconds

Bookmark this table — every mechanism below implements one clean interface and ships with tests:

| If you are building… | Reach for… | Why |
|---|---|---|
| **Llama / Mistral / Qwen / Gemma serving** | `mha::Attention` with `AttentionConfig::huggingface` + `KvCache` / `PagedKvPool` | Contiguous GQA, YaRN / NTK / Llama-3 RoPE, COW prefix sharing, FlashAttn-2 & Metal SDPA |
| **Long-context LLM with tiny KV cache** | `mha::Attention` (MLA) + `MlaCache` or `QuantizedKvCache` | Caches compressed `c_kv` with **zero-decompression matrix absorption** (or 4× smaller INT8 KV) |
| **Custom masks without custom CUDA** | `flex::flex_attention` (`BlockMask` + `ScoreMod`) | Skips empty tiles; built-in causal, sliding window, Prefix-LM, document-causal, StreamingLLM + Gemma softcap / ALiBi |
| **Noise-free retrieval / needle-in-a-haystack** | `diff_attn::DifferentialAttention` | Cancels attention noise via dual softmax subtraction (`softmax(A₁) - λ·softmax(A₂)`), with GQA + RoPE + KV cache |
| **Constant-memory linear / hybrid LLM** | `gated_delta::GatedDeltaNet`, `linear::LinearAttention`, `infini::InfiniAttention` | `O(n·d²)` chunkwise parallel prefill + `O(d²)` constant-memory decode |
| **Multimodal diffusion (SD3 / Flux / DiT)** | `mmdit::MmDitAttention` + `RotaryEmbedding2D` | Dual-stream image+text joint attention, per-stream QK-RMSNorm, exact 2D RoPE |
| **Sparse long context / packed batches** | `nsa::SparseAttention`, `varlen::varlen_scaled_dot_product_attention` | DeepSeek Native Sparse Attention (compressed + selected + sliding branches); zero-padding `cu_seqlens` |
| **Protein / 3D structure modeling** | `alphafold::EvoformerBlock`, `ipa::IpaTransformer` | Full AlphaFold2 Evoformer & SE(3)-equivariant Invariant Point Attention |
| **PyTorch research → Rust single binary** | `attention_rs_bridge` + `bundle::MmapBundle` | Train any of 23 lucidrains modules in PyTorch, memory-map load into Rust in 2 lines |

## Start in 10 seconds, 60 seconds, or 5 minutes

### 1. Zero-install (10 seconds)
Open the **[Interactive Attention Explorer](https://anas-rz.github.io/attention-rs/visualizer/)** in your browser — or open `docs/assets/attention-viz/offline.html` locally with no server and no internet.

### 2. Pure Rust sanity check (60 seconds, zero Python)
```sh
git clone https://github.com/anas-rz/attention-rs && cd attention-rs
cargo test   # runs unit, property, KV cache, PagedAttention, FlexAttention, F16/BF16, and autograd tests
```

### 3. Drop into your Rust codebase (5 minutes)

Add the crate (enable `flash-attn`, `metal`, `accelerate`, or `mkl` as needed):

```toml
[dependencies]
attention-rs = { git = "https://github.com/anas-rz/attention-rs" }
candle-core = "0.11.1"
candle-nn = "0.11.1"
```

**Recipe A — HuggingFace / Llama-3 GQA + RoPE scaling + pre-allocated KV cache:**

```rust
use attention_rs::prelude::*;
use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};

let dev = Device::Cpu;
let vm = VarMap::new();
let vb = VarBuilder::from_varmap(&vm, DType::BF16, &dev);

let attn = Attention::new(
    AttentionConfig::huggingface(512, 8, 64)
        .kv_heads(2)
        .rotary_theta(500_000.0)
        .rotary_scaling(RopeScaling::llama3(8.0, 8192)),
    vb.pp("self_attn"),
)?;

let mut cache = attn.new_cache(2048)?;
let prompt = Tensor::randn(0f32, 1., (1, 128, 512), &dev)?.to_dtype(DType::BF16)?;
let prefill = attn.forward_cached(&prompt, None, &mut cache)?; // (1, 128, 512)
let next_tok = Tensor::randn(0f32, 1., (1, 1, 512), &dev)?.to_dtype(DType::BF16)?;
let decoded = attn.forward_cached(&next_tok, None, &mut cache)?; // zero-copy in-place KV update
```

**Recipe B — Programmable FlexAttention (`BlockMask` + `ScoreMod`):**

```rust
let mask = BlockMask::document_causal(&doc_ids, 64, 64)?; // skips all cross-doc & future tiles
let mods = ChainMod(AlibiMod::new(heads), SoftcapMod::new(50.0));
let out = flex_attention(&q, &k, &v, &mask, &mods, &FlexOptions {
    kv_repeat_layout: KvRepeatLayout::Contiguous,
    scale: None,
})?;
```

Every sequence module implements `SelfAttention::forward(x, mask)`: `x` is `(batch, seq, dim)` and `mask` is an optional `(batch, seq)` `u8` keep-mask (`1` = keep). Parameter names follow lucidrains (`to_q`, `to_kv`, `to_out`, …), so converted PyTorch checkpoints load directly through `VarBuilder`.

## Implemented (38+ modules)

<!-- --8<-- [start:implemented] -->
| Module | Paper | lucidrains repo | Causal | Mask |
|---|---|---|---|---|
| `mha::Attention` — MHA / MQA / GQA (interleaved or HF/Llama contiguous), RoPE (+ Linear/NTK/YaRN/Llama-3 scaling), ALiBi, T5 and dynamic position bias, cross-attn, dropout, KV / sliding-window / INT8 / MLA-absorbed caches, hardware backend dispatch (`FlashAttn`, Metal SDPA, `FlashDecoding`), plus x-transformers options: QK-norm, memory kv, zero kv, talking heads, sparse top-k, logit soft-clamp, head scale, value/output gates, attention sinks, multi-latent attention (latent q/kv, decoupled RoPE) | Vaswani '17, Shazeer '19, Ainslie '23, DeepSeek-V2 '24 | `x-transformers` + HF | ✅ | ✅ |
| `memory_efficient::MemoryEfficientAttention` (exact, chunked online softmax) | Rabe & Staats '21 | `memory-efficient-attention-pytorch` | ✅ | ✅ |
| `linear::LinearAttention` | Shen '18, Katharopoulos '20 | `linear-attention-transformer` | ✅ | ✅ |
| `performer::PerformerAttention` (FAVOR+, orthogonal random features) | Choromanski '20 | `performer-pytorch` | ✅ | ✅ |
| `linformer::LinformerAttention` | Wang '20 | `linformer` | — | — |
| `nystrom::NystromAttention` (+ iterative pinv, conv residual) | Xiong '21 | `nystrom-attention` | — | ✅ |
| `local::LocalMHA` (windowed, look-back/forward) | Beltagy '20 | `local-attention` | ✅ | ✅ |
| `fastformer::Fastformer` (additive attention, optional rotary) | Wu '21 | `fast-transformer-pytorch` | — | ✅ |
| `memory_compressed::MemoryCompressedAttention` (strided-conv compressed kv) | Liu '18 | `memory-compressed-attention` | ✅ | ✅ |
| `rela::ReLA` (ReLU attention, gated RMSNorm) | Zhang '21 | `rela-transformer` | ✅ | ✅ |
| `axial::AxialAttention` (N-D, channels first or last) | Ho '19 | `axial-attention` | — | — |
| `isab::Isab` (induced set attention, optional inverted / self-attending latents) | Lee '19 | `isab-pytorch` | — | ✅ |
| `bidirectional::BidirectionalCrossAttention` (shared similarity, both directions) | — | `bidirectional-cross-attention` | — | ✅ |
| `segformer::EfficientSelfAttention` (spatial-reduction attention) | Xie '21 | `segformer-pytorch` | — | — |
| `timesformer::DividedSpaceTimeAttention` (time or space, with CLS) | Bertasius '21 | `TimeSformer-pytorch` | — | — |
| `flash::Gau`, `flash::Flash` (gated attention unit, mixed-chunk attention) | Hua '22 | `FLASH-pytorch` | ✅ | ✅ |
| `long_short::LongShortAttention` (local windows + dynamic global projection) | Zhu '21 | `long-short-transformer` | ✅ | ✅ |
| `h_transformer::HAttention1D` (hierarchical, non-causal) | Zhu & Soricut '21 | `h-transformer-1d` | — | ✅ |
| `agent::AgentSelfAttention` (agent tokens, talking heads, gates) | Han '23 | `agent-attention-pytorch` | — | ✅ |
| `taylor::TaylorSeriesLinearAttn` (2nd-order Taylor feature map) | Arora '24 | `taylor-series-linear-attention` | ✅ | ✅ |
| `infini::InfiniAttention` (segment attention + compressive memory, delta rule) | Munkhdalai '24 | `infini-transformer-pytorch` | ✅ | — |
| `perceiver::PerceiverAttention` (latent cross/self-attention, queries-as-kv, inverted) | Jaegle '21 | `perceiver-pytorch` | — | ✅ |
| `perceiver_ar::CausalPrefixAttention` (causal queries over a long prefix) | Hawthorne '22 | `perceiver-ar-pytorch` | ✅ | ✅ |
| `sinkhorn::SinkhornSelfAttention` (learned bucket sorting, sortcut, local heads; differentiable top-k mode) | Tay '20 | `sinkhorn-transformer` | ✅ | ✅ |
| `routing::RoutingAttention` (k-means routed clusters, shared-QK, local heads) | Roy '20 | `routing-transformer` | ✅* | ✅ |
| `reformer::LshSelfAttention` (multi-round LSH, memory kv, exact path for short inputs) | Kitaev '20 | `reformer-pytorch` | ✅* | ✅ |
| `nsa::SparseAttention` (compressed + selected + sliding-window branches, GQA, diff top-k) | Yuan '25 | `native-sparse-attention-pytorch` | ✅ | — |
| `block_recurrent::BlockRecurrentAttention` (XL memory + recurrent state vectors, xPos, shared kv head) | Hutchins '22 | `block-recurrent-transformer-pytorch` | ✅ | — |
| `alphafold::AxialAttention` (gated row/column attention, edge bias = triangle attention, MSA global column attention) | Jumper '21 | `alphafold2` | — | ✅ |
| `alphafold::TriangleMultiplicativeModule` (outgoing / ingoing triangle update) | Jumper '21 | `alphafold2` | — | ✅ |
| `ipa::InvariantPointAttention` (scalar + point + pairwise logits over rigid frames) | Jumper '21 | `invariant-point-attention` | — | ✅ |
| `alphafold::{OuterMean, PairwiseAttentionBlock, MsaAttentionBlock, FeedForward, EvoformerBlock}` (the Evoformer) | Jumper '21 | `alphafold2` | — | ✅ |
| `ipa::{IpaBlock, IpaTransformer}` (IPA + transition; iterative quaternion frame updates, point prediction) | Jumper '21 | `invariant-point-attention` | — | ✅ |
| `diff_attn::DifferentialAttention` (noise-cancelling dual-softmax, per-head RMSNorm, GQA, RoPE, KV cache) | Ye '24 (Microsoft) | — | ✅ | ✅ |
| `gated_delta::GatedDeltaNet` (Gated DeltaNet & Gated Linear Attention, data-dependent decay + delta rule, constant-memory cache) | Yang '24/'25 | — | ✅ | ✅ |
| `mmdit::MmDitAttention` (dual-stream joint multimodal attention, per-stream QK-RMSNorm, 2D RoPE) | Esser '24 (SD3 / Flux) | — | — | ✅ |
| `flex::flex_attention` (programmable `BlockMask` + composable `ScoreMod`: causal, sliding window, Prefix-LM, document-causal, StreamingLLM) | PyTorch FlexAttention | — | ✅ | ✅ |
| `paged::paged_attention` & `varlen::varlen_scaled_dot_product_attention` (PagedAttention block pool + COW prefix sharing; ragged `cu_seqlens` packed batches) | Kwon '23 (vLLM), Dao '23 | — | ✅ | ✅ |

\* Causal masking applies inside clusters/chunks, but which cluster or chunk a token lands in depends on
the whole sequence, so these are not strictly causal (see "Content-based routing" below).
<!-- --8<-- [end:implemented] -->

Weight names and shapes match the PyTorch `state_dict`s, so lucidrains checkpoints load directly
through `VarBuilder` (including Performer's `fast_attention.projection_matrix` and Nyström's
Conv2d-shaped `res_conv.weight`).

### Conventions matched to lucidrains

<!-- --8<-- [start:conventions] -->
- **GQA/MQA** repeats kv heads as `(r kvh)`: query head `i` uses kv head `i % kv_heads`, as in
  x-transformers (not the HF/Llama `i / n_rep` order).
- **RoPE in `mha::Attention`** follows x-transformers: interleaved pairs, rotating `dim_head / 2`
  features by default (`rotary_dim` changes this). `local::LocalMHA` uses local-attention's
  half-split layout, with positions counted inside each look-around window.
- **Self-attention masks in `mha::Attention`** also zero the outputs at masked query positions,
  and queries whose keys are all masked output zeros.
- **Native Sparse Attention** groups query heads per kv head as `(kv_head, group)`, unlike
  x-transformers' `(group, kv_head)`; the strategy gate's biases start at zero on a fresh `VarMap`
  (PyTorch: `[-2, -2, 2]` per head).
- **Talking-heads weights** are stored as `attend.*_softmax_talking_heads.weight` `(h, h, 1, 1)`.
  x-transformers initialises them to the identity; candle has no `dirac_` init, so a fresh `VarMap`
  gives zeros. Set them to the identity yourself when training from scratch.
<!-- --8<-- [end:conventions] -->

### Content-based routing (Sinkhorn, Routing, Reformer)

<!-- --8<-- [start:routing] -->
These match PyTorch exactly, including properties of the original designs worth knowing:

- **Masked tokens still route.** Sinkhorn's sort net, Routing's k-means assignment and Reformer's
  hashing and sorting all see every token, so changing a masked token can change which buckets or
  chunks kept tokens attend to. Masks only stop attention *to* masked keys.
- **Routing and Reformer are not strictly causal.** Each Routing centroid takes the top-`window_size`
  tokens of the whole sequence, and Reformer's chunks come from sorting the whole sequence, so future
  tokens decide which past tokens share a cluster or chunk. (Sinkhorn's causal mode is strictly
  causal and is covered by the causality test, as is Reformer's exact path for short inputs.)
- **Ties in Sinkhorn's top-k.** `torch.topk` breaks ties at an unspecified index; here the lowest index
  wins. With the simple sort net's ReLU, exact-zero ties are common after the first pick, so that
  parity case picks one bucket.
- **Reformer's hash rotations** are drawn with `torch.randn` on every call. Here they come from a
  seeded generator (`LshConfig::hash_seed`) or are passed to `forward_with_rotations`; the parity
  generator records PyTorch's and the test passes them in.
- **Routing's centroids** are an EMA-updated buffer during training; here they are loaded as fixed
  weights (`global_attn.kmeans.means`), as at inference. The commitment loss is not computed.
<!-- --8<-- [end:routing] -->

### Deliberate deviations

<!-- --8<-- [start:deviations] -->
- **Performer, causal:** performer-pytorch stabilizes key features with a max over the whole
  sequence. Together with the `+eps` term, that lets future tokens affect past outputs. By default
  causal keys here are unshifted. `fast_attention_mut().set_causal_key_stabilizer(Stabilizer::PerSequence)`
  restores the exact PyTorch behaviour; the parity test uses it.
- **Memory-compressed attention, masks:** the PyTorch key mask compares booleans the wrong way
  round, so every valid query attends only to the null key. Here a compressed block is attendable
  when any of its tokens is kept. Parity cases for this module don't use masks; a property test
  covers the masking instead.
- **ReLA with memory kv and a mask:** the PyTorch module expects the mask to already include the
  memory slots (it fails otherwise). Here the mask covers the sequence and memory slots are always
  kept.
- **Long-Short, masks with several heads:** in non-causal mode PyTorch applies the `(b, n)` mask to a
  `(b·h, n, r)` tensor without repeating it per head, so it crashes unless `heads = 1`. Here the
  mask is repeated per head. The masked parity case uses one head, and the mask-invariance property
  test covers several heads.
- **Long-Short, causal with `r > 1`:** PyTorch's causal segment mask has one column per segment, so
  it crashes for `r > 1`. Here each of a segment's `r` global tokens gets that segment's mask. The
  causal parity case uses `r = 1`.
- **Taylor-series linear attention, causal:** the PyTorch causal path needs the CUDA
  `fast-transformers` kernel. Here it is computed with prefix sums and tested against the
  non-causal module on every prefix instead of against PyTorch.
- **Multi-latent attention with `dim_context`:** x-transformers sizes `to_latent_kv` by `dim`, so
  latent kv cross-attention fails there unless `dim_context == dim`. Here it takes `dim_context`.
- **Sinkhorn, values without sortcut:** sinkhorn-transformer builds the reordered *values* from the
  reordered keys (`b_v_r = b_k_r.reshape(...)`). Here the values are reordered values; the parity
  generator patches the reference the same way.
- **Sinkhorn, causal masks with `n_top_buckets != 2`:** the PyTorch key mask always pads two null
  buckets, so it lines up with the keys only for `n_top_buckets = 2`. Here it pads `n_top_buckets`.
  The masked causal parity case uses 2.
- **Block-Recurrent, QK RMSNorm scale:** block-recurrent-transformer-pytorch sets
  `qk_rmsnorm_scale = 8`, but its `Attend` recomputes the scale as `dim_head^-0.5`, so the 8 is never
  used. The port follows what actually runs (`dim_head^-0.5`), so trained checkpoints behave the same.
- **AlphaFold2 outer-product mean with a mask:** alphafold2-pytorch takes the mean over MSA rows and
  then also divides by the masked count, so masked outer means are divided twice. The port
  reproduces this (it matters for loading trained weights); the unmasked path is a plain mean.
- **Local attention, non-multiple lengths:** keys in the autopadded tail are always masked;
  local-attention only masks them when a key mask is passed.
<!-- --8<-- [end:deviations] -->

## From PyTorch to Rust (zero-copy serving)

Train with the full Python ecosystem, then deploy as a single Rust binary with zero Python runtime.
`python/attention_rs_bridge` builds each lucidrains layer with the same `forward(x, mask)` contract
as the Rust `SelfAttention`, and `save_bundle` writes both weights and layer config into one
`.safetensors` file. On the Rust side, `Bundle::load` (eager) or `MmapBundle::load` (zero-copy
header-only mmap) rebuilds the exact layer — including optional `F16`/`BF16` casting:

```python
import attention_rs_bridge as bridge
cfg = dict(module="mha", dim=256, heads=8, dim_head=32, causal=True, rotary_dim=16)
layer = bridge.SelfAttention(cfg)          # the lucidrains module: train it as usual
bridge.save_bundle("attn.safetensors", layer, cfg)
```

```rust
// Zero-copy mmap load (no full-file copy into RAM):
let bundle = unsafe { attention_rs::bundle::MmapBundle::load("attn.safetensors", &Device::Cpu)? };
let layer = bundle.self_attention()?;      // Box<dyn SelfAttention + Send + Sync>
```

[examples/char_lm/](examples/char_lm/) trains a language model in PyTorch, verifies numerical parity,
generates incrementally with a pre-allocated `KvCache`, and serves it from Rust over HTTP. All 23
sequence modules are tested end to end from `save_bundle` through `Bundle::load` (`tests/bridge.rs`).
See the [bridge guide](https://anas-rz.github.io/attention-rs/bridge/).

## Benchmarks (verified outputs first, then timed)

Every benchmark in `bench/bench.py` runs Rust and PyTorch on the **exact same weights and inputs**,
verifying numerical agreement before timing:

- **Causal linear attention (chunkwise parallel scan):** at `n = 4096` (CPU, 4 threads, `f32`,
  `max_diff = 1.31e-6`), Rust runs in **`160.9 ms`** vs. **`13,930.3 ms`** before Phase 3
  (**86.6× faster**) and **`2,237.2 ms`** in PyTorch (**~14× faster than PyTorch CPU**). At
  `n = 1024`: **`33.0 ms`** vs. **`507.9 ms`** in PyTorch (**~15× faster**).
- **Exact GQA (`mha_causal_gqa`, `n = 1024`, 4 threads):** **`97.2 ms`** in pure Rust (down from
  `124.4 ms` via cached masks/RoPE), at parity with PyTorch MKL (`93.6 ms`).
- **Honest caveats:** On large dense `f32` eager GPU inputs without `--features flash-attn` or
  `metal`, PyTorch's fused SDPA / MKL / cuBLAS kernels remain faster than Candle's eager ops;
  see the full reproducible tables and methodology on the
  [benchmarks page](https://anas-rz.github.io/attention-rs/benchmarks/) and [bench/RESULTS.md](bench/RESULTS.md).

## Tests (170 passing)

`cargo test` runs seven verification suites — **all without Python** unless `PARITY_REQUIRED=1` is set:

1. **PyTorch numerical parity** (`tests/parity.rs` — **124/124 fixtures**, 148 outputs, `~1e-7` relative)
2. **PyTorch → Rust bundle round-trip** (`tests/bridge.rs` — all 23 sequence modules)
3. **Mathematical property tests** (`tests/attention.rs` — causality, mask invariance, SE(3) equivariance, exact agreement)
4. **Production hygiene & mixed precision** (`tests/phase1.rs` — `F16`/`BF16`, zero-copy `MmapBundle`, invalid-config `Result` errors)
5. **Serving caches & ragged batches** (`tests/phase2.rs` — `KvCache`, `SlidingWindowCache` + sinks, zero-decompression `MlaCache`, `RecurrentCache`, `varlen`, `RopeScaling`, `RotaryEmbedding2D`)
6. **Hardware dispatch, chunkwise linear & FlexAttention** (`tests/phase3.rs` — `FlashDecoding`, chunkwise scan parity, `BlockMask` + `ScoreMod`)
7. **Frontier architectures, PagedAttention & finite-difference autograd** (`tests/phase4.rs` — `PagedKvPool` COW fork, INT8 `QuantizedKvCache`, `DifferentialAttention`, `GatedDeltaNet`, `MmDitAttention`, dropout, and central finite-difference `backward()` gradient checks across 8 core modules)

**Parity with PyTorch** ([tests/parity.rs](tests/parity.rs)): 124 fixtures generated from the
lucidrains packages. Each one loads the PyTorch weights into the Rust module, runs the same inputs,
and requires `max |rust - torch| <= 1e-5 + 1e-4 * max |torch|`. The observed differences are about 1e-7
relative to the output scale. The cases cover masks, causal mode, GQA/MQA, rotary, ALiBi, cross-attention, shared kv, landmark
padding, exact vs. whole-window local attention, and each x-transformers option. Cases for
options that start at identity/zero values (talking heads, gates, scales, sinks) perturb those
parameters first, so the test can't pass just because the feature is a no-op.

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

<!-- --8<-- [start:parity-log] -->
Last run: 2026-11-27, torch 2.14.0+cpu, f32 on CPU, batch 2, `dim = 32`, 4 heads × 8 dims (unless a case
says otherwise). Tolerance is `1e-5 + 1e-4 · max|torch|`. Result: **124 / 124 cases pass**
(148 outputs compared), worst difference 1.9e-05 (on block-recurrent states of magnitude ~23, i.e. ~1e-6
relative). GAU and FLASH cases compare `out − x`,
because both layers add their input back.

| Case | Reference | max \|rust − torch\| | Tolerance | Result |
|---|---|---|---|---|
| `flash` | FLASH-pytorch 0.1.9 | 3.81e-06 | 1.68e-03 | ✅ |
| `flash_causal_rotary_shift` | FLASH-pytorch 0.1.9 | 3.34e-06 | 1.26e-03 | ✅ |
| `flash_per_group_laplace_scalenorm` | FLASH-pytorch 0.1.9 | 2.38e-07 | 6.27e-05 | ✅ |
| `gau` | FLASH-pytorch 0.1.9 | 1.19e-07 | 2.78e-05 | ✅ |
| `gau_causal_laplace_scalenorm` | FLASH-pytorch 0.1.9 | 2.98e-08 | 2.65e-05 | ✅ |
| `timesformer_space` | TimeSformer-pytorch 0.4.1 | 8.94e-08 | 6.36e-05 | ✅ |
| `timesformer_time` | TimeSformer-pytorch 0.4.1 | 1.19e-07 | 6.83e-05 | ✅ |
| `agent` | agent-attention-pytorch 0.1.7 | 1.79e-07 | 6.78e-05 | ✅ |
| `agent` (2nd output) | agent-attention-pytorch 0.1.7 | 2.38e-07 | 1.63e-04 | ✅ |
| `agent_plain` | agent-attention-pytorch 0.1.7 | 5.22e-08 | 2.95e-05 | ✅ |
| `agent_plain` (2nd output) | agent-attention-pytorch 0.1.7 | 8.94e-08 | 5.59e-05 | ✅ |
| `af2_evoformer` | alphafold2-pytorch 0.4.32 | 1.61e-06 | 4.92e-04 | ✅ |
| `af2_evoformer` (2nd output) | alphafold2-pytorch 0.4.32 | 9.54e-07 | 4.01e-04 | ✅ |
| `af2_evoformer_global_column` | alphafold2-pytorch 0.4.32 | 1.55e-06 | 3.88e-04 | ✅ |
| `af2_evoformer_global_column` (2nd output) | alphafold2-pytorch 0.4.32 | 8.34e-07 | 3.79e-04 | ✅ |
| `af2_msa_col_global_attn` | alphafold2-pytorch 0.4.32 | 1.67e-06 | 5.49e-04 | ✅ |
| `af2_msa_row_attn` | alphafold2-pytorch 0.4.32 | 3.10e-06 | 6.72e-04 | ✅ |
| `af2_outer_mean` | alphafold2-pytorch 0.4.32 | 6.68e-06 | 1.52e-03 | ✅ |
| `af2_outer_mean_masked` | alphafold2-pytorch 0.4.32 | 1.43e-06 | 7.07e-04 | ✅ |
| `af2_triangle_attn_col` | alphafold2-pytorch 0.4.32 | 3.81e-06 | 7.65e-04 | ✅ |
| `af2_triangle_attn_row` | alphafold2-pytorch 0.4.32 | 2.38e-06 | 6.77e-04 | ✅ |
| `af2_triangle_mult_ingoing` | alphafold2-pytorch 0.4.32 | 4.64e-07 | 1.68e-04 | ✅ |
| `af2_triangle_mult_outgoing` | alphafold2-pytorch 0.4.32 | 4.77e-07 | 1.57e-04 | ✅ |
| `axial_2d` | axial-attention 0.6.1 | 1.34e-07 | 9.57e-05 | ✅ |
| `axial_2d_channels_first` | axial-attention 0.6.1 | 1.49e-07 | 9.80e-05 | ✅ |
| `axial_3d_sequential` | axial-attention 0.6.1 | 2.98e-08 | 2.83e-05 | ✅ |
| `bidirectional` | bidirectional-cross-attention 0.1.0 | 8.94e-08 | 4.60e-05 | ✅ |
| `bidirectional` (2nd output) | bidirectional-cross-attention 0.1.0 | 1.19e-07 | 5.90e-05 | ✅ |
| `bidirectional_talking_prenorm` | bidirectional-cross-attention 0.1.0 | 4.77e-07 | 2.37e-04 | ✅ |
| `bidirectional_talking_prenorm` (2nd output) | bidirectional-cross-attention 0.1.0 | 7.15e-07 | 2.47e-04 | ✅ |
| `block_recurrent` | block-recurrent-transformer-pytorch 0.4.4 | 5.96e-07 | 2.58e-04 | ✅ |
| `block_recurrent` (2nd output) | block-recurrent-transformer-pytorch 0.4.4 | 4.77e-07 | 1.66e-04 | ✅ |
| `block_recurrent` (3rd output) | block-recurrent-transformer-pytorch 0.4.4 | 3.81e-06 | 1.63e-03 | ✅ |
| `block_recurrent_plain_xl` | block-recurrent-transformer-pytorch 0.4.4 | 2.38e-07 | 9.13e-05 | ✅ |
| `block_recurrent_plain_xl` (2nd output) | block-recurrent-transformer-pytorch 0.4.4 | 2.98e-07 | 1.77e-04 | ✅ |
| `block_recurrent_xpos_no_qk_norm` | block-recurrent-transformer-pytorch 0.4.4 | 3.81e-06 | 4.27e-04 | ✅ |
| `block_recurrent_xpos_no_qk_norm` (2nd output) | block-recurrent-transformer-pytorch 0.4.4 | 4.77e-07 | 2.32e-04 | ✅ |
| `block_recurrent_xpos_no_qk_norm` (3rd output) | block-recurrent-transformer-pytorch 0.4.4 | 1.91e-05 | 2.33e-03 | ✅ |
| `fastformer` | fast-transformer-pytorch 0.0.4 | 3.58e-07 | 2.45e-04 | ✅ |
| `fastformer_rotary` | fast-transformer-pytorch 0.0.4 | 3.58e-07 | 2.84e-04 | ✅ |
| `h_transformer` | h-transformer-1d 0.1.9 | 5.96e-08 | 6.19e-05 | ✅ |
| `h_transformer_levels_rotary` | h-transformer-1d 0.1.9 | 8.94e-08 | 5.15e-05 | ✅ |
| `infini` | infini-transformer-pytorch 0.2.1 | 1.79e-07 | 1.07e-04 | ✅ |
| `infini` (2nd output) | infini-transformer-pytorch 0.2.1 | 1.55e-06 | 1.31e-03 | ✅ |
| `infini` (3rd output) | infini-transformer-pytorch 0.2.1 | 3.81e-06 | 3.24e-03 | ✅ |
| `infini_delta_learned` | infini-transformer-pytorch 0.2.1 | 1.19e-07 | 1.01e-04 | ✅ |
| `infini_delta_learned` (2nd output) | infini-transformer-pytorch 0.2.1 | 9.54e-07 | 5.59e-04 | ✅ |
| `infini_delta_learned` (3rd output) | infini-transformer-pytorch 0.2.1 | 3.81e-06 | 3.02e-03 | ✅ |
| `infini_delta_rule` | infini-transformer-pytorch 0.2.1 | 1.19e-07 | 1.31e-04 | ✅ |
| `infini_delta_rule` (2nd output) | infini-transformer-pytorch 0.2.1 | 1.91e-06 | 1.05e-03 | ✅ |
| `infini_delta_rule` (3rd output) | infini-transformer-pytorch 0.2.1 | 3.81e-06 | 3.39e-03 | ✅ |
| `infini_learned_update` | infini-transformer-pytorch 0.2.1 | 3.28e-07 | 1.03e-04 | ✅ |
| `infini_learned_update` (2nd output) | infini-transformer-pytorch 0.2.1 | 9.83e-07 | 6.80e-04 | ✅ |
| `infini_learned_update` (3rd output) | infini-transformer-pytorch 0.2.1 | 3.81e-06 | 2.87e-03 | ✅ |
| `ipa` | invariant-point-attention 0.2.2 | 1.43e-06 | 3.40e-04 | ✅ |
| `ipa_block_post_norm` | invariant-point-attention 0.2.2 | 2.86e-06 | 4.24e-04 | ✅ |
| `ipa_block_pre_norm` | invariant-point-attention 0.2.2 | 1.03e-05 | 2.38e-03 | ✅ |
| `ipa_no_pairwise` | invariant-point-attention 0.2.2 | 1.43e-06 | 4.16e-04 | ✅ |
| `ipa_transformer` | invariant-point-attention 0.2.2 | 1.21e-05 | 4.55e-04 | ✅ |
| `ipa_transformer` (2nd output) | invariant-point-attention 0.2.2 | 8.34e-06 | 9.91e-04 | ✅ |
| `ipa_transformer` (3rd output) | invariant-point-attention 0.2.2 | 3.80e-06 | 1.06e-04 | ✅ |
| `ipa_transformer_points` | invariant-point-attention 0.2.2 | 4.59e-06 | 7.16e-04 | ✅ |
| `isab` | isab-pytorch 0.3.0 | 2.98e-08 | 1.59e-05 | ✅ |
| `isab` (2nd output) | isab-pytorch 0.3.0 | 1.04e-07 | 3.41e-05 | ✅ |
| `isab_external_latents` | isab-pytorch 0.3.0 | 2.98e-08 | 1.70e-05 | ✅ |
| `isab_external_latents` (2nd output) | isab-pytorch 0.3.0 | 1.34e-07 | 4.34e-05 | ✅ |
| `isab_self_attend_inverted` | isab-pytorch 0.3.0 | 4.10e-08 | 1.71e-05 | ✅ |
| `isab_self_attend_inverted` (2nd output) | isab-pytorch 0.3.0 | 1.49e-07 | 3.79e-05 | ✅ |
| `linear` | linear-attention-transformer 0.19.1 | 1.49e-08 | 3.01e-05 | ✅ |
| `linear_causal` | linear-attention-transformer 0.19.1 | 1.19e-07 | 8.45e-05 | ✅ |
| `linformer` | linformer 0.2.3 | 6.71e-08 | 5.00e-05 | ✅ |
| `linformer_share_kv` | linformer 0.2.3 | 8.94e-08 | 7.17e-05 | ✅ |
| `local_mha` | local-attention 1.11.2 | 8.94e-08 | 4.03e-05 | ✅ |
| `local_mha_causal` | local-attention 1.11.2 | 8.94e-08 | 8.09e-05 | ✅ |
| `local_mha_causal_windows` | local-attention 1.11.2 | 7.45e-08 | 8.74e-05 | ✅ |
| `local_mha_padded_mask` | local-attention 1.11.2 | 6.71e-08 | 3.87e-05 | ✅ |
| `long_short` | long-short-transformer 0.0.5 | 2.38e-07 | 1.18e-04 | ✅ |
| `long_short_causal` | long-short-transformer 0.0.5 | 2.98e-07 | 1.58e-04 | ✅ |
| `long_short_heads` | long-short-transformer 0.0.5 | 2.38e-07 | 1.04e-04 | ✅ |
| `memory_compressed` | memory-compressed-attention 0.0.7 | 1.79e-07 | 7.54e-05 | ✅ |
| `memory_compressed_causal` | memory-compressed-attention 0.0.7 | 2.38e-07 | 9.46e-05 | ✅ |
| `memory_efficient` | memory-efficient-attention-pytorch 0.1.6 | 5.96e-08 | 3.54e-05 | ✅ |
| `memory_efficient_causal` | memory-efficient-attention-pytorch 0.1.6 | 8.94e-08 | 9.34e-05 | ✅ |
| `nsa` | native-sparse-attention-pytorch 0.2.3 | 1.79e-07 | 7.25e-05 | ✅ |
| `nsa_causal_gqa_overlap_diff_topk` | native-sparse-attention-pytorch 0.2.3 | 2.09e-07 | 9.23e-05 | ✅ |
| `nsa_causal_no_selection` | native-sparse-attention-pytorch 0.2.3 | 2.98e-07 | 1.44e-04 | ✅ |
| `nsa_causal_per_head_padded` | native-sparse-attention-pytorch 0.2.3 | 1.79e-07 | 7.77e-05 | ✅ |
| `nsa_per_head_padded` | native-sparse-attention-pytorch 0.2.3 | 1.19e-07 | 5.43e-05 | ✅ |
| `nystrom` | nystrom-attention 0.0.14 | 1.79e-07 | 9.00e-05 | ✅ |
| `nystrom_mask` | nystrom-attention 0.0.14 | 1.49e-07 | 7.11e-05 | ✅ |
| `nystrom_no_residual` | nystrom-attention 0.0.14 | 3.65e-07 | 3.99e-05 | ✅ |
| `perceiver_ar` | perceiver-ar-pytorch 0.0.10 | 1.19e-07 | 6.30e-05 | ✅ |
| `perceiver_ar_partial_rotary` | perceiver-ar-pytorch 0.0.10 | 1.19e-07 | 4.44e-05 | ✅ |
| `perceiver_cross` | perceiver-pytorch 0.11.0 | 7.45e-08 | 4.19e-05 | ✅ |
| `perceiver_cross_inverted_qkv` | perceiver-pytorch 0.11.0 | 1.19e-07 | 4.60e-05 | ✅ |
| `perceiver_self` | perceiver-pytorch 0.11.0 | 5.96e-08 | 4.55e-05 | ✅ |
| `performer` | performer-pytorch 1.1.4 | 6.71e-08 | 4.94e-05 | ✅ |
| `performer_causal` | performer-pytorch 1.1.4 | 1.49e-07 | 1.04e-04 | ✅ |
| `reformer` | reformer-pytorch 1.4.4 | 1.19e-07 | 1.16e-04 | ✅ |
| `reformer_causal_mem` | reformer-pytorch 1.4.4 | 1.19e-07 | 1.36e-04 | ✅ |
| `reformer_causal_rotary_per_head` | reformer-pytorch 1.4.4 | 1.19e-07 | 1.51e-04 | ✅ |
| `reformer_full_attn` | reformer-pytorch 1.4.4 | 5.96e-08 | 6.51e-05 | ✅ |
| `reformer_mem_one_value_no_cross` | reformer-pytorch 1.4.4 | 1.79e-07 | 1.19e-04 | ✅ |
| `rela` | rela-transformer 0.0.7 | 2.38e-07 | 1.04e-04 | ✅ |
| `rela_causal_mem_squared` | rela-transformer 0.0.7 | 4.77e-07 | 1.42e-04 | ✅ |
| `routing` | routing-transformer 1.6.1 | 8.94e-08 | 5.11e-05 | ✅ |
| `routing_causal_local_rotary_mem` | routing-transformer 1.6.1 | 1.19e-07 | 1.21e-04 | ✅ |
| `routing_causal_shared_qk_local` | routing-transformer 1.6.1 | 1.19e-07 | 1.08e-04 | ✅ |
| `routing_shared_qk` | routing-transformer 1.6.1 | 8.94e-08 | 8.65e-05 | ✅ |
| `segformer` | segformer-pytorch 0.0.6 | 1.19e-07 | 5.04e-05 | ✅ |
| `segformer_uneven` | segformer-pytorch 0.0.6 | 2.83e-07 | 6.35e-05 | ✅ |
| `sinkhorn` | sinkhorn-transformer 0.11.4 | 5.96e-08 | 5.04e-05 | ✅ |
| `sinkhorn_causal` | sinkhorn-transformer 0.11.4 | 1.49e-07 | 1.16e-04 | ✅ |
| `sinkhorn_causal_simple_local` | sinkhorn-transformer 0.11.4 | 1.19e-07 | 1.26e-04 | ✅ |
| `sinkhorn_simple_sort` | sinkhorn-transformer 0.11.4 | 1.19e-07 | 6.44e-05 | ✅ |
| `sinkhorn_sortcut_kv_bucket` | sinkhorn-transformer 0.11.4 | 1.49e-08 | 2.76e-05 | ✅ |
| `sinkhorn_top2_local_heads` | sinkhorn-transformer 0.11.4 | 7.45e-08 | 5.38e-05 | ✅ |
| `taylor` | taylor-series-linear-attention 0.2.0 | 7.45e-08 | 4.11e-05 | ✅ |
| `taylor_all_options` | taylor-series-linear-attention 0.2.0 | 4.47e-08 | 2.69e-05 | ✅ |
| `mha` | x-transformers 2.32.5 | 7.45e-08 | 3.57e-05 | ✅ |
| `mha_attn_sink` | x-transformers 2.32.5 | 8.94e-08 | 5.12e-05 | ✅ |
| `mha_attn_sink_topk_talking` | x-transformers 2.32.5 | 2.38e-07 | 8.56e-05 | ✅ |
| `mha_both_gates_cross` | x-transformers 2.32.5 | 2.98e-08 | 2.88e-05 | ✅ |
| `mha_causal_alibi_mqa` | x-transformers 2.32.5 | 9.87e-08 | 8.23e-05 | ✅ |
| `mha_causal_rotary_gqa` | x-transformers 2.32.5 | 7.45e-08 | 9.63e-05 | ✅ |
| `mha_cross` | x-transformers 2.32.5 | 7.45e-08 | 4.13e-05 | ✅ |
| `mha_dynamic_bias` | x-transformers 2.32.5 | 8.94e-08 | 8.24e-05 | ✅ |
| `mha_dynamic_bias_log_norm` | x-transformers 2.32.5 | 8.94e-08 | 3.35e-05 | ✅ |
| `mha_full_rotary` | x-transformers 2.32.5 | 1.19e-07 | 1.17e-04 | ✅ |
| `mha_gate_values` | x-transformers 2.32.5 | 5.96e-08 | 5.15e-05 | ✅ |
| `mha_head_scale` | x-transformers 2.32.5 | 7.45e-08 | 1.07e-04 | ✅ |
| `mha_mem_kv` | x-transformers 2.32.5 | 8.94e-08 | 9.63e-05 | ✅ |
| `mha_mem_kv_qk_norm_gqa` | x-transformers 2.32.5 | 5.96e-08 | 3.30e-05 | ✅ |
| `mha_mla` | x-transformers 2.32.5 | 3.58e-07 | 2.11e-04 | ✅ |
| `mha_mla_kv_qk_norm_mem` | x-transformers 2.32.5 | 4.17e-07 | 1.49e-04 | ✅ |
| `mha_mla_two_rope_heads` | x-transformers 2.32.5 | 2.38e-07 | 1.29e-04 | ✅ |
| `mha_output_gate` | x-transformers 2.32.5 | 3.73e-08 | 2.68e-05 | ✅ |
| `mha_pre_talking_heads_gqa` | x-transformers 2.32.5 | 1.49e-07 | 8.43e-05 | ✅ |
| `mha_qk_norm` | x-transformers 2.32.5 | 2.38e-07 | 1.26e-04 | ✅ |
| `mha_qk_norm_dim_scale` | x-transformers 2.32.5 | 5.96e-08 | 9.13e-05 | ✅ |
| `mha_qk_norm_groups_scale` | x-transformers 2.32.5 | 2.09e-07 | 1.02e-04 | ✅ |
| `mha_softclamp` | x-transformers 2.32.5 | 5.96e-08 | 9.61e-05 | ✅ |
| `mha_sparse_topk` | x-transformers 2.32.5 | 1.49e-07 | 7.59e-05 | ✅ |
| `mha_sparse_topk_causal` | x-transformers 2.32.5 | 1.79e-07 | 1.03e-04 | ✅ |
| `mha_t5_bias` | x-transformers 2.32.5 | 1.64e-07 | 6.86e-05 | ✅ |
| `mha_t5_bias_causal_mem` | x-transformers 2.32.5 | 1.49e-07 | 1.58e-04 | ✅ |
| `mha_talking_heads` | x-transformers 2.32.5 | 1.49e-07 | 1.50e-04 | ✅ |
| `mha_zero_kv` | x-transformers 2.32.5 | 1.19e-07 | 6.48e-05 | ✅ |

`linear-attention-transformer` was an editable install of commit `24ecf20`. The AlphaFold2 cases
execute just the attention class definitions from `alphafold2_pytorch/alphafold2.py`, since importing
the package needs sidechainnet and pytorch3d. The `IPATransformer` cases replace pytorch3d's two
quaternion helpers (no pip wheels here) with the standard formulas in `install_pytorch3d_stand_in`;
the Rust helpers are additionally checked against the rotation algebra by a property test. The Fastformer and
Long-Short cases wrap rotary-embedding-torch to drop the `cache_key` argument those packages still
pass (removed in rotary-embedding-torch 0.9). The causal Performer
case runs with `Stabilizer::PerSequence` so it matches PyTorch exactly.
<!-- --8<-- [end:parity-log] -->

**Property tests** ([tests/attention.rs](tests/attention.rs)):
<!-- --8<-- [start:property-tests] -->
- memory-efficient attention gives the same result as standard attention (causal and masked);
- local attention with a full-size window gives the same result as full attention, and with a small
  window only sees its window;
- linear attention matches its quadratic form (non-causal and causal);
- FAVOR+ error goes down as more random features are added, and its features are orthogonal;
- the Moore–Penrose iteration inverts a well-conditioned matrix;
- every causal module passes a "changing future tokens doesn't change past outputs" check, split at
  several points including ones inside blocks
  (Infini-attention also across segments, Perceiver AR with a fixed prefix);
- Perceiver cross-attention (all four queries-as-kv / inverted combinations) and Perceiver AR
  ignore masked context / prefix tokens;
- Invariant Point Attention is unchanged by a global rigid motion of all frames (and does change when
  one frame moves);
- the quaternion helpers give orthonormal det +1 matrices and compose rotations;
- Infini-attention and block-recurrent attention run in two calls, with their memory/state passed
  along, equal one call;
- for every module with masks (including ISAB and bidirectional cross-attention), changing masked
  tokens doesn't change the outputs at kept positions (except the content-routed modules, see above);
<!-- --8<-- [end:property-tests] -->

## Adding a new attention type

See [WORKFLOW.md](WORKFLOW.md).

## Roadmap

**Shipped (Phases 1–4):**
- ✅ **Production hygiene:** zero library `unwrap()`/`assert!` panics, `F16`/`BF16` mixed-precision hardening, bounded mask/RoPE/ALiBi caches, zero-copy `MmapBundle`, CI workflow
- ✅ **Serving & ecosystem:** HuggingFace/Llama contiguous GQA, YaRN/NTK/Llama-3 RoPE scaling, 2D RoPE, `KvCache`, `SlidingWindowCache` + StreamingLLM sinks, zero-decompression `MlaCache`, `RecurrentCache`, ragged `varlen`
- ✅ **Kernels & programmable attention:** CUDA FlashAttention-2 (`--features flash-attn`), Apple Metal fused SDPA (`--features metal`), split-K `FlashDecoding`, chunkwise parallel causal linear scan (**86.6×** speedup), FlexAttention `BlockMask` + `ScoreMod`
- ✅ **Frontier serving & training:** vLLM `PagedKvPool` with COW prefix sharing, INT8 `QuantizedKvCache`, `DifferentialAttention`, `GatedDeltaNet` & GLA, `MmDitAttention`, dropout + finite-difference verified autograd, and the 41-mechanism offline Attention Explorer

**Next up:**
- **Custom fused GPU kernels:** fused CUDA/Metal kernels for paged KV decode, MLA absorbed decode, and FlashAttention-3 (Hopper FP8)
- **Lower-bit KV caches:** FP8 / INT4 asymmetric KV cache quantization
- **Publishing:** `crates.io` release once `candle` 0.11 stabilizes its upstream API
- **Additional architectures:** Cross-ViT, Halo Attention, Ring Attention (distributed sequence parallelism)
