# Attention implementations to port

Candidates from Phil Wang's ([lucidrains](https://github.com/lucidrains)) repositories. Repo names
come from his public GitHub repos (snapshot 2026-11-27, 365 non-fork repos). The x-transformers options
come from the `Attention` constructor in x-transformers 2.32.5.

**Effort:** 🟢 small (a few ops on top of existing code) · 🟡 medium (new algorithm, fits the
`SelfAttention` trait) · 🔴 large (extra state, sorting/clustering/kNN, multi-device, or a whole architecture)

**Status:** ✅ done · blank = to do

---

## 0. Done

| | Name | Repo | Notes |
|---|---|---|---|
| ✅ | Multi-head / MQA / GQA + RoPE + ALiBi | `x-transformers` | `mha::Attention` |
| ✅ | Memory-efficient attention | `memory-efficient-attention-pytorch` | `memory_efficient` |
| ✅ | Linear attention | `linear-attention-transformer` | `linear` |
| ✅ | Performer (FAVOR+) | `performer-pytorch` | `performer` |
| ✅ | Linformer | `linformer` | `linformer` |
| ✅ | Nyström attention | `nystrom-attention` | `nystrom` |
| ✅ | Local / sliding-window attention | `local-attention` | `local` |

---

## 1. x-transformers attention options (extend `mha::Attention`)

The cheapest wins: each one is a flag on the module we already have, and the parity harness already
drives `x_transformers.Attention`. The flag names are x-transformers' constructor arguments.

| | Feature | x-transformers flag(s) | What it does | Effort |
|---|---|---|---|---|
| ✅ | Talking-heads attention | `pre_talking_heads`, `post_talking_heads` | Mix attention logits / weights across heads with a learned matrix | 🟢 |
| ✅ | Per-head output scale | `head_scale` | Learned scale per head on the output | 🟢 |
| ✅ | Memory key/values | `num_mem_kv` | Learned key/value slots prepended to every sequence | 🟢 |
| ✅ | Zero key/value | `add_zero_kv` | Prepend an all-zero kv so a query can attend to "nothing" | 🟢 |
| ✅ | QK-norm / cosine-sim attention | `qk_norm`, `qk_norm_scale`, `qk_norm_groups`, `qk_norm_dim_scale` | L2-normalise q and k, use a fixed or learned temperature | 🟢 |
| | QK RMSNorm | `qk_rmsnorm`, `k_rmsnorm`, `value_rmsnorm` | Per-head RMSNorm on q / k / v | 🟢 |
| ✅ | Logit soft-clamping | `softclamp_logits`, `logit_softclamp_value` | `tanh` soft cap on attention logits (Gemma 2 style) | 🟢 |
| ✅ | Sparse top-k attention | `sparse_topk`, `sparse_topk_straight_through` | Keep only the top-k logits per query | 🟢 |
| | Sigmoid attention | `sigmoid` | Replace softmax with an element-wise sigmoid | 🟢 |
| | Gumbel-softmax attention | `gumbel_softmax`, `gumbel_softmax_temp`, `gumbel_softmax_hard` | Stochastic (optionally hard) attention | 🟢 |
| | Hard attention | `hard` | One-hot (argmax) attention | 🟢 |
| | Max attend past | `max_attend_past` | Mask keys further back than N positions | 🟢 |
| ✅ | Value gating (per-dim, full rank; headwise / low-rank not yet) | `gate_values`, `gate_value_heads`, `gate_values_headwise`, `gate_values_rank` | Sigmoid gate on the attention output, per head | 🟢 |
| ✅ | Output gating (per-dim, full rank; headwise / low-rank not yet) | `output_gate`, `output_gate_headwise`, `output_gate_rank` | Gate on the projected output | 🟢 |
| | SwiGLU values | `swiglu_values` | SwiGLU applied to values | 🟢 |
| | Attention on attention | `on_attn` | GLU over output + query (also: repo `AoA-pytorch`) | 🟢 |
| | Value residual learning | `learned_value_residual_mix` | Mix first-layer values into later layers | 🟢 |
| | Residual attention (RealFormer) | `prev_attn` forward arg | Add the previous layer's attention logits | 🟢 |
| ✅ | Attention sinks (`head_learned_sink` only) | `head_learned_sink*` | Learned per-head sink logit | 🟢 |
| | Selective attention | `selective` | Tokens can reduce attention to later tokens | 🟡 |
| | LASER attention | `laser`, `laser_softclamp_value` | Attention over exponentiated values (log-space output) | 🟡 |
| | Data-dependent ALiBi (Forgetting Transformer) | `data_dependent_alibi*` | Learned, input-dependent decay bias | 🟡 |
| | Contextual position encoding (CoPE) | `use_cope`, `cope_*` | Positions counted by gates instead of token index | 🟡 |
| ✅ | T5 relative position bias | `RelativePositionBias` | Bucketed learned relative bias | 🟢 |
| ✅ | Dynamic position bias | `DynamicPositionBias` | MLP over relative distance → bias | 🟢 |
| | Relative projection bias | `use_rel_proj_pos_bias`, `rel_proj_*` | Distance-basis relative bias | 🟡 |
| | Polar positional embedding | `PolarEmbedding` (also repo `PoPE-pytorch`) | Polar-coordinate alternative to RoPE | 🟡 |
| | Partial-head / q-k-v-o RoPE | `rotate_num_heads`, `qkvo_rope` | RoPE on a subset of heads; rotate v and o too | 🟢 |
| | xPos rotary | `RotaryEmbedding(use_xpos=True)` | Length-extrapolating scaled RoPE | 🟢 |
| | RoPE interpolation / NTK rescale | `interpolation_factor`, `base_rescale_factor` | Context-length extension | 🟢 |
| ✅ | Multi-latent attention (DeepSeek MLA) | `use_latent_q`, `use_latent_kv`, `dim_latent_*`, `latent_rope_subheads` | Low-rank compressed q / kv with decoupled RoPE | 🟡 |
| | Hybrid attention + RNN | `hybrid_module`, `hybrid_learned_mix` | Run a recurrent module alongside attention and mix | 🟡 |
| | Attention pooling | `AttentionPool` | Learned-query pooling over a sequence | 🟢 |
| | Shift tokens | `ShiftTokens` | Token shifting before attention | 🟢 |
| | Paged attention | `paged_attention.py` | Block-paged KV cache for decoding | 🔴 |

---

## 2. Efficient / long-context self-attention

| | Name | Repo | What it is | Effort |
|---|---|---|---|---|
| ✅ | Reformer (LSH attention) | `reformer-pytorch` | Hash queries/keys into buckets and attend within them; reversible layers | 🔴 |
| ✅ | Routing Transformer | `routing-transformer` | Online k-means clusters tokens; attend within clusters | 🔴 |
| ✅ | Sinkhorn attention | `sinkhorn-transformer` | Learned soft sorting of blocks, then block-local attention | 🔴 |
| ✅ | H-Transformer-1D (non-causal; causal not yet) | `h-transformer-1d` | Hierarchical (multi-resolution) attention, linear cost | 🟡 |
| ✅ | Long-Short Transformer | `long-short-transformer` | Local window + dynamic low-rank global projection | 🟡 |
| ✅ | FLASH / Gated Attention Unit | `FLASH-pytorch` | GAU with mixed chunk attention ("Transformer Quality in Linear Time") | 🟡 |
| ✅ | Fastformer (additive attention) | `fast-transformer-pytorch` | Global query/key vectors via additive attention | 🟢 |
| ✅ | Memory-compressed attention | `memory-compressed-attention` | Strided conv compresses keys/values | 🟢 |
| ✅ | Native Sparse Attention (DeepSeek) | `native-sparse-attention-pytorch` | Compressed + selected + sliding-window branches | 🔴 |
| ✅ | Taylor-series linear attention | `taylor-series-linear-attention` | 2nd-order Taylor feature map for exp | 🟡 |
| ✅ | Agent attention | `agent-attention-pytorch` | Small set of agent tokens mediates q→k | 🟡 |
| | Kronecker attention | `kronecker-attention-pytorch` | Attention over Kronecker-factored 2-D inputs | 🟡 |
| | CoLT5 conditional attention | `CoLT5-attention` | Router picks heavy tokens for full attention | 🟡 |
| | Mixture of attention | `mixture-of-attention` | Route tokens to different attention experts | 🟡 |
| | Coordinate-descent attention | `coordinate-descent-attention` | Differentiable top-k via coordinate descent | 🟡 |
| ✅ | ReLA (rectified linear attention) | `rela-transformer` | ReLU instead of softmax, plus normalisation | 🟢 |
| | All-normalization transformer | `all-normalization-transformer` | Softmax replaced with normalisation | 🟢 |
| | Mega | `Mega-pytorch` | Single-head gated attention + multi-headed EMA | 🟡 |
| | Lookahead keys attention | `lookahead-keys-attention` | Causal attention where keys can see ahead | 🟡 |
| | Flash cosine-sim attention | `flash-cosine-sim-attention` | Fused cosine-sim attention (port the algorithm, not the CUDA) | 🟡 |
| | Flash attention (tiled + backward) | `flash-attention-jax` | Tiled forward/backward; we have the forward via `memory_efficient` | 🟡 |
| | Autoregressive linear attention | `autoregressive-linear-attention-cuda` | Causal linear attention with recent research tweaks | 🟡 |
| | Ring attention | `ring-attention-pytorch` | Blockwise attention across devices in a ring | 🔴 |
| | Gated state spaces | `gated-state-spaces-pytorch` | GSS layer (attention alternative) | 🟡 |
| | GateLoop | `gateloop-transformer` | Data-controlled linear recurrence | 🟡 |
| | Multiscreen ("Screening is Enough") | `multiscreen` | Screening-based alternative to attention | 🟡 |

---

## 3. Memory, recurrence and retrieval

| | Name | Repo | What it is | Effort |
|---|---|---|---|---|
| | Transformer-XL memory | `x-transformers` (`mem`), `memory-transformer-xl` | Cached segment memory; attention-updated memory variant | 🟡 |
| | Compressive Transformer | `compressive-transformer-pytorch` | Old memories compressed rather than discarded | 🟡 |
| | Memorizing Transformers | `memorizing-transformers-pytorch` | kNN retrieval over an external memory | 🔴 |
| ✅ | Block-Recurrent Transformer | `block-recurrent-transformer-pytorch` | Recurrent state updated per block with attention | 🔴 |
| | Recurrent Memory Transformer | `recurrent-memory-transformer-pytorch` | Memory tokens carried between segments | 🟡 |
| | Memformer | `memformer` | Memory-augmented encoder–decoder | 🔴 |
| ✅ | Infini-attention | `infini-transformer-pytorch` | Compressive memory via linear attention + local softmax | 🟡 |
| | Titans neural memory | `titans-pytorch` | Test-time-learned memory module | 🔴 |
| | Expire-Span | `learning-to-expire-pytorch` | Learns which memories to keep | 🟡 |
| | Feedback Transformer | `feedback-transformer-pytorch` | Higher layers feed back into memory | 🔴 |
| | RETRO chunked cross-attention | `RETRO-pytorch` | Cross-attend to retrieved neighbour chunks | 🔴 |
| | Product-key memory | `product-key-memory` | Large key/value memory with product keys | 🟡 |
| | UltraMem | `ultra-mem` | Improved product-key memory | 🟡 |
| | Fast-weight product-key memory | `fast-weight-product-key-memory` | Fast-weight PKM (Sakana AI) | 🟡 |
| | Fast-weight attention | `fast-weight-attention` | Fast-weight programmer style attention | 🟡 |
| | Hierarchical Transformer Memory | `HTM-pytorch` | Chunked memory with hierarchical retrieval | 🟡 |
| | Hippoformer | `hippoformer` | Hippocampus-inspired spatial memory | 🔴 |
| | Kalman-filtering attention | `kalman-filtering-attention` | Kalman-style attention for behaviour modelling | 🟡 |
| | Discrete key/value bottleneck | `discrete-key-value-bottleneck-pytorch` | Quantised key/value memory | 🟡 |
| | Stack attention | `stack-attention` | Attention with a differentiable stack | 🔴 |

---

## 4. Cross-attention, latent and set attention

| | Name | Repo | What it is | Effort |
|---|---|---|---|---|
| ✅ | Perceiver | `perceiver-pytorch` | Latent array cross-attends to inputs, then self-attends | 🟡 |
| ✅ | Perceiver AR | `perceiver-ar-pytorch` | Causal Perceiver for long-context generation | 🟡 |
| ✅ | Set Transformer (ISAB) | `isab-pytorch` | Induced set attention with inducing points | 🟢 |
| | Slot attention | `slot-attention` | Iterative competitive attention into slots | 🟡 |
| ✅ | Bidirectional cross-attention | `bidirectional-cross-attention` | Update source and target in one step | 🟢 |
| | DeepCrossAttention | `deep-cross-attention` | Cross-attention over depth (Google) | 🟡 |
| | Flamingo gated cross-attention + resampler | `flamingo-pytorch` | Perceiver resampler + tanh-gated cross-attention | 🟡 |
| | CoCa attentional pooler | `CoCa-pytorch` | Learned-query attention pooling | 🟢 |
| | Recurrent Interface Network | `recurrent-interface-network-pytorch` | Read/write between latents and interface tokens | 🟡 |
| | Compositional attention | `compositional-attention-pytorch` | Two-step search/retrieve multi-head variant | 🟡 |
| | Poly-attention | `poly-attention` | Higher-order self-attention | 🟡 |
| | 2-simplicial attention | `simplicial-attention` | Trilinear attention over token pairs | 🔴 |
| | Strassen attention | `strassen-attention` | Strassen-style higher-order attention | 🔴 |
| | Quartic transformer | `quartic-transformer` | Attention over every edge between tokens | 🔴 |
| | Quasimetric attention | `quasimetric-attention` | Attention in a quasimetric space | 🟡 |
| | MMDiT joint attention | `mmdit` | Joint attention over two modalities (SD3) | 🟡 |
| | Declarative attention | `declarative-attention` | LMs controlling their own attention | 🟡 |

---

## 5. Vision and multi-dimensional attention

| | Name | Repo | What it is | Effort |
|---|---|---|---|---|
| | ViT attention variants | `vit-pytorch` | ViT, CaiT (talking heads, class attention), CrossViT, Twins, RegionViT, MaxViT, … — the repo has many | 🟡 each |
| ✅ | Axial attention | `axial-attention` | Attend along one axis of a multi-dimensional tensor at a time | 🟢 |
| | Halo attention | `halonet-pytorch` | Blocked local attention with a halo of neighbours | 🟡 |
| | Lambda layers | `lambda-networks` | Linear functions ("lambdas") summarising context | 🟡 |
| | Global self-attention network | `global-self-attention-network` | Content + axial positional attention backbone | 🟡 |
| | Bottleneck Transformer | `bottleneck-transformer-pytorch` | 2-D MHSA with relative position logits | 🟡 |
| | Deformable attention | `deformable-attention` | Keys/values sampled at learned offsets | 🟡 |
| | Transformer in Transformer | `transformer-in-transformer` | Pixel-level inside patch-level attention | 🟡 |
| | STAM | `STAM-pytorch` | Space-time attention for video | 🟢 |
| ✅ | TimeSformer divided attention (rotary / frame masks not ported) | `TimeSformer-pytorch` | Separate time and space attention | 🟢 |
| ✅ | Segformer efficient attention | `segformer-pytorch` | Spatial-reduction attention | 🟢 |
| | Uformer window attention | `uformer-pytorch` | Window attention in a U-net | 🟡 |
| | Uniformer | `uniformer-pytorch` | Local relation aggregator + global attention | 🟡 |
| | ITTR dual-pruned attention | `ITTR-pytorch` | Dual-pruned self-attention block | 🟡 |
| | Cross Transformer | `cross-transformers-pytorch` | Spatially-aware few-shot cross-attention | 🟡 |
| | Attention on attention | `AoA-pytorch` | Self and guided AoA (see also section 1) | 🟢 |
| | Hamburger (matrix decomposition) | `hamburger-pytorch` | Matrix decomposition as an attention replacement | 🟡 |
| | NÜWA 3D nearby attention | `nuwa-pytorch` | Sparse 3-D local attention for video | 🔴 |

---

## 6. Geometric, graph and scientific attention

| | Name | Repo | What it is | Effort |
|---|---|---|---|---|
| ✅ | Invariant Point Attention | `invariant-point-attention` | AlphaFold2 structure-module attention over frames | 🔴 |
| ✅ | AlphaFold2 axial / triangle attention | `alphafold2` | Row/column attention with pair bias, triangle attention | 🔴 |
| | SE(3)-Transformer | `se3-transformer-pytorch` | Equivariant attention with spherical harmonics | 🔴 |
| | Equiformer | `equiformer-pytorch` | SE(3)/E(3)-equivariant attention | 🔴 |
| | E(n)-Transformer | `En-transformer` | Attention inside an E(n)-equivariant GNN | 🟡 |
| | Lie Transformer | `lie-transformer-pytorch` | Lie-group equivariant self-attention | 🔴 |
| | Point Transformer | `point-transformer-pytorch` | Vector attention over point-cloud neighbours | 🟡 |
| | VN-Transformer | `VN-transformer` | Rotation-equivariant attention with vector neurons | 🟡 |
| | Graph Transformer | `graph-transformer-pytorch` | Attention with edge features | 🟡 |
| | Molecule Attention Transformer | `molecule-attention-transformer` | Attention mixed with adjacency and distance | 🟡 |
| | Adjacent attention network | `adjacent-attention-network` | Message passing as local attention | 🟡 |
| | GotenNet | `gotennet-pytorch` | 3-D equivariant transformer | 🔴 |

---

## 7. Positional schemes (support for the above)

| | Name | Repo | What it is | Effort |
|---|---|---|---|---|
| ✅ | RoPE (half-split + interleaved, partial) | `rotary-embedding-torch`, `x-transformers` | `positional::RotaryEmbedding` | |
| ✅ | ALiBi | `x-transformers` | `positional::alibi_bias` | |
| | Axial / pixel RoPE, xPos, learned freqs | `rotary-embedding-torch` | The rest of rotary-embedding-torch | 🟢 |
| | Axial positional embedding | `axial-positional-embedding` | Factorised absolute positions | 🟢 |
| | PoPE | `PoPE-pytorch` | Polar-coordinate positional embedding | 🟡 |
| | CoPE (T5 and dynamic bias ✅) | `x-transformers` | See section 1 | 🟢–🟡 |

---

## Suggested order

1. **Section 1 basics:** QK-norm, memory kv, talking heads, sparse top-k, soft-clamp, value/output
   gating, sinks, T5/dynamic bias. These reuse `mha::Attention` and the existing parity harness.
2. **Simple standalone types:** Fastformer, memory-compressed, ReLA, axial, ISAB, bidirectional
   cross-attention, Segformer, TimeSformer/STAM.
3. **Medium efficient types:** FLASH/GAU, Long-Short, H-Transformer-1D, Agent, Taylor linear,
   Infini-attention, Perceiver / Perceiver AR, multi-latent attention. (Done.)
4. **Large ones:** Reformer, Routing, Sinkhorn, Native Sparse Attention (done), Memorizing Transformers,
   Block-Recurrent, IPA / AlphaFold2 attention (done).

For each one, follow [WORKFLOW.md](WORKFLOW.md).
