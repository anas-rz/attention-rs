---
hide:
  - navigation
  - toc
---

# Attention explorer

**Don't take a paper's word for it — poke, break, and compare all 42 attention mechanisms live in 10 seconds.**

An interactive, **100% offline** engineering lab covering every mechanism in `attention-rs` —
from vanilla MHA and classic efficient approximations to **Amazon Ergo's 3:1 Hybrid SWA + Global
NoPE**, **DeepSeek MLA**, **Differential Attention**, **Gated DeltaNet / GLA**, **MMDiT**,
**FlexAttention**, **PagedAttention**, **Varlen**, and **FlashDecoding + INT8 KV**.

### Four 30-second experiments to try right now

1. **Watch noise vanish:** pick **Differential Attention** and drag the `λ` slider while watching
   the negative-to-positive diverging heatmap cancel background attention clutter.
2. **Break it with your own words:** type a custom sentence (or click **Echo / Code / Recall**),
   drag **Softmax Temperature `τ`** from `0.2×` to `3.0×`, and switch on **🌈 Token arcs** to see
   live row entropy (bits) and sparsity %.
3. **Settle an architecture debate:** hit **⚖️ Compare two** and put **Multi-Head Attention** next
   to **Native Sparse Attention (NSA)** or **FlexAttention** on the exact same tokens — inspect
   synchronized hover, L1 weight diff, and the `n = 16k` compute ratio.
4. **Test your intuition:** click **🎯 Quiz me!** and see if you can hit a 5-streak identifying
   mystery attention patterns blind. (Or hit **🎲 Surprise me** to discover an obscure paper.)

!!! tip "Take it completely offline — zero server, zero dependencies"

    Everything runs in pure client-side JavaScript and inline SVG. Clone the repo and double-click
    `docs/assets/attention-viz/offline.html` in any browser to use this lab on a plane or share it
    with your team — or jump straight in below! Want to see which real-world models use each
    mechanism (with a live `4K–1M` KV cache calculator)? Open the
    **[Real-world model atlas](models.md)**.

<div id="attention-viz" class="av-host">
  <noscript>
    <p>The explorer needs JavaScript. The same information is on the
    <a href="../modules/mha/">module pages</a>.</p>
  </noscript>
</div>

## The unifying map across all 42 mechanisms

Every module on this page answers one question: **for each token, which other tokens should it
gather information from, and how much?** Exact attention scores every pair at `O(n²)` cost. Every
other mechanism trades compute, memory, or noise in one of these ways:

| Strategy | What it optimizes | Modules |
|---|---|---|
| Compute exactly, in tiles or splits | HBM memory or decode latency, zero approximation | Memory-efficient, FlashDecoding + INT8 KV, PagedAttention, Varlen |
| Programmable block-sparse tiles | skips Empty blocks completely | FlexAttention (`BlockMask` + `ScoreMod`) |
| Compress the KV cache | low-rank latent `c_kv` + zero-decompression matrix absorption | Multi-Latent Attention (MLA) |
| Cancel attention noise | subtract a noise-estimating softmax map | Differential Attention |
| Restrict to a fixed pattern | attend only within nearby or structured axes | Local, Hybrid SWA + Global NoPE (Ergo), Axial, TimeSformer, Block-Recurrent |
| Summarize the keys | attend to `k ≪ n` pooled, projected, or compressed tokens | Linformer, Nyström, Memory-compressed, Long-Short, Segformer, Agent, Perceiver, ISAB, NSA (compressed branch) |
| Change the kernel / recurrent state | `O(n·d²)` prefill and constant `O(d²)` state | Linear, Performer, Taylor series, Gated DeltaNet & GLA, FLASH (across groups), Infini (memory) |
| Route by content | attend only within learned buckets, clusters, or top-k blocks | Sinkhorn, Routing, Reformer, NSA (selected branch) |
| Joint multimodal streams | separate projections + 2D RoPE in one shared attention | MMDiT, Bidirectional cross-attention |
| Change the similarity function | different math, same token graph | ReLA, GAU, Fastformer |
| Inject 3-D / pairwise geometry | rigid frames or pairwise edge biases enter the logits | Triangle attention, Evoformer, IPA |
