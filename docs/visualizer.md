---
hide:
  - navigation
  - toc
---

<div class="ar-page-banner" markdown="0">
  <div>
    <div class="ar-eyebrow">42 Interactive Mechanisms · 100% Client-Side Offline Lab</div>
    <h1>Attention Explorer</h1>
    <p>Don't take a paper's word for it — type your own sentence, adjust temperature τ, compare any two mechanisms side-by-side, inspect BertViz token arcs, or test your intuition in Quiz Mode.</p>
  </div>
  <div>
    <a class="ar-cta" href="../models/">🗺️ Real-World Model Atlas →</a>
  </div>
</div>

??? tip "Four 30-second experiments to try right now (plus offline download)"

    1. **Watch noise vanish:** pick **Differential Attention** and drag the `λ` slider while watching
       the negative-to-positive diverging heatmap cancel background attention clutter.
    2. **Break it with your own words:** type a custom sentence (or click **Echo / Code / Recall**),
       drag **Softmax Temperature `τ`** from `0.2×` to `3.0×`, and switch on **🌈 Token arcs** to see
       live row entropy (bits) and sparsity %.
    3. **Settle an architecture debate:** hit **⚖️ Compare two** and put **Multi-Head Attention** next
       to **Amazon Ergo (Hybrid SWA + NoPE)** or **DeepSeek MLA** on the exact same tokens.
    4. **Test your intuition:** click **🎯 Quiz me!** and try to hit a 5-streak blind — or double-click
       `docs/assets/attention-viz/offline.html` locally with zero server or internet!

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
