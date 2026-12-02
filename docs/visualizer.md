---
hide:
  - navigation
  - toc
---

# Attention explorer

An interactive tour of every attention type in attention-rs. Pick one to see:

- **which tokens each query reads** (the grid: rows are queries, columns are keys);
- **what goes in and what comes out**, with tensor shapes;
- **how it works, step by step**;
- **how its cost grows** with the sequence length, compared with exact attention;
- what it's commonly used for, its special features, and what to watch out for.

The weights come from a short toy sentence whose words belong to four topics (animals, places,
actions, small words), so content-based modules visibly group related words. Press **↻ New
random input** for different vectors. The patterns themselves follow the masking rules of the
Rust code; the weights are illustrations, not outputs of a trained model.

!!! tip "Reading the grid"

    Each row is one query token and each column one key it could read. A coloured cell means the
    query reads that key; the colour says *how* (exact softmax, local window, a pooled summary, a
    memory…), and darker means a larger weight. Hover or tap a row, or focus the grid and use the
    arrow keys; the strip below the grid shows the same row as words.

<div id="attention-viz" class="av-host">
  <noscript>
    <p>The explorer needs JavaScript. The same information is on the
    <a href="../modules/mha/">module pages</a>.</p>
  </noscript>
</div>

## The idea shared by all of them

Every module on this page answers the same question: **for each token, which other tokens should
it gather information from, and how much?** Exact attention answers it for every pair, which
costs `O(n²)`. The other modules answer it more cheaply in one of a few ways:

| Strategy | How it saves | Modules |
|---|---|---|
| Compute exactly, but in tiles | memory, not time | Memory-efficient |
| Restrict to a fixed pattern | only nearby or structured pairs | Local, Axial, TimeSformer, Block-Recurrent |
| Summarise the keys | attend to `k ≪ n` pooled, projected or compressed tokens | Linformer, Nyström, Memory-compressed, Long-Short, Segformer, Agent, Perceiver, ISAB, NSA (compressed branch) |
| Change the kernel | regroup the product so no `n × n` matrix exists | Linear, Performer, Taylor series, FLASH (across groups), Infini (memory) |
| Route by content | attend only within buckets, clusters or selected blocks | Sinkhorn, Routing, Reformer, NSA (selected branch) |
| Change the function | different maths, same pattern | ReLA, GAU, Fastformer |
| Add structure | geometry or pairwise features enter the logits | Triangle attention, IPA |
