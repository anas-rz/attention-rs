/*
 * The catalogue of attention types for the attention explorer. Each entry describes one module:
 *   build(P, ctx, S) -> { panels, note?, readout?, legend?, focusPanel? }   the interactive views
 *   io(P)            -> { in: [[name, shape, note]], out: [...] }          tensors in and out
 *   flow(P)          -> [{ op, shape, note }]                              the steps, in order
 *   costFn(n)        -> work per head at sequence length n                 (optional)
 * plus text: summary, uses, features, caveats, rustCode, docs link.
 *
 * The patterns follow the masking rules in src/*.rs; the weights come from toy token vectors.
 */
(() => {
  "use strict";
  const A = window.AttentionViz;
  if (!A) return;
  const { softmax, dot, mean, meanOf, range, every, matmul, transpose, pinv, elu1, weightError, mulberry32, gauss, add, scale, norm } = A.h;
  const { matrix, grid, tokRows, tokCols, esc, fmt } = A;
  const R = (m) => A.register(m);

  // ---------------------------------------------------------------- shared bits

  const N = (def = 16, values = [8, 12, 16, 24, 32]) => ({ k: "n", label: "Tokens n", values, def });
  const CAUSAL = (def = true) => ({ k: "causal", type: "bool", label: "Causal", def, help: "Each token may only read itself and earlier tokens" });
  const seqIO = (P, opts = {}) => ({
    in: [
      ["x", `(b, ${P.n}, dim)`, "one vector per token"],
      ...(opts.mask === false ? [] : [["mask", `(b, ${P.n}) u8`, "optional; 1 = keep, 0 = padding"]]),
      ...(opts.extraIn || []),
    ],
    out: [["y", `(b, ${P.n}, dim)`, opts.outNote || "one updated vector per token, same shape as x"], ...(opts.extraOut || [])],
  });
  const projStep = (P, kv = "h") => ({
    op: "Project each token to a <b>query</b>, a <b>key</b> and a <b>value</b>, split into heads",
    shape: `Q (b, h, ${P.n}, d_h)  K,V (b, ${kv}, ${P.n}, d_h)`,
    note: "Three learned linear layers turn every token vector into a query (what it is looking for), a key (what it offers) and a value (what it passes on). Each head works on its own slice of size d_h.",
  });
  const mergeStep = (P) => ({
    op: "Merge the heads and apply the output projection",
    shape: `(b, ${P.n}, dim)`,
    note: "The heads' outputs are concatenated and mixed by a final linear layer, so the output has the same shape as the input and can be added back as a residual.",
  });
  const exactRef = (ctx, n, causal, temp = 1) =>
    matrix(ctx, {
      title: "Exact softmax, for comparison",
      rows: tokRows(ctx, n),
      cols: tokCols(ctx, n),
      allow: (i, j) => (causal && j > i ? null : { cat: "exact", logit: temp * ctx.s(ctx.q[i], ctx.k[j]) }),
      strip: false,
    });
  const errNote = (approx, exact) =>
    `Mean |weight difference| from exact softmax attention: <b>${fmt(weightError(approx.cells, exact.cells), 4)}</b> per entry.`;
  const rsnip = (s) => s.trim();

  // ================================================================= EXACT

  R({
    id: "mha",
    name: "Multi-head attention",
    rust: "mha::Attention",
    family: "exact",
    docs: "modules/mha.md",
    paper: "Vaswani et al. 2017; MQA Shazeer 2019; GQA Ainslie 2023",
    repo: "x-transformers",
    causal: "yes",
    mask: true,
    exact: "exact",
    input: "sequence",
    cost: "O(n²)",
    tags: ["lm", "exact-result", "encoder"],
    summary:
      "Every token compares its <b>query</b> with the <b>key</b> of every other token, turns the scores into weights with a softmax, and takes the weighted average of their <b>values</b>. Several heads do this in parallel, each looking for a different kind of relationship.",
    uses: [
      "The default layer of GPT-style language models (causal) and BERT-style encoders",
      "Short and medium contexts, where the <code>n × n</code> score matrix fits in memory",
      "Grouped-query (GQA) or multi-query (MQA) attention to shrink the KV cache for serving",
    ],
    features: [
      "<b>MHA / GQA / MQA:</b> several query heads can share one key/value head (see the heads diagram)",
      "<b>Positions:</b> rotary (RoPE), ALiBi, T5 relative bias, dynamic position bias",
      "<b>x-transformers options:</b> QK-norm, memory key/values, talking heads, sparse top-k, logit soft-clamp, value and output gates, attention sinks",
      "<b>Multi-latent attention (MLA):</b> compresses keys and values into a small latent, as in DeepSeek-V2",
      "Cross-attention: queries from one sequence, keys and values from another",
    ],
    caveats: ["Time and memory grow with <code>n²</code>: doubling the context quadruples the score matrix."],
    params: [
      N(),
      CAUSAL(),
      { k: "kv", type: "select", label: "Key/value heads", def: "8", options: [["8", "8: MHA"], ["2", "2: GQA"], ["1", "1: MQA"]] },
      { k: "mem", label: "Memory key/values", values: [0, 1, 2], def: 0, help: "Learned key/value pairs every query can read" },
      { k: "alibi", type: "bool", label: "ALiBi distance penalty", def: false },
      { k: "topk", label: "Sparse top-k (0 = off)", values: [0, 2, 4, 8], def: 0 },
    ],
    build(P, ctx) {
      const n = P.n;
      const mem = range(0, P.mem).map((i) => ({ label: "mem " + (i + 1), tok: null, vec: ctx.rand(50 + i, 0.9) }));
      const rows = tokRows(ctx, n);
      const cols = [...mem, ...tokCols(ctx, n)];
      const M = mem.length;
      const logit = (i, j) => {
        let l = ctx.s(rows[i].vec, cols[j].vec);
        if (P.alibi && j >= M) l -= 0.35 * Math.abs(i - (j - M));
        return l;
      };
      const ok = (i, j) => j < M || !(P.causal && j - M > i);
      const thr = rows.map((_, i) => {
        if (!P.topk) return -Infinity;
        const ls = cols.map((_, j) => (ok(i, j) ? logit(i, j) : -Infinity)).sort((a, b) => b - a);
        return ls[Math.min(P.topk, ls.length) - 1];
      });
      const p = matrix(ctx, {
        title: "Attention weights",
        sub: "rows: queries · columns: keys",
        rows,
        cols,
        bands: M ? [{ from: 0, to: M, label: "memory" }, { from: M, to: M + n, label: "tokens" }] : null,
        allow: (i, j) => {
          if (!ok(i, j)) return null;
          const l = logit(i, j);
          if (l < thr[i]) return null;
          return j < M ? { cat: "memory", logit: l, tip: "A learned memory key/value: always visible, a place to put attention that has nowhere better to go." } : { cat: "exact", logit: l };
        },
      });
      const kv = +P.kv;
      const heads = {
        kind: "custom",
        title: `Heads: 8 query heads share ${kv} key/value head${kv > 1 ? "s" : ""}`,
        render: () => {
          const W = 300;
          const parts = [];
          const qx = (h) => 14 + h * 35;
          const kx = (g) => (W - (kv - 1) * 35 - 26) / 2 + g * 35;
          for (let h = 0; h < 8; h++) {
            const g = Math.floor(h / (8 / kv));
            parts.push(`<line class="av-wire" x1="${qx(h) + 12}" y1="30" x2="${kx(g) + 12}" y2="70"/>`);
            parts.push(`<rect class="c-exact" x="${qx(h)}" y="8" width="24" height="22" rx="4" fill-opacity="0.85"/><text class="av-celltext av-celltext--on" x="${qx(h) + 12}" y="23" text-anchor="middle">Q${h + 1}</text>`);
          }
          for (let g = 0; g < kv; g++)
            parts.push(`<rect class="c-memory" x="${kx(g)}" y="70" width="24" height="22" rx="4" fill-opacity="0.85"/><text class="av-celltext" x="${kx(g) + 12}" y="85" text-anchor="middle">KV${g + 1}</text>`);
          const el = document.createElement("div");
          el.className = "av-svg";
          el.innerHTML = `<svg viewBox="0 0 ${W} 100" width="${W}" role="img" aria-label="query heads to key/value heads">${parts.join("")}</svg><p class="av-hint">${
            kv === 8 ? "MHA: every query head has its own keys and values." : kv === 1 ? "MQA: all heads read one key/value head, so the KV cache is 8× smaller." : `GQA: groups of ${8 / kv} query heads share keys and values, so the KV cache is ${8 / kv}× smaller.`
          }</p>`;
          return el;
        },
      };
      return { panels: [p, heads] };
    },
    io: (P) => seqIO(P),
    flow: (P) => [
      projStep(P, P.kv),
      { op: "Add position information", shape: "", note: "Attention by itself ignores order. Rotary embeddings rotate Q and K by an angle that depends on the position; ALiBi instead subtracts a penalty proportional to the distance (try the toggle)." },
      { op: "Score every query against every key: Q·Kᵀ / √d_h", shape: `(b, h, ${P.n}, ${P.n + P.mem})`, note: "One dot product per (query, key) pair: this n × n matrix is the grid on the left, and the reason the cost is O(n²)." },
      { op: "Mask: causal and padding entries → −∞", shape: "", note: "In causal mode a query may not read later tokens, so the upper triangle is set to −∞ and gets zero weight. Padding tokens are masked the same way." },
      { op: "Softmax over the keys", shape: `(b, h, ${P.n}, ${P.n + P.mem})`, note: "Each row becomes positive weights that sum to 1. Sparse top-k keeps only the k largest scores before this step." },
      { op: "Weighted sum of the values", shape: `(b, h, ${P.n}, d_h)`, note: "Each query's output is the weighted average of the values it attends to." },
      mergeStep(P),
    ],
    costFn: (n) => n * n,
    costNote: "Exact attention scores every pair.",
    rustCode: rsnip(`
let attn = Attention::new(
    AttentionConfig::new(512, 8, 64).causal(true).rotary(true).kv_heads(2),
    vb.pp("attn"),
)?;
let y = attn.forward(&x, None)?; // (b, n, 512)`),
  });

  R({
    id: "memory_efficient",
    name: "Memory-efficient attention",
    rust: "memory_efficient::MemoryEfficientAttention",
    family: "exact",
    docs: "modules/efficient.md#memory-efficient-attention",
    paper: "Rabe & Staats 2021",
    repo: "memory-efficient-attention-pytorch",
    causal: "yes",
    mask: true,
    exact: "exact",
    input: "sequence",
    cost: "O(n²) time, O(n·bucket) memory",
    tags: ["lm", "long", "exact-result"],
    summary:
      "Gives <b>exactly</b> the same result as standard attention, but never builds the whole score matrix. Queries and keys are processed tile by tile, and an <b>online softmax</b> keeps a running maximum and running sum so partial results can be combined. This is the idea behind FlashAttention.",
    uses: ["Long contexts where the n × n score matrix wouldn't fit in memory", "Drop-in replacement for exact attention when memory, not time, is the limit"],
    features: ["Same output as exact attention (a property test checks this)", "Bucket sizes trade memory for speed", "Causal and padding masks"],
    caveats: ["Still O(n²) time: it saves memory, not computation."],
    params: [N(), CAUSAL(false), { k: "qb", label: "Query bucket", values: [2, 4, 8], def: 4 }, { k: "kb", label: "Key bucket", values: [2, 4, 8], def: 4 }],
    fix: (P) => {
      if (P.n % P.qb) P.qb = 4;
      if (P.n % P.kb) P.kb = 4;
    },
    anim: {
      label: "▶ Process tile by tile",
      help: "The highlighted tile is the only part of the score matrix in memory.",
      frames: (P) => Math.ceil(P.n / P.qb) * Math.ceil(P.n / P.kb),
      apply: (app, k, P) => {
        const nk = Math.ceil(P.n / P.kb);
        app.focus = { p: 0, r: Math.floor(k / nk) * P.qb, c: (k % nk) * P.kb };
      },
      ms: 380,
    },
    build(P, ctx, S) {
      const n = P.n;
      const p = matrix(ctx, {
        title: "Attention weights (identical to exact attention)",
        sub: `tiles of ${P.qb} queries × ${P.kb} keys`,
        rows: tokRows(ctx, n),
        cols: tokCols(ctx, n),
        allow: (i, j) => (P.causal && j > i ? null : "exact"),
        sepCols: every(n, P.kb),
        sepRows: every(n, P.qb),
      });
      let note = `Peak score memory: <b>${P.qb} × ${P.kb}</b> per tile instead of <b>${n} × ${n}</b>.`;
      if (S.anim) {
        const r0 = Math.floor(S.focus.r / P.qb) * P.qb;
        const c0 = Math.floor(S.focus.c / P.kb) * P.kb;
        p.overlay = { r0, r1: Math.min(n, r0 + P.qb), c0, c1: Math.min(n, c0 + P.kb) };
        note += ` Now: queries ${r0}–${r0 + P.qb - 1} × keys ${c0}–${c0 + P.kb - 1}. The running max and sum of each query row are updated, and the old partial output is rescaled.`;
      }
      return { panels: [p], note };
    },
    io: (P) => seqIO(P),
    flow: (P) => [
      projStep(P),
      { op: "Split queries into buckets and keys/values into buckets", shape: `${P.n / P.qb} × ${P.n / P.kb} tiles`, note: "Only one tile of scores exists at any time." },
      { op: "For each key tile: scores, then update the running max m and sum ℓ", shape: `(b, h, ${P.qb}, ${P.kb})`, note: "The online softmax: when a new tile has a larger maximum, the previous sum and partial output are rescaled by exp(m_old − m_new). Nothing is approximated." },
      { op: "Accumulate the weighted values", shape: `(b, h, ${P.qb}, d_h)`, note: "The partial output for the query tile grows tile by tile." },
      { op: "Divide by the final sum ℓ", shape: `(b, h, ${P.n}, d_h)`, note: "After the last key tile, each row is normalised once. The result equals softmax(QKᵀ)V exactly." },
      mergeStep(P),
    ],
    costFn: (n) => n * n,
    costNote: "Same time as exact attention; the saving is memory: n × bucket instead of n².",
    rustCode: "// dim, heads, dim_head, causal, q_bucket_size, k_bucket_size\nlet attn = MemoryEfficientAttention::new(512, 8, 64, true, 512, 1024, vb.pp(\"attn\"))?;",
  });

  // ================================================================= EFFICIENT

  R({
    id: "linear",
    name: "Linear attention",
    rust: "linear::LinearAttention",
    family: "efficient",
    docs: "modules/efficient.md#linear-attention",
    paper: "Shen et al. 2018; Katharopoulos et al. 2020",
    repo: "linear-attention-transformer",
    causal: "yes",
    mask: true,
    exact: "approx",
    input: "sequence",
    cost: "O(n·d²)",
    tags: ["long", "lm", "stream"],
    summary:
      "Replaces <code>softmax(QKᵀ)V</code> with <code>φ(Q)(φ(K)ᵀV)</code>. Computing the small <code>d × d</code> summary <code>φ(K)ᵀV</code> first means no <code>n × n</code> matrix is ever built, so the cost grows linearly with length. The weights shown are what that summary implies; they are flatter than softmax weights.",
    uses: ["Very long sequences where O(n²) is too slow", "Causal generation with a constant-size state, like an RNN"],
    features: ["Non-causal: queries softmaxed over features, keys over the sequence", "Causal: running prefix sums of the key-value summary"],
    caveats: ["Weights are smoother than softmax, so sharp lookups (copying one token) are harder", "The causal mode's prefix sums are the slowest path in the benchmarks"],
    params: [N(), CAUSAL(false)],
    build(P, ctx) {
      const n = P.n;
      const rows = tokRows(ctx, n);
      const cols = tokCols(ctx, n);
      const sq = rows.map((r) => softmax(r.vec));
      let kf;
      if (P.causal) kf = cols.map((c) => c.vec.map(Math.exp));
      else {
        const T = transpose(cols.map((c) => c.vec)).map(softmax);
        kf = transpose(T);
      }
      const p = matrix(ctx, {
        title: "Effective weights of linear attention",
        sub: "computed through the d × d summary",
        rows,
        cols,
        mode: "given",
        allow: (i, j) => (P.causal && j > i ? null : { cat: "kernel", w: dot(sq[i], kf[j]) }),
      });
      const ex = exactRef(ctx, n, P.causal);
      return { panels: [p, ex], note: errNote(p, ex) };
    },
    io: (P) => seqIO(P),
    flow: (P) => [
      projStep(P),
      { op: "Feature maps: φ(Q) = softmax over features; φ(K) = softmax over the sequence (causal: exp)", shape: `(b, h, ${P.n}, d_h)`, note: "The feature maps make every entry positive, which is what lets the product be regrouped." },
      { op: P.causal ? "Running sums Σ_{j≤i} φ(k_j) v_jᵀ" : "Summary S = φ(K)ᵀ V", shape: "(b, h, d_h, d_h)", note: "This is the key trick: (φ(Q)φ(K)ᵀ)V = φ(Q)(φ(K)ᵀV). The right-hand side costs n·d² instead of n²·d. In causal mode the summary is a prefix sum, so it can also be updated one token at a time." },
      { op: "Output = φ(Q) · S, normalised", shape: `(b, h, ${P.n}, d_h)`, note: "Each query reads the shared summary." },
      mergeStep(P),
    ],
    costFn: (n) => 2 * n * 64,
    costNote: "Linear in n; the price is d_h² per token.",
    rustCode: "let attn = LinearAttention::new(512, 8, 64, /* causal */ true, vb.pp(\"attn\"))?;",
  });

  R({
    id: "performer",
    name: "Performer (FAVOR+)",
    rust: "performer::PerformerAttention",
    family: "efficient",
    docs: "modules/efficient.md#performer-favor",
    paper: "Choromanski et al. 2020",
    repo: "performer-pytorch",
    causal: "yes",
    mask: true,
    exact: "approx",
    input: "sequence",
    cost: "O(n·m·d)",
    tags: ["long", "lm"],
    summary:
      "Approximates the softmax kernel <code>exp(q·k)</code> with <b>m positive random features</b>: <code>exp(q·k) ≈ φ(q)·φ(k)</code>. Then it uses the linear-attention trick. More features give a closer approximation; try the slider and watch the difference from exact softmax shrink.",
    uses: ["Long sequences when you want softmax-like weights at linear cost", "Protein and genomics models (the original paper's use case)"],
    features: ["Orthogonal random features (lower variance than independent ones)", "<code>redraw_projection()</code> draws new features, as in training", "Causal mode with prefix sums"],
    caveats: ["Random: the output changes slightly when features are redrawn", "PyTorch's causal key stabiliser lets future tokens leak into the past; this port keeps it by default for parity (see Differences from PyTorch)"],
    params: [N(), CAUSAL(false), { k: "m", label: "Random features m", values: [2, 8, 32, 128, 512, 2048], def: 8 }],
    build(P, ctx) {
      const n = P.n;
      const D = ctx.D;
      const rng = mulberry32(ctx.seed * 131 + 7);
      // orthogonal blocks of D rows, rescaled to gaussian norms
      const W = [];
      while (W.length < P.m) {
        const block = [];
        for (let r = 0; r < D; r++) {
          let v = Array.from({ length: D }, () => gauss(rng));
          block.forEach((b) => (v = add(v, scale(b, -dot(v, b)))));
          block.push(scale(v, 1 / norm(v)));
        }
        block.forEach((b) => W.push(scale(b, Math.sqrt(Array.from({ length: D }, () => gauss(rng) ** 2).reduce((a, c) => a + c, 0)))));
      }
      W.length = P.m;
      const TEMP = 0.5; // a softer scale than the other demos, so the estimate converges visibly
      const r = Math.sqrt(ctx.sc * TEMP);
      const phi = (x) => {
        const xs = scale(x, r);
        const h = dot(xs, xs) / 2;
        return W.map((w) => Math.exp(dot(w, xs) - h) / Math.sqrt(P.m));
      };
      const rows = tokRows(ctx, n);
      const cols = tokCols(ctx, n);
      const fq = rows.map((x) => phi(x.vec));
      const fk = cols.map((x) => phi(x.vec));
      const p = matrix(ctx, {
        title: `Performer weights with m = ${P.m} features`,
        rows,
        cols,
        mode: "given",
        allow: (i, j) => (P.causal && j > i ? null : { cat: "kernel", w: dot(fq[i], fk[j]) }),
      });
      const ex = exactRef(ctx, n, P.causal, TEMP);
      return { panels: [p, ex], note: errNote(p, ex) + " More features → smaller error, but slowly: the estimate's variance is the price of linear cost. Press ↻ to redraw the features." };
    },
    io: (P) => seqIO(P),
    flow: (P) => [
      projStep(P),
      { op: `Random feature map φ(x) = exp(ω·x − |x|²/2) / √m`, shape: `(b, h, ${P.n}, ${P.m})`, note: "Each of the m orthogonal random directions ω gives one positive feature. On average φ(q)·φ(k) equals exp(q·k), the softmax kernel." },
      { op: "Summary φ(K)ᵀ V (causal: prefix sums)", shape: `(b, h, ${P.m}, d_h)`, note: "As in linear attention, the n × n matrix is never formed." },
      { op: "Output = φ(Q) · summary, normalised by φ(Q) · Σφ(K)", shape: `(b, h, ${P.n}, d_h)`, note: "The normaliser plays the role of the softmax denominator." },
      mergeStep(P),
    ],
    costFn: (n) => 2 * n * 266,
    costNote: "With performer-pytorch's default m = d_h·ln(d_h) ≈ 266 features for d_h = 64.",
    rustCode: "let mut attn = PerformerAttention::new(512, 8, 64, None, /* causal */ false, vb.pp(\"attn\"))?;\nlet y = attn.forward(&x, None)?;\nattn.redraw_projection()?;",
  });

  R({
    id: "linformer",
    name: "Linformer",
    rust: "linformer::LinformerAttention",
    family: "efficient",
    docs: "modules/efficient.md#linformer",
    paper: "Wang et al. 2020",
    repo: "linformer",
    causal: "no",
    mask: false,
    exact: "approx",
    input: "sequence (fixed max length)",
    cost: "O(n·k)",
    tags: ["long", "encoder"],
    summary:
      "Keys and values are <b>projected along the sequence axis</b> from n positions down to k learned slots. Each query then attends to k slots instead of n tokens. The projection is a learned matrix, so the maximum length is fixed when the model is built.",
    uses: ["Encoders over long, fixed-length inputs (documents, classification)", "When n is large and the attention matrix is close to low-rank"],
    features: ["<code>share_kv</code>: one projection for keys and values", "Cost linear in n for fixed k"],
    caveats: ["No causal mode and no padding masks", "Inputs can be at most <code>seq_len</code> long"],
    params: [N(), { k: "k", label: "Projected length k", values: [2, 3, 4, 6, 8], def: 4 }],
    focusPanel: 1,
    build(P, ctx) {
      const n = P.n;
      const rng = mulberry32(ctx.seed * 17 + 3);
      const E = range(0, P.k).map(() => range(0, n).map(() => gauss(rng) / Math.sqrt(n)));
      const cols = tokCols(ctx, n);
      const slots = E.map((e, s) => ({ label: "slot " + (s + 1), tok: null, vec: scale(cols.reduce((acc, c, j) => add(acc, scale(c.vec, e[j])), new Array(ctx.D).fill(0)), Math.sqrt(n / 2)) }));
      const p0 = matrix(ctx, {
        title: "1 · Project keys along the sequence: E is k × n",
        rows: slots,
        cols,
        mode: "given",
        rowName: "slot",
        colName: "token",
        allow: (s, j) => ({ cat: "summary", w: Math.abs(E[s][j]), tip: `slot ${s + 1} = Σⱼ E[${s + 1}, j] · key_j; this entry is ${fmt(E[s][j], 3)}` }),
        strip: false,
      });
      const p1 = matrix(ctx, {
        title: "2 · Every query attends to the k slots",
        rows: tokRows(ctx, n),
        cols: slots,
        allow: () => "summary",
      });
      return { panels: [p0, p1], focusPanel: 1, defaultFocus: { p: 1, r: Math.floor(n * 0.6), c: 0 } };
    },
    io: (P) => seqIO(P, { mask: false }),
    flow: (P) => [
      projStep(P),
      { op: "Project K and V along the sequence: E·K, F·V", shape: `(b, h, ${P.k}, d_h)`, note: `A learned ${P.k} × seq_len matrix mixes the n keys into k slots (and likewise for values). Each slot is a weighted combination of all tokens.` },
      { op: "Scores Q · (EK)ᵀ / √d_h, softmax over the k slots", shape: `(b, h, ${P.n}, ${P.k})`, note: "Only n × k scores instead of n × n." },
      { op: "Weighted sum of the projected values", shape: `(b, h, ${P.n}, d_h)`, note: "" },
      mergeStep(P),
    ],
    costFn: (n) => 2 * n * 256,
    costNote: "With k = 256 slots.",
    rustCode: "// dim, seq_len, k, heads, dim_head, share_kv\nlet attn = LinformerAttention::new(512, 4096, 256, 8, 64, false, vb.pp(\"attn\"))?;",
  });

  R({
    id: "nystrom",
    name: "Nyströmformer",
    rust: "nystrom::NystromAttention",
    family: "efficient",
    docs: "modules/efficient.md#nystromformer",
    paper: "Xiong et al. 2021",
    repo: "nystrom-attention",
    causal: "no",
    mask: true,
    exact: "approx",
    input: "sequence",
    cost: "O(n·m)",
    tags: ["long", "encoder"],
    summary:
      "Picks <b>m landmarks</b>, the means of m equal segments of the queries and of the keys, and rebuilds the full softmax matrix from three small ones: <code>softmax(Q·L̃ᵀ) · pinv(softmax(L̃·L̃ᵀ)) · softmax(L̃·Kᵀ)</code>. The pseudo-inverse is computed iteratively.",
    uses: ["Long-document encoders and classification", "Vision transformers over many patches (non-causal)"],
    features: ["Iterative Moore–Penrose pseudo-inverse (<code>pinv_iterations</code>)", "Optional depthwise-convolution residual on the values", "Pads the front of the sequence to a multiple of m"],
    caveats: ["No causal mode", "The rebuilt matrix can have small negative entries"],
    params: [N(16, [8, 16, 24, 32]), { k: "m", label: "Landmarks m", values: [2, 4, 8], def: 4 }, { k: "it", label: "pinv iterations", values: [1, 2, 3, 4, 6], def: 6 }],
    fix: (P) => {
      if (P.n % P.m) P.m = 4;
    },
    focusPanel: 1,
    build(P, ctx) {
      const n = P.n;
      const m = P.m;
      const seg = n / m;
      const rows = tokRows(ctx, n);
      const cols = tokCols(ctx, n);
      const Lq = range(0, m).map((s) => meanOf(rows.map((r) => r.vec), range(s * seg, (s + 1) * seg)));
      const Lk = range(0, m).map((s) => meanOf(cols.map((r) => r.vec), range(s * seg, (s + 1) * seg)));
      const sm = (As, Bs) => As.map((a) => softmax(Bs.map((b) => ctx.s(a, b))));
      const F = sm(rows.map((r) => r.vec), Lk);
      const Am = sm(Lq, Lk);
      const B = sm(Lq, cols.map((c) => c.vec));
      const eff = matmul(matmul(F, pinv(Am, P.it)), B);
      const p0 = matrix(ctx, {
        title: "1 · Landmarks are segment means",
        rows: range(0, m).map((s) => ({ label: "landmark " + (s + 1), tok: null })),
        cols,
        mode: "given",
        rowName: "landmark",
        colName: "token",
        allow: (s, j) => (Math.floor(j / seg) === s ? { cat: "summary", w: 1, tip: `landmark ${s + 1} = mean of tokens ${s * seg}–${(s + 1) * seg - 1}` } : null),
        sepCols: every(n, seg),
        strip: false,
      });
      const p1 = matrix(ctx, {
        title: "2 · Weights rebuilt from the landmarks",
        rows,
        cols,
        mode: "raw",
        allow: (i, j) => ({ cat: "summary", w: eff[i][j], tip: `rebuilt weight ${fmt(eff[i][j], 3)}${eff[i][j] < 0 ? " (negative: shown empty)" : ""}` }),
      });
      const ex = exactRef(ctx, n, false);
      return { panels: [p0, p1, ex], focusPanel: 1, defaultFocus: { p: 1, r: Math.floor(n * 0.6), c: 0 }, note: errNote(p1, ex) + " Try fewer landmarks or fewer pinv iterations." };
    },
    io: (P) => seqIO(P),
    flow: (P) => [
      projStep(P),
      { op: `Landmarks: means of ${P.m} segments of Q and of K`, shape: `(b, h, ${P.m}, d_h)`, note: "Each landmark summarises n/m consecutive tokens." },
      { op: "Three small softmaxes: F = Q·L̃ₖᵀ, A = L̃_q·L̃ₖᵀ, B = L̃_q·Kᵀ", shape: `(${P.n}×${P.m}), (${P.m}×${P.m}), (${P.m}×${P.n})`, note: "None of them is n × n." },
      { op: `Pseudo-inverse of A by ${P.it} Newton iterations`, shape: `(${P.m}, ${P.m})`, note: "The Nyström method: F · A⁺ · B approximates the full softmax matrix." },
      { op: "Output = F · (A⁺ · (B · V)), plus the conv residual", shape: `(b, h, ${P.n}, d_h)`, note: "Multiplying right to left keeps every intermediate small." },
      mergeStep(P),
    ],
    costFn: (n) => 2 * n * 256 + 6 * 256 * 256,
    costNote: "With nystrom-attention's default of 256 landmarks.",
    rustCode: "// dim, heads, dim_head, num_landmarks, pinv_iterations, residual, residual_conv_kernel\nlet attn = NystromAttention::new(512, 8, 64, 256, 6, true, 33, vb.pp(\"attn\"))?;",
  });

  R({
    id: "local",
    name: "Local (windowed) attention",
    rust: "local::LocalMHA",
    family: "efficient",
    docs: "modules/efficient.md#local-windowed-attention",
    paper: "Beltagy et al. 2020 (Longformer)",
    repo: "local-attention",
    causal: "yes",
    mask: true,
    exact: "restricted",
    input: "sequence",
    cost: "O(n·w)",
    tags: ["lm", "long", "stream"],
    summary:
      "The sequence is cut into windows of w tokens. Each window attends to itself and its neighbouring windows: <code>look_backward</code> windows before and, when not causal, <code>look_forward</code> windows after. Attention is exact inside that band; tokens farther away are invisible to this layer.",
    uses: ["Language models that mix local layers with a few global ones (as in Longformer, Mistral's sliding window)", "Speech and audio, where context is mostly local", "Streaming: the cache never needs more than a few windows"],
    features: ["<code>exact_windowsize</code>: every query sees exactly w·look_backward keys behind it", "Rotary embeddings counted within each look-around window"],
    caveats: ["A single layer can't see beyond its window; information travels one window per layer"],
    params: [N(), CAUSAL(), { k: "w", label: "Window w", values: [2, 4, 8], def: 4 }, { k: "lb", label: "look_backward", values: [0, 1, 2], def: 1 }, { k: "lf", label: "look_forward", values: [0, 1, 2], def: 0 }, { k: "exactw", type: "bool", label: "exact_windowsize", def: false }],
    fix: (P) => {
      if (P.causal) P.lf = 0;
    },
    build(P, ctx) {
      const n = P.n;
      const w = P.w;
      const p = matrix(ctx, {
        title: "Attention weights",
        sub: `windows of ${w} tokens`,
        rows: tokRows(ctx, n),
        cols: tokCols(ctx, n),
        allow: (i, j) => {
          if (P.causal && j > i) return null;
          let ok;
          if (P.exactw) ok = j >= i - w * P.lb && j <= i + w * P.lf;
          else {
            const bi = Math.floor(i / w);
            const bj = Math.floor(j / w);
            ok = bj >= bi - P.lb && bj <= bi + P.lf;
          }
          return ok ? "window" : null;
        },
        sepCols: every(n, w),
        sepRows: every(n, w),
      });
      return { panels: [p] };
    },
    io: (P) => seqIO(P),
    flow: (P) => [
      projStep(P),
      { op: `Cut Q, K, V into windows of ${P.w}`, shape: `(b·h, ${Math.ceil(P.n / P.w)}, ${P.w}, d_h)`, note: "The sequence is padded to a multiple of the window size; the padding is always masked." },
      { op: "Gather each window's neighbours (look around)", shape: `(b·h, windows, ${P.w * (1 + P.lb + P.lf)}, d_h)`, note: `Each query window sees ${1 + P.lb + P.lf} key windows.` },
      { op: "Exact softmax attention within the band", shape: `(b·h, windows, ${P.w}, ${P.w * (1 + P.lb + P.lf)})`, note: "Causal and padding masks apply inside the band; with exact_windowsize, the band's ragged ends are masked too." },
      mergeStep(P),
    ],
    costFn: (n) => n * 512,
    costNote: "With a 256-token window and one window of look-back.",
    rustCode: "let cfg = LocalAttentionConfig::new(256, /* causal */ true).look_backward(1);\nlet attn = LocalMHA::new(512, 8, 64, cfg, /* rotary */ true, vb.pp(\"attn\"))?;",
  });

  R({
    id: "fastformer",
    name: "Fastformer",
    rust: "fastformer::Fastformer",
    family: "efficient",
    docs: "modules/efficient.md#fastformer",
    paper: "Wu et al. 2021",
    repo: "fast-transformer-pytorch",
    causal: "no",
    mask: true,
    exact: "different",
    input: "sequence",
    cost: "O(n·d)",
    tags: ["long", "encoder"],
    summary:
      "<b>Additive attention.</b> Instead of comparing tokens in pairs, all queries are pooled into one <b>global query</b>. It is multiplied into every key, and those are pooled into a <b>global key</b>, which is multiplied into every value. Each token sees the whole sequence only through these two global vectors.",
    uses: ["Fast encoders for long texts (news, recommendation)", "When pairwise interactions aren't needed"],
    features: ["Linear cost: two pooling steps of n weights each", "Optional rotary embeddings"],
    caveats: ["No causal mode", "No token-to-token weights: the model can't single out one other token"],
    params: [N()],
    focusPanel: 2,
    build(P, ctx) {
      const n = P.n;
      const rows = tokRows(ctx, n);
      const cols = tokCols(ctx, n);
      const wq = ctx.rand(301, 1);
      const wk = ctx.rand(302, 1);
      const alpha = softmax(rows.map((r) => ctx.s(wq, r.vec)));
      const gq = rows.reduce((acc, r, i) => add(acc, scale(r.vec, alpha[i])), new Array(ctx.D).fill(0));
      const pk = cols.map((c) => c.vec.map((x, d) => x * gq[d]));
      const beta = softmax(pk.map((p) => ctx.s(wk, p)));
      const one = (label) => [{ label, tok: null }];
      const p0 = matrix(ctx, { title: "1 · Pool all queries into one global query", rows: one("global q"), cols, mode: "given", rowName: "pool", colName: "token", allow: (_, j) => ({ cat: "summary", w: alpha[j] }), strip: false });
      const p1 = matrix(ctx, { title: "2 · Multiply it into every key; pool into a global key", rows: one("global k"), cols, mode: "given", rowName: "pool", colName: "token", allow: (_, j) => ({ cat: "summary", w: beta[j] }), strip: false });
      const p2 = matrix(ctx, {
        title: "3 · What each output depends on",
        rows,
        cols,
        mode: "given",
        allow: (i, j) => (i === j ? { cat: "exact", w: 0.5, tip: "its own query and value, multiplied by the global vectors" } : { cat: "summary", w: (alpha[j] + beta[j]) / 2, tip: `reaches token ${i} only through the global query (weight ${fmt(alpha[j], 3)}) and global key (${fmt(beta[j], 3)})` }),
      });
      return { panels: [p0, p1, p2], focusPanel: 2, defaultFocus: { p: 2, r: Math.floor(n * 0.6), c: 0 }, legend: { exact: "The token itself" } };
    },
    io: (P) => seqIO(P),
    flow: (P) => [
      projStep(P),
      { op: "α = softmax(w_q · qᵢ); global query = Σ αᵢ qᵢ", shape: "(b, h, 1, d_h)", note: "Additive attention: one learned vector scores every query, and the scores pool the queries into one." },
      { op: "pᵢ = global query ⊙ kᵢ; β = softmax(w_k · pᵢ); global key = Σ βᵢ pᵢ", shape: "(b, h, 1, d_h)", note: "Element-wise products, not dot products: the cost is n·d." },
      { op: "uᵢ = global key ⊙ vᵢ; output = W·uᵢ + qᵢ", shape: `(b, ${P.n}, dim)`, note: "Every token is modulated by the same global summary." },
    ],
    costFn: (n) => 3 * n,
    costNote: "Three passes of n element-wise operations.",
    rustCode: "let attn = Fastformer::new(512, 8, 64, /* rotary */ false, vb.pp(\"attn\"))?;",
  });

  R({
    id: "memory_compressed",
    name: "Memory-compressed attention",
    rust: "memory_compressed::MemoryCompressedAttention",
    family: "efficient",
    docs: "modules/efficient.md#memory-compressed-attention",
    paper: "Liu et al. 2018",
    repo: "memory-compressed-attention",
    causal: "yes",
    mask: true,
    exact: "approx",
    input: "sequence",
    cost: "O(n²/c)",
    tags: ["lm", "long"],
    summary:
      "Keys and values are <b>compressed along the sequence</b> by a strided convolution: every c tokens become one compressed token. Queries attend to these n/c compressed tokens plus a learned <b>null</b> key. In causal mode a query sees a compressed block only once the whole block is in its past.",
    uses: ["Decoder-only models over long inputs (the original paper summarised Wikipedia)", "A cheap global layer next to local layers"],
    features: ["Learned null key/value: always visible", "Causal block visibility", "Grouped strided convolution as the compressor"],
    caveats: ["Logits are scaled by dim^-0.5, not dim_head^-0.5, as in PyTorch", "PyTorch inverts the key mask; this port fixes it"],
    params: [N(16, [8, 16, 24, 32]), CAUSAL(), { k: "c", label: "Compression c", values: [2, 4], def: 2 }],
    focusPanel: 1,
    build(P, ctx) {
      const n = P.n;
      const c = P.c;
      const B = n / c;
      const cols = tokCols(ctx, n);
      const blocks = range(0, B).map((b) => ({ label: `block ${b}`, tok: null, vec: meanOf(cols.map((x) => x.vec), range(b * c, (b + 1) * c)) }));
      const kv = [{ label: "null", tok: null, vec: ctx.rand(401, 0.5) }, ...blocks];
      const p0 = matrix(ctx, {
        title: "1 · Every c tokens are compressed to one",
        rows: blocks,
        cols,
        mode: "given",
        rowName: "block",
        colName: "token",
        allow: (b, j) => (Math.floor(j / c) === b ? { cat: "summary", w: 1 } : null),
        sepCols: every(n, c),
        strip: false,
      });
      const p1 = matrix(ctx, {
        title: "2 · Queries attend to the null key and the compressed blocks",
        rows: tokRows(ctx, n),
        cols: kv,
        bands: [{ from: 1, to: 1 + B, label: "compressed" }],
        allow: (i, j) => {
          if (j === 0) return { cat: "special", tip: "learned null key: always visible" };
          const b = j - 1;
          if (P.causal && (b + 1) * c - 1 > i) return null;
          return { cat: "summary", tip: `block ${b} = tokens ${b * c}–${(b + 1) * c - 1}` };
        },
      });
      return { panels: [p0, p1], focusPanel: 1, defaultFocus: { p: 1, r: Math.floor(n * 0.6), c: 0 } };
    },
    io: (P) => seqIO(P),
    flow: (P) => [
      { op: "Project to Q, K, V", shape: `(b, ${P.n}, dim) ×3`, note: "" },
      { op: `Compress K and V with a stride-${P.c} convolution`, shape: `(b, ${P.n / P.c}, dim)`, note: "Each compressed token summarises c consecutive tokens." },
      { op: "Prepend a learned null key/value", shape: `(b, ${P.n / P.c + 1}, dim)`, note: "Gives every query, including the first ones in causal mode, something to attend to." },
      { op: "Scores, causal block mask, softmax", shape: `(b, h, ${P.n}, ${P.n / P.c + 1})`, note: "A block is visible once its last token is at or before the query." },
      mergeStep(P),
    ],
    costFn: (n) => (n * n) / 3,
    costNote: "With compression_factor = 3 (the PyTorch default).",
    rustCode: "// dim, heads, causal, compression_factor\nlet attn = MemoryCompressedAttention::new(512, 8, true, 3, vb.pp(\"attn\"))?;",
  });

  R({
    id: "rela",
    name: "ReLA (ReLU attention)",
    rust: "rela::ReLA",
    family: "efficient",
    docs: "modules/efficient.md#rela",
    paper: "Zhang et al. 2021",
    repo: "rela-transformer",
    causal: "yes",
    mask: true,
    exact: "different",
    input: "sequence",
    cost: "O(n²)",
    tags: ["lm", "encoder"],
    summary:
      "Replaces softmax with <b>ReLU</b>: every negative score becomes exactly zero, so the attention is naturally sparse and doesn't have to sum to one. A gated RMSNorm on each head's output keeps the scale under control.",
    uses: ["Machine translation and language modelling (the paper's tasks)", "When sparse, interpretable attention maps are wanted"],
    features: ["Exact zeros: empty cells inside the allowed region below", "Optional squared ReLU", "Learned memory key/values"],
    caveats: ["Still O(n²): it changes the attention function, not the cost"],
    params: [N(), CAUSAL(), { k: "sq", type: "bool", label: "Squared ReLU", def: false }, { k: "mem", label: "Memory key/values", values: [0, 2], def: 0 }],
    build(P, ctx) {
      const n = P.n;
      const mem = range(0, P.mem).map((i) => ({ label: "mem " + (i + 1), tok: null, vec: ctx.rand(60 + i, 0.9) }));
      const rows = tokRows(ctx, n);
      const cols = [...mem, ...tokCols(ctx, n)];
      const M = mem.length;
      let zeros = 0;
      let allowed = 0;
      const p = matrix(ctx, {
        title: "ReLU attention weights (not normalised)",
        rows,
        cols,
        mode: "raw",
        allow: (i, j) => {
          if (j >= M && P.causal && j - M > i) return null;
          allowed++;
          const s = ctx.s(rows[i].vec, cols[j].vec) - 0.6;
          const w = Math.max(0, s) ** (P.sq ? 2 : 1);
          if (w === 0) zeros++;
          return w === 0 ? null : { cat: j < M ? "memory" : "exact", w, tip: `relu(score) = ${fmt(w, 3)}` };
        },
      });
      return { panels: [p], note: `<b>${zeros}</b> of ${allowed} allowed (query, key) pairs have a negative score, so their weight is exactly zero.`, legend: { exact: "ReLU weight (positive score)", empty: "Zero weight (masked, or a negative score)" } };
    },
    io: (P) => seqIO(P),
    flow: (P) => [
      { op: "RMSNorm the input, then project to Q, K, V", shape: `(b, h, ${P.n}, d_h)`, note: "" },
      { op: "Scores Q·Kᵀ·scale", shape: `(b, h, ${P.n}, ${P.n + P.mem})`, note: "" },
      { op: P.sq ? "relu(score)²" : "relu(score)", shape: "", note: "No softmax, so the weights don't sum to one and many are exactly zero." },
      { op: "Weighted sum of values, then gated RMSNorm per head", shape: `(b, h, ${P.n}, d_h)`, note: "The norm rescales each head's output; a sigmoid gate from the input decides how much passes." },
      mergeStep(P),
    ],
    costFn: (n) => n * n,
    costNote: "Same cost as exact attention.",
    rustCode: "// dim, heads, dim_head, causal, num_memory_kv, relu_squared\nlet attn = ReLA::new(512, 8, 64, true, 0, false, vb.pp(\"attn\"))?;",
  });

  R({
    id: "taylor",
    name: "Taylor-series linear attention",
    rust: "taylor::TaylorSeriesLinearAttn",
    family: "efficient",
    docs: "modules/efficient.md#taylor-series-linear-attention",
    paper: "Arora et al. 2024 (Based)",
    repo: "taylor-series-linear-attention",
    causal: "yes",
    mask: true,
    exact: "approx",
    input: "sequence",
    cost: "O(n·d³)",
    tags: ["lm", "long", "stream"],
    summary:
      "Replaces <code>exp(q·k)</code> with its second-order Taylor expansion <code>1 + q·k + (q·k)²/2</code>. That polynomial can be written as a dot product of feature maps of size <code>1 + d + d²</code>, so the linear-attention trick applies. With small heads (d ≈ 16) it is close to softmax at a linear cost.",
    uses: ["Recurrent-style language models with a fixed-size state (Based)", "Recall-heavy tasks where plain linear attention is too blurry"],
    features: ["Feature map 1 ⊕ x ⊕ x⊗x/√2", "Options: one-headed kv, value-head gates, token shift, rotary"],
    caveats: ["The feature size grows with d², so keep dim_head small", "The causal path is tested against the non-causal module on every prefix, since PyTorch needs a CUDA kernel for it"],
    params: [N(), CAUSAL(false)],
    build(P, ctx) {
      const n = P.n;
      const rows = tokRows(ctx, n);
      const cols = tokCols(ctx, n);
      const p = matrix(ctx, {
        title: "Weights from 1 + s + s²/2",
        rows,
        cols,
        mode: "given",
        allow: (i, j) => {
          if (P.causal && j > i) return null;
          const s = ctx.s(rows[i].vec, cols[j].vec);
          return { cat: "kernel", w: 1 + s + (s * s) / 2 };
        },
      });
      const ex = exactRef(ctx, n, P.causal);
      return { panels: [p, ex], note: errNote(p, ex) + " The polynomial is always positive, so the weights stay valid." };
    },
    io: (P) => seqIO(P),
    flow: (P) => [
      projStep(P),
      { op: "Feature map φ(x) = [1, x, x⊗x/√2]", shape: `(b, h, ${P.n}, 1 + d + d²)`, note: "φ(q)·φ(k) = 1 + q·k + (q·k)²/2 exactly." },
      { op: P.causal ? "Prefix sums of φ(k) vᵀ" : "Summary φ(K)ᵀ V", shape: "(b, h, 1 + d + d², d_h)", note: "The state has a fixed size, independent of n." },
      { op: "Output = φ(Q) · summary / φ(Q) · Σφ(K)", shape: `(b, h, ${P.n}, d_h)`, note: "" },
      mergeStep(P),
    ],
    costFn: (n) => 2 * n * ((1 + 16 + 256) * 16) / 64,
    costNote: "With dim_head = 16, so the feature size is 273.",
    rustCode: "let mut cfg = TaylorConfig::new(512, 16, 8); // dim, dim_head, heads\ncfg.causal = true;\nlet attn = TaylorSeriesLinearAttn::new(cfg, vb.pp(\"attn\"))?;",
  });

  R({
    id: "long_short",
    name: "Long-Short Transformer",
    rust: "long_short::LongShortAttention",
    family: "efficient",
    docs: "modules/efficient.md#long-short-transformer",
    paper: "Zhu et al. 2021",
    repo: "long-short-transformer",
    causal: "yes",
    mask: true,
    exact: "approx",
    input: "sequence",
    cost: "O(n·(w + r·n/s))",
    tags: ["lm", "long"],
    summary:
      "Combines a <b>short-range</b> part (exact attention in a local window) with a <b>long-range</b> part: r global tokens per segment, made by a learned <b>dynamic projection</b> of the keys. Both go through one softmax. In causal mode a segment's global tokens become visible only once the query is at or past the segment's end.",
    uses: ["Long language-modelling and long-document tasks", "Images as sequences (the paper also tests ImageNet)"],
    features: ["Dual LayerNorm on the local and global keys", "Dynamic projection: the pooling weights depend on the content"],
    caveats: ["segment_size must divide window_size; causal needs r < segment_size"],
    params: [N(16, [16, 24, 32]), CAUSAL(), { k: "w", label: "Window w", values: [4, 8], def: 4 }, { k: "s", label: "Segment s", values: [2, 4], def: 4 }, { k: "r", label: "Global tokens r", values: [1, 2], def: 1 }],
    fix: (P) => {
      if (P.w % P.s) P.s = 2;
      if (P.causal && P.r >= P.s) P.r = 1;
      if (P.n % P.w) P.w = 4;
    },
    build(P, ctx) {
      const n = P.n;
      const { w, s, r } = P;
      const cols = tokCols(ctx, n);
      const proj = range(0, r).map((k) => ctx.rand(500 + k, 1));
      let globals = [];
      if (P.causal) {
        for (let g = 0; g < n / s; g++)
          for (let k = 0; k < r; k++) {
            const idx = range(g * s, (g + 1) * s);
            const p = softmax(idx.map((j) => ctx.s(proj[k], cols[j].vec)));
            globals.push({ label: `g${g}.${k + 1}`, tok: null, seg: g, idx, p, vec: idx.reduce((a, j, t) => add(a, scale(cols[j].vec, p[t])), new Array(ctx.D).fill(0)) });
          }
      } else {
        globals = range(0, r).map((k) => {
          const idx = range(0, n);
          const p = softmax(idx.map((j) => ctx.s(proj[k], cols[j].vec)));
          return { label: `g${k + 1}`, tok: null, seg: null, idx, p, vec: idx.reduce((a, j, t) => add(a, scale(cols[j].vec, p[t])), new Array(ctx.D).fill(0)) };
        });
      }
      const G = globals.length;
      const p = matrix(ctx, {
        title: "One softmax over global tokens and the local window",
        rows: tokRows(ctx, n),
        cols: [...globals, ...cols],
        bands: [{ from: 0, to: G, label: "global" }, { from: G, to: G + n, label: "tokens" }],
        allow: (i, j) => {
          if (j < G) {
            const g = globals[j];
            if (P.causal && i < (g.seg + 1) * s - 1) return null;
            return { cat: "summary", tip: g.seg == null ? "a global token pooled from the whole sequence" : `pooled from segment ${g.seg} (tokens ${g.seg * s}–${(g.seg + 1) * s - 1})` };
          }
          const t = j - G;
          if (P.causal && t > i) return null;
          const bi = Math.floor(i / w);
          const bj = Math.floor(t / w);
          return bj >= bi - 1 && bj <= bi + (P.causal ? 0 : 1) ? "window" : null;
        },
        sepCols: every(n, w, G),
        sepRows: every(n, w),
      });
      const p2 = matrix(ctx, {
        title: "The dynamic projection: how each global token pools the keys",
        rows: globals,
        cols,
        mode: "given",
        rowName: "global token",
        colName: "token",
        allow: (gi, j) => {
          const g = globals[gi];
          const t = g.idx.indexOf(j);
          return t < 0 ? null : { cat: "summary", w: g.p[t] };
        },
        strip: false,
        sepCols: P.causal ? every(n, s) : null,
      });
      return { panels: [p, p2] };
    },
    io: (P) => seqIO(P),
    flow: (P) => [
      projStep(P),
      { op: "Short range: gather each window and its neighbours", shape: `(b·h, windows, ${P.w}, ${P.w * (P.causal ? 2 : 3)})`, note: "As in local attention." },
      { op: `Long range: a learned projection pools ${P.causal ? "each segment" : "the sequence"} into r global tokens`, shape: `(b·h, ${P.causal ? (P.n / P.s) * P.r : P.r}, d_h)`, note: "The pooling weights are a softmax over the tokens, computed from the keys themselves." },
      { op: "LayerNorm each part, concatenate, one softmax", shape: "", note: "The dual normalisation keeps the local and global scores on the same scale." },
      mergeStep(P),
    ],
    costFn: (n) => n * (384 + n / 16),
    costNote: "Window 128 (3 windows visible), segment 16, r = 1.",
    rustCode: "// dim, heads, dim_head, causal, window_size, segment_size, r\nlet attn = LongShortAttention::new(512, 8, 64, true, 128, 16, 1, vb.pp(\"attn\"))?;",
  });

  R({
    id: "h_transformer",
    name: "H-Transformer-1D",
    rust: "h_transformer::HAttention1D",
    family: "efficient",
    docs: "modules/efficient.md#h-transformer-1d",
    paper: "Zhu & Soricut 2021",
    repo: "h-transformer-1d",
    causal: "no",
    mask: true,
    exact: "approx",
    input: "sequence",
    cost: "O(n)",
    tags: ["long", "encoder"],
    summary:
      "A <b>hierarchical matrix</b>. Nearby tokens are attended to at full resolution; farther tokens are seen at coarser resolution, averaged in groups of 2, 4, 8… The coarser the level, the bigger the group. All levels are summed, so the total cost is linear.",
    uses: ["Long-range benchmarks (Long Range Arena)", "Encoders over long sequences where distant detail matters less"],
    features: ["Sequence padded to a power of two and coarsened into a pyramid", "Optional rotary embeddings"],
    caveats: ["No causal mode", "Padded length must be at least 4 · block_size"],
    params: [N(16, [16, 32]), { k: "b", label: "Block size", values: [2, 4], def: 2 }],
    build(P, ctx) {
      const n = P.n;
      const b = P.b;
      const rows = tokRows(ctx, n);
      const cols = tokCols(ctx, n);
      const level = (i, j) => {
        if (Math.floor(i / b) === Math.floor(j / b)) return 0;
        for (let l = 0; (b << l) <= n; l++) if ((Math.floor(i / (b << l)) ^ 1) === Math.floor(j / (b << l))) return l;
        return -1;
      };
      const p = matrix(ctx, {
        title: "Resolution at which each key is seen",
        sub: "lighter = coarser (averaged with more neighbours)",
        rows,
        cols,
        mode: "given",
        allow: (i, j) => {
          const l = level(i, j);
          if (l < 0) return null;
          const g = 1 << l;
          const qi = meanOf(rows.map((r) => r.vec), range(Math.floor(i / g) * g, Math.floor(i / g) * g + g));
          const kj = meanOf(cols.map((c) => c.vec), range(Math.floor(j / g) * g, Math.floor(j / g) * g + g));
          return { cat: l === 0 ? "exact" : "summary", w: Math.exp(ctx.s(qi, kj)) / g, tip: l === 0 ? "level 0: full resolution" : `level ${l}: seen as the average of ${g} tokens (${Math.floor(j / g) * g}–${Math.floor(j / g) * g + g - 1})` };
        },
        sepCols: every(n, b),
        sepRows: every(n, b),
      });
      return { panels: [p], legend: { exact: "Full resolution (level 0)", summary: "Coarser levels: groups of 2, 4, 8 … tokens averaged" } };
    },
    io: (P) => seqIO(P),
    flow: (P) => [
      projStep(P),
      { op: "Pad to a power of two; build a pyramid by averaging pairs", shape: `levels: ${P.n}, ${P.n / 2}, ${P.n / 4}, …`, note: "q and k are averaged and v summed over pairs at each level." },
      { op: `Level 0: attention within diagonal blocks of ${P.b} and their sibling blocks`, shape: "", note: "Full-resolution attention for nearby tokens." },
      { op: "Each coarser level: attention to the sibling block only", shape: "", note: "At level l, one coarse key stands for 2^l tokens, so far-away tokens cost the same as nearby ones." },
      { op: "Sum all levels and normalise", shape: `(b, h, ${P.n}, d_h)`, note: "Each level subtracts its own row max before exp; the sums are combined without rescaling, as in PyTorch." },
      mergeStep(P),
    ],
    costFn: (n) => n * 512,
    costNote: "With block_size = 128.",
    rustCode: "// dim, heads, dim_head, block_size, rotary\nlet attn = HAttention1D::new(512, 8, 64, 128, false, vb.pp(\"attn\"))?;",
  });

  R({
    id: "gau",
    name: "GAU (gated attention unit)",
    rust: "flash::Gau",
    family: "efficient",
    docs: "modules/efficient.md#gau-and-flash",
    paper: "Hua et al. 2022",
    repo: "FLASH-pytorch",
    causal: "yes",
    mask: true,
    exact: "different",
    input: "sequence",
    cost: "O(n²)",
    tags: ["lm", "encoder"],
    summary:
      "One <b>single-head</b> layer that replaces both attention and the feed-forward block. Scores use <b>squared ReLU</b> (or a Laplace function) instead of softmax, and the attention output is multiplied element-wise by a learned <b>gate</b> computed from the input.",
    uses: ["Replacing a transformer block (attention + MLP) with one cheaper layer", "The building block of FLASH"],
    features: ["Queries and keys share one projection, with per-dimension scales and offsets", "Squared-ReLU or Laplace attention", "Adds its input back (<code>+ x</code>)"],
    caveats: ["Quadratic over the whole sequence; FLASH is the long-sequence version"],
    params: [N(), CAUSAL(false)],
    build(P, ctx) {
      const n = P.n;
      const rows = tokRows(ctx, n);
      const cols = tokCols(ctx, n);
      return {
        panels: [
          matrix(ctx, {
            title: "relu(score)² / n weights",
            rows,
            cols,
            mode: "raw",
            allow: (i, j) => {
              if (P.causal && j > i) return null;
              const w = Math.max(0, ctx.s(rows[i].vec, cols[j].vec) - 0.4) ** 2 / n;
              return w > 0 ? { cat: "exact", w } : null;
            },
          }),
        ],
        legend: { exact: "Squared-ReLU weight" },
      };
    },
    io: (P) => ({ ...seqIO(P), out: [["y", `(b, ${P.n}, dim)`, "includes the residual x"]] }),
    flow: (P) => [
      { op: "Norm; project to a value branch v and a gate branch u (expanded width), and a shared z", shape: `v,u (b, ${P.n}, 2·dim)  z (b, ${P.n}, 128)`, note: "z is small (query_key_dim); queries and keys are z times different learned scales and offsets." },
      { op: "Scores q·kᵀ / n; squared ReLU", shape: `(b, ${P.n}, ${P.n})`, note: "One head only; the gate makes up for it." },
      { op: "Attention output = weights · v; multiply by the gate u", shape: `(b, ${P.n}, 2·dim)`, note: "Gating is what lets one head be enough." },
      { op: "Output projection, add x", shape: `(b, ${P.n}, dim)`, note: "" },
    ],
    costFn: (n) => n * n,
    costNote: "Single head, quadratic.",
    rustCode: "// dim, query_key_dim, expansion_factor, add_residual, causal, laplace_attn_fn, norm\nlet gau = Gau::new(512, 128, 2.0, true, true, false, FlashNorm::LayerNorm, vb.pp(\"gau\"))?;",
  });

  R({
    id: "flash",
    name: "FLASH (mixed-chunk attention)",
    rust: "flash::Flash",
    family: "efficient",
    docs: "modules/efficient.md#gau-and-flash",
    paper: "Hua et al. 2022",
    repo: "FLASH-pytorch",
    causal: "yes",
    mask: true,
    exact: "approx",
    input: "sequence",
    cost: "O(n·g)",
    tags: ["lm", "long"],
    summary:
      "A GAU whose attention is split in two: <b>quadratic</b> (squared ReLU) attention <b>inside groups</b> of g tokens, plus <b>linear</b> attention <b>across groups</b>. In causal mode the linear part only carries information from earlier groups, through a running sum.",
    uses: ["Long-context language models at linear cost", "Replacing transformer blocks with a cheaper, gated layer"],
    features: ["Token shift", "Rotary embeddings", "Laplace attention", "Reduce-group option for the linear part"],
    caveats: ["Within a group it is exact; across groups it only sees a summary"],
    params: [N(16, [8, 16, 24, 32]), CAUSAL(), { k: "g", label: "Group size g", values: [2, 4, 8], def: 4 }],
    build(P, ctx) {
      const n = P.n;
      const g = P.g;
      const rows = tokRows(ctx, n);
      const cols = tokCols(ctx, n);
      return {
        panels: [
          matrix(ctx, {
            title: "Quadratic inside groups, linear across groups",
            rows,
            cols,
            mode: "raw",
            allow: (i, j) => {
              const gi = Math.floor(i / g);
              const gj = Math.floor(j / g);
              const s = ctx.s(rows[i].vec, cols[j].vec);
              if (gi === gj) {
                if (P.causal && j > i) return null;
                return { cat: "exact", w: Math.max(0.02, Math.max(0, s - 0.3) ** 2 / g) };
              }
              if (P.causal && gj > gi) return null;
              return { cat: "kernel", w: Math.abs(s) / n, tip: `group ${gj}: reached through the linear (summary) part` };
            },
            sepCols: every(n, g),
            sepRows: every(n, g),
          }),
        ],
        legend: { exact: "Quadratic attention within the group", kernel: "Linear attention across groups (through a running summary)" },
      };
    },
    io: (P) => ({ ...seqIO(P), out: [["y", `(b, ${P.n}, dim)`, "includes the residual x"]] }),
    flow: (P) => [
      { op: "Norm, token shift; project to v, gate u and shared z", shape: `(b, ${P.n}, …)`, note: "As in GAU." },
      { op: `Group the sequence into ${Math.ceil(P.n / P.g)} groups of ${P.g}`, shape: `(b, ${Math.ceil(P.n / P.g)}, ${P.g}, …)`, note: "Padded to a multiple of the group size." },
      { op: "Quadratic: squared-ReLU attention inside each group", shape: `(b, groups, ${P.g}, ${P.g})`, note: "Exact and local." },
      { op: P.causal ? "Linear: running sum of kᵀv over earlier groups" : "Linear: kᵀv summed over all groups", shape: "(b, groups, d_qk, 2·dim)", note: "A fixed-size summary carries long-range information." },
      { op: "Add both parts, gate with u, project, add x", shape: `(b, ${P.n}, dim)`, note: "" },
    ],
    costFn: (n) => n * 256 + n * 64,
    costNote: "Group size 256.",
    rustCode: "let mut cfg = FlashConfig::new(512, /* group_size */ 256, /* query_key_dim */ 128);\ncfg.causal = true;\nlet flash = Flash::new(cfg, vb.pp(\"flash\"))?;",
  });

  R({
    id: "agent",
    name: "Agent attention",
    rust: "agent::AgentSelfAttention",
    family: "efficient",
    docs: "modules/efficient.md#agent-attention",
    paper: "Han et al. 2023",
    repo: "agent-attention-pytorch",
    causal: "no",
    mask: true,
    exact: "approx",
    input: "sequence",
    cost: "O(n·a)",
    tags: ["long", "vision", "encoder"],
    summary:
      "A few learned <b>agent tokens</b> act as go-betweens. First the agents attend to all keys and values and gather information. Then every query attends to the agents. Two softmaxes of size n × a replace one of size n × n.",
    uses: ["Vision transformers and diffusion models with many tokens", "Encoders where a small set of summaries is enough"],
    features: ["Talking heads on both attention maps", "Per-head sigmoid output gate", "<code>forward_with_agents</code> also returns the agent tokens"],
    caveats: ["No causal mode"],
    params: [N(), { k: "a", label: "Agent tokens a", values: [2, 4, 8], def: 4 }],
    focusPanel: 1,
    build(P, ctx) {
      const n = P.n;
      const agents = range(0, P.a).map((k) => ({ label: "agent " + (k + 1), tok: null, vec: ctx.rand(600 + k, 1.1) }));
      const p0 = matrix(ctx, { title: "1 · Agents gather from all keys", rows: agents, cols: tokCols(ctx, n), rowName: "agent", colName: "token", allow: () => "summary", strip: false });
      const p1 = matrix(ctx, { title: "2 · Queries read from the agents", rows: tokRows(ctx, n), cols: agents, allow: () => "summary" });
      return { panels: [p0, p1], focusPanel: 1, defaultFocus: { p: 1, r: Math.floor(n * 0.6), c: 0 } };
    },
    io: (P) => ({ ...seqIO(P), extraOut: [["agents", `(b, h, ${P.a}, d_h)`, "with <code>forward_with_agents</code>"]] }),
    flow: (P) => [
      projStep(P),
      { op: "Agents attend to the keys: softmax(A·Kᵀ)·V", shape: `(b, h, ${P.a}, d_h)`, note: "The agents are learned vectors, not tokens of the input." },
      { op: "Queries attend to the agents: softmax(Q·Aᵀ)·(agent values)", shape: `(b, h, ${P.n}, d_h)`, note: "Each token reads the gathered summaries." },
      { op: "Optional talking heads and sigmoid gate", shape: "", note: "Talking heads mix the attention maps across heads." },
      mergeStep(P),
    ],
    costFn: (n) => 2 * n * 64,
    costNote: "With 64 agent tokens.",
    rustCode: "// dim, num_agent_tokens, heads, dim_head, talking_heads, gate\nlet attn = AgentSelfAttention::new(512, 64, 8, 64, true, true, vb.pp(\"attn\"))?;",
  });

  // ================================================================= SPARSE

  R({
    id: "sinkhorn",
    name: "Sinkhorn attention",
    rust: "sinkhorn::SinkhornSelfAttention",
    family: "sparse",
    docs: "modules/sparse.md#sinkhorn-attention",
    paper: "Tay et al. 2020",
    repo: "sinkhorn-transformer",
    causal: "approx",
    mask: true,
    exact: "restricted",
    input: "sequence",
    cost: "O(n·B·(1+top))",
    tags: ["long", "lm"],
    summary:
      "The sequence is split into <b>buckets</b>. A small <b>sort net</b> scores, for every query bucket, how useful each key bucket would be, and each query bucket attends to its own bucket plus its top choices. In causal mode the choice is among a learned null bucket and earlier buckets only.",
    uses: ["Long sequences where related content is far apart", "Language modelling and document classification"],
    features: ["Differentiable top-k picks (weighted by their probability)", "Sortcut: all query buckets share the same top buckets", "Local-attention heads", "Causal mode rotates half the heads so bucket boundaries differ"],
    caveats: ["The sort net sees masked tokens too", "Only the deterministic mode is ported, not Gumbel-Sinkhorn sampling"],
    params: [N(16, [8, 16, 24, 32]), CAUSAL(false), { k: "B", label: "Bucket size", values: [2, 4], def: 4 }, { k: "top", label: "Buckets chosen", values: [1, 2], def: 1 }],
    build(P, ctx) {
      const n = P.n;
      const B = P.B;
      const nb = n / B;
      const rows = tokRows(ctx, n);
      const cols = tokCols(ctx, n);
      const mq = range(0, nb).map((b) => meanOf(rows.map((r) => r.vec), range(b * B, (b + 1) * B)));
      const mk = range(0, nb).map((b) => meanOf(cols.map((r) => r.vec), range(b * B, (b + 1) * B)));
      const chosen = range(0, nb).map((a) => {
        const cands = P.causal ? [-1, ...range(0, a)] : range(0, nb);
        const scored = cands.map((b) => ({ b, s: b < 0 ? 0 : ctx.s(mq[a], mk[b]) })).sort((x, y) => y.s - x.s);
        return scored.slice(0, P.top).map((x) => x.b);
      });
      const nullCol = P.causal ? [{ label: "null", tok: null, vec: ctx.rand(700, 0.5) }] : [];
      const C = nullCol.length;
      const p = matrix(ctx, {
        title: "Own bucket plus the buckets the sort net picked",
        rows,
        cols: [...nullCol, ...cols],
        bands: C ? [{ from: 0, to: 1, label: "null" }] : null,
        allow: (i, j) => {
          const a = Math.floor(i / B);
          if (j < C) return chosen[a].includes(-1) ? { cat: "special", tip: "the learned null bucket was picked" } : null;
          const t = j - C;
          const bj = Math.floor(t / B);
          if (bj === a) return P.causal && t > i ? null : "window";
          return chosen[a].includes(bj) ? { cat: "routed", tip: `bucket ${bj} was picked by the sort net for bucket ${a}` } : null;
        },
        sepCols: every(n, B, C),
        sepRows: every(n, B),
      });
      const sort = grid({
        title: "Sort-net scores: query bucket × key bucket",
        nr: nb,
        nc: nb,
        hover: "none",
        rowLabel: (a) => "bucket " + a,
        colLabel: (b) => "" + b,
        cell: (a, b) => {
          if (P.causal && b >= a) return null;
          return { cat: chosen[a].includes(b) ? "routed" : "summary", w: Math.exp(ctx.s(mq[a], mk[b])) };
        },
      });
      return { panels: [p, sort], legend: { window: "Own bucket (local)", summary: "Sort-net score (not picked)" } };
    },
    io: (P) => seqIO(P),
    flow: (P) => [
      projStep(P),
      { op: `Split into ${P.n / P.B} buckets of ${P.B}; summarise each by its mean`, shape: `(b, h, ${P.n / P.B}, d_h)`, note: "" },
      { op: "Sort net: score every (query bucket, key bucket) pair", shape: `(b, h, ${P.n / P.B}, ${P.n / P.B})`, note: "Bucket-level scores are cheap: (n/B)² instead of n²." },
      { op: `Pick the top ${P.top} key bucket(s) per query bucket`, shape: "", note: P.causal ? "Causal: only a learned null bucket and earlier buckets are candidates." : "Each pick is weighted by its softmax probability (the differentiable top-k)." },
      { op: "Attend to the own bucket plus the picked buckets", shape: `(b, h, ${P.n}, ${P.B * (1 + P.top)})`, note: "Exact softmax over the gathered keys." },
      mergeStep(P),
    ],
    costFn: (n) => n * 128 + (n / 64) ** 2,
    costNote: "Buckets of 64, one picked bucket.",
    rustCode: "// dim, heads, dim_head, bucket_size, max_seq_len\nlet mut cfg = SinkhornConfig::new(512, 8, 64, 64, 4096);\ncfg.causal = true;\nlet attn = SinkhornSelfAttention::new(cfg, vb.pp(\"attn\"))?;",
  });

  // PCA to 2-D for the scatter plots
  function pca2(vs) {
    const m = mean(vs);
    const X = vs.map((v) => v.map((x, i) => x - m[i]));
    const C = matmul(transpose(X), X);
    const comps = [];
    for (let c = 0; c < 2; c++) {
      let v = C.map((_, i) => (i === c ? 1 : 0.3));
      for (let it = 0; it < 50; it++) {
        let w = C.map((row) => dot(row, v));
        comps.forEach((u) => (w = add(w, scale(u, -dot(w, u)))));
        v = scale(w, 1 / (norm(w) || 1));
      }
      comps.push(v);
    }
    return { m, comps, proj: (v) => comps.map((u) => dot(v.map((x, i) => x - m[i]), u)) };
  }

  function scatter(app, width, pts, opts) {
    const W = Math.min(width, 360);
    const H = 240;
    const all = [...pts.map((p) => p.xy), ...(opts.centers || []).map((c) => c.xy)];
    const xs = all.map((p) => p[0]);
    const ys = all.map((p) => p[1]);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const X = (x) => 20 + ((x - x0) / (x1 - x0 || 1)) * (W - 40);
    const Y = (y) => 20 + ((y - y0) / (y1 - y0 || 1)) * (H - 40);
    const parts = [];
    (opts.lines || []).forEach(([a, b, cls]) => parts.push(`<line class="${cls || "av-wire"}" x1="${X(a[0])}" y1="${Y(a[1])}" x2="${X(b[0])}" y2="${Y(b[1])}"/>`));
    (opts.centers || []).forEach((c) => parts.push(`<path class="av-centroid" d="M${X(c.xy[0]) - 6},${Y(c.xy[1]) - 6}l12,12m0,-12l-12,12"/><text class="av-label" x="${X(c.xy[0]) + 8}" y="${Y(c.xy[1]) - 6}">${esc(c.label)}</text>`));
    pts.forEach((p, i) => {
      parts.push(`<circle class="${p.cls || "av-pt"}" cx="${X(p.xy[0])}" cy="${Y(p.xy[1])}" r="${p.focus ? 7 : 5}" ${p.op != null ? `fill-opacity="${p.op}"` : ""}/>`);
      parts.push(`<text class="av-label" x="${X(p.xy[0]) + 7}" y="${Y(p.xy[1]) + 3}">${esc(p.label)}</text>`);
    });
    const el = document.createElement("div");
    el.className = "av-svg";
    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img">${parts.join("")}</svg>`;
    if (opts.onPick) {
      el.querySelector("svg").addEventListener("click", (ev) => {
        const rect = ev.currentTarget.getBoundingClientRect();
        const x = ((ev.clientX - rect.left) / rect.width) * W;
        const y = ((ev.clientY - rect.top) / rect.height) * H;
        let best = 0;
        pts.forEach((p, i) => {
          if (Math.hypot(X(p.xy[0]) - x, Y(p.xy[1]) - y) < Math.hypot(X(pts[best].xy[0]) - x, Y(pts[best].xy[1]) - y)) best = i;
        });
        opts.onPick(best);
      });
    }
    return el;
  }

  R({
    id: "routing",
    name: "Routing attention",
    rust: "routing::RoutingAttention",
    family: "sparse",
    docs: "modules/sparse.md#routing-attention",
    paper: "Roy et al. 2020",
    repo: "routing-transformer",
    causal: "approx",
    mask: true,
    exact: "restricted",
    input: "sequence",
    cost: "O(n^1.5)",
    tags: ["long", "lm"],
    summary:
      "Queries and keys are assigned to learned <b>k-means centroids</b>. Each centroid takes its w closest queries and w closest keys, and attention runs only inside each cluster. Tokens about similar things end up attending to each other, wherever they are in the sequence. In the toy text the words come from four topics, so the clusters group them.",
    uses: ["Long-document language modelling (PG-19, Wikipedia)", "Music and image generation with long-range repeats"],
    features: ["Shared-QK routing", "Local-attention heads alongside routed ones", "Memory key/values per cluster in causal mode"],
    caveats: ["Routing sees the whole sequence, so causal mode isn't strictly causal", "A query that no cluster picks outputs zero", "The k-means EMA update and commitment loss (training) aren't implemented"],
    params: [N(16, [8, 16, 24, 32]), CAUSAL(false), { k: "k", label: "Clusters", values: [2, 4], def: 2 }],
    build(P, ctx, S) {
      const n = P.n;
      const K = P.k;
      const w = n / K;
      const rows = tokRows(ctx, n);
      const cols = tokCols(ctx, n);
      const unit = (v) => scale(v, 1 / (norm(v) || 1));
      // k-means on the keys, seeded with spread-out tokens
      let mu = range(0, K).map((c) => unit(cols[Math.floor((c * n) / K + n / (2 * K))].vec));
      for (let it = 0; it < 8; it++) {
        const groups = mu.map(() => []);
        cols.forEach((c) => {
          const v = unit(c.vec);
          let best = 0;
          mu.forEach((m, i) => (dot(v, m) > dot(v, mu[best]) ? (best = i) : 0));
          groups[best].push(v);
        });
        mu = mu.map((m, i) => (groups[i].length ? unit(mean(groups[i])) : m));
      }
      const topw = (vecs, m) => vecs.map((v, i) => [dot(unit(v), m), i]).sort((a, b) => b[0] - a[0]).slice(0, w).map((x) => x[1]);
      const Qc = mu.map((m) => topw(rows.map((r) => r.vec), m));
      const Kc = mu.map((m) => topw(cols.map((c) => c.vec), m));
      const weights = rows.map((r, i) => {
        const acc = new Array(n).fill(0);
        const used = Qc.map((q, c) => (q.includes(i) ? c : -1)).filter((c) => c >= 0);
        used.forEach((c) => {
          const keys = Kc[c].filter((j) => !(P.causal && j > i));
          if (!keys.length) return;
          const p = softmax(keys.map((j) => ctx.s(r.vec, cols[j].vec)));
          keys.forEach((j, t) => (acc[j] += p[t] / used.length));
        });
        return { acc, used };
      });
      const p = matrix(ctx, {
        title: "Attention inside the clusters",
        rows,
        cols,
        mode: "raw",
        allow: (i, j) => {
          const { acc, used } = weights[i];
          if (acc[j] <= 0) return null;
          return { cat: "routed", w: acc[j], tip: `shares cluster ${used.filter((c) => Kc[c].includes(j)).map((c) => c + 1).join(", ")} with the query` };
        },
      });
      const pc = pca2(cols.map((c) => c.vec));
      const fr = S.focus && S.focus.p === 0 && !S.initial ? S.focus.r : Math.floor(n * 0.6);
      const fUsed = weights[fr] ? weights[fr].used : [];
      const scat = {
        kind: "custom",
        title: "Tokens and centroids (2-D projection) · click a token",
        cats: ["routed"],
        render: (application, width) =>
          scatter(
            application,
            width,
            cols.map((c, j) => ({
              xy: pc.proj(c.vec),
              label: `${j}:${c.label}`,
              focus: j === fr,
              cls: j === fr ? "av-pt av-pt--focus" : fUsed.some((u) => Kc[u].includes(j)) ? "av-pt c-routed" : "av-pt",
            })),
            {
              centers: mu.map((m, c) => ({ xy: pc.proj(scale(m, norm(mean(cols.map((x) => x.vec))) || 1)), label: `centroid ${c + 1}` })),
              onPick: (j) => {
                application.focus = { p: 0, r: j, c: 0 };
                application.renderStage();
              },
            },
          ),
      };
      const nobody = weights.filter((x) => !x.used.length).length;
      return {
        panels: [p, scat],
        note: nobody ? `<b>${nobody}</b> quer${nobody > 1 ? "ies were" : "y was"} picked by no cluster and output${nobody > 1 ? "" : "s"} zero (empty rows).` : null,
      };
    },
    io: (P) => seqIO(P),
    flow: (P) => [
      projStep(P),
      { op: `Assign queries and keys to ${P.k} k-means centroids`, shape: `(h, ${P.k}, d_h)`, note: "The centroids are learned (by an EMA during training) and fixed at inference." },
      { op: `Each centroid takes its ${P.n / P.k} closest queries and keys`, shape: `(b, h, ${P.k}, ${P.n / P.k}, d_h)`, note: "A token can be in several clusters, or in none." },
      { op: "Exact attention inside each cluster", shape: `(b, h, ${P.k}, ${P.n / P.k}, ${P.n / P.k})`, note: P.causal ? "Causal masking by position inside the cluster." : "" },
      { op: "Scatter back; average over the clusters that picked each query", shape: `(b, h, ${P.n}, d_h)`, note: "" },
      mergeStep(P),
    ],
    costFn: (n) => n * Math.sqrt(n) * 2,
    costNote: "With √n clusters of √n tokens.",
    rustCode: "// dim, heads, dim_head, max_seq_len, window_size\nlet mut cfg = RoutingConfig::new(512, 8, 64, 4096, 64);\ncfg.local_attn_heads = 4;\nlet attn = RoutingAttention::new(cfg, vb.pp(\"attn\"))?;",
  });

  R({
    id: "reformer",
    name: "Reformer (LSH attention)",
    rust: "reformer::LshSelfAttention",
    family: "sparse",
    docs: "modules/sparse.md#reformer-lsh-attention",
    paper: "Kitaev et al. 2020",
    repo: "reformer-pytorch",
    causal: "approx",
    mask: true,
    exact: "restricted",
    input: "sequence",
    cost: "O(n·B·rounds)",
    tags: ["long", "lm"],
    summary:
      "Queries and keys are shared. A <b>random rotation hashes</b> every vector into a bucket (angular LSH), so similar vectors usually share a bucket. The sequence is <b>sorted by bucket</b> and cut into chunks, and each chunk attends to itself and the previous chunk. Several hash rounds are combined to catch pairs one round missed.",
    uses: ["Very long sequences on limited memory (with reversible layers)", "Tasks where relevant tokens are similar in content, like copying and retrieval"],
    features: ["Multi-round hashing", "Memory key/values", "Exact shared-QK attention for short inputs", "Seeded rotations in Rust, or pass your own"],
    caveats: ["A token attends to itself only when nothing else is available", "PyTorch draws new rotations every call; Rust uses fixed seeded ones", "Hashing sees the whole sequence, so causal mode isn't strictly causal"],
    params: [N(16, [8, 16, 24, 32]), CAUSAL(false), { k: "B", label: "Bucket size", values: [2, 4], def: 2 }, { k: "rounds", label: "Hash rounds", values: [1, 2, 3], def: 2 }, { k: "across", type: "bool", label: "attend_across_buckets", def: true }],
    build(P, ctx, S) {
      const n = P.n;
      const B = P.B;
      const nb = n / B;
      const vecs = tokCols(ctx, n).map((c) => c.vec);
      const rounds = range(0, P.rounds).map((r) => {
        const rng = mulberry32(ctx.seed * 997 + r * 13 + 5);
        const Rm = range(0, ctx.D).map(() => range(0, nb / 2).map(() => gauss(rng)));
        const bucket = vecs.map((v) => {
          const pr = range(0, nb / 2).map((c) => v.reduce((s, x, d) => s + x * Rm[d][c], 0));
          const all = [...pr, ...pr.map((x) => -x)];
          return all.indexOf(Math.max(...all));
        });
        const order = range(0, n).sort((a, b) => bucket[a] - bucket[b] || a - b);
        const pos = new Array(n);
        order.forEach((t, k) => (pos[t] = k));
        return { bucket, order, pos };
      });
      const cand = (r, i) => {
        const { pos, order, bucket } = rounds[r];
        const ch = Math.floor(pos[i] / B);
        const prev = (ch - 1 + nb) % nb;
        let js = [...order.slice(ch * B, ch * B + B), ...order.slice(prev * B, prev * B + B)];
        if (!P.across) js = js.filter((j) => bucket[j] === bucket[i]);
        if (P.causal) js = js.filter((j) => j <= i);
        const others = js.filter((j) => j !== i);
        return others.length ? others : js.filter((j) => j === i);
      };
      const W = range(0, n).map((i) => {
        const acc = new Array(n).fill(0);
        const per = range(0, P.rounds).map((r) => {
          const js = cand(r, i);
          const ls = js.map((j) => ctx.s(vecs[i], vecs[j]));
          const m = Math.max(...ls);
          const lse = m + Math.log(ls.reduce((a, l) => a + Math.exp(l - m), 0));
          return { js, p: softmax(ls), lse };
        });
        const z = softmax(per.map((x) => x.lse));
        per.forEach((x, r) => x.js.forEach((j, t) => (acc[j] += z[r] * x.p[t])));
        return acc;
      });
      const p = matrix(ctx, {
        title: "Union of the chunks each token lands in",
        rows: tokRows(ctx, n),
        cols: tokCols(ctx, n),
        mode: "raw",
        allow: (i, j) => {
          if (W[i][j] <= 0) return null;
          const rs = range(0, P.rounds).filter((r) => cand(r, i).includes(j)).map((r) => r + 1);
          return { cat: i === j ? "special" : "routed", w: W[i][j], tip: i === j ? "itself: only because nothing else was available" : `same or previous chunk in round${rs.length > 1 ? "s" : ""} ${rs.join(", ")}` };
        },
      });
      const fr = S.focus && S.focus.p === 0 ? S.focus.r : Math.floor(n * 0.6);
      const sorted = grid({
        title: "Each round: tokens sorted by hash bucket, cut into chunks",
        sub: "numbers are token positions; coloured = what the highlighted query sees",
        nr: P.rounds,
        nc: n,
        hover: "none",
        rowLabel: (r) => "round " + (r + 1),
        colLabel: (k) => "",
        noLabels: false,
        cell: (r, k) => {
          const t = rounds[r].order[k];
          const seen = cand(r, fr).includes(t);
          return { cat: t === fr ? "special" : seen ? "routed" : null, text: t, w: null };
        },
        sepCols: every(n, B),
      });
      sorted.colLabel = null;
      return { panels: [p, sorted], legend: { special: "The query itself", routed: "Same or previous chunk after sorting by bucket" } };
    },
    io: (P) => seqIO(P),
    flow: (P) => [
      { op: "Project to shared query-keys and values", shape: `QK, V (b, h, ${P.n}, d_h)`, note: "Shared QK makes a query and its own key identical, which is why self-attention is masked." },
      { op: `Hash: random rotation, bucket = argmax([xR, −xR])`, shape: `${P.rounds} × (b, h, ${P.n}) bucket ids`, note: "Vectors pointing in similar directions usually land in the same bucket." },
      { op: "Sort the sequence by (bucket, position); cut into chunks", shape: `(b, h, ${P.rounds * (P.n / P.B)}, ${P.B}, d_h)`, note: "Similar tokens are now next to each other." },
      { op: "Each chunk attends to itself and the previous chunk", shape: `(…, ${P.B}, ${2 * P.B})`, note: "Self-attention gets a very low score unless nothing else is visible." },
      { op: "Unsort; combine rounds weighted by their softmax normalisers", shape: `(b, h, ${P.n}, d_h)`, note: "A pair found in several rounds counts in each." },
      mergeStep(P),
    ],
    costFn: (n) => n * 128 * 4,
    costNote: "Buckets of 64, 4 hash rounds.",
    rustCode: "let mut cfg = LshConfig::new(512, 8, 64);\ncfg.bucket_size = 64;\ncfg.n_hashes = 4;\nlet attn = LshSelfAttention::new(cfg, vb.pp(\"attn\"))?;",
  });

  R({
    id: "nsa",
    name: "Native Sparse Attention",
    rust: "nsa::SparseAttention",
    family: "sparse",
    docs: "modules/sparse.md#native-sparse-attention",
    paper: "Yuan et al. 2025 (DeepSeek)",
    repo: "native-sparse-attention-pytorch",
    causal: "yes",
    mask: false,
    exact: "approx",
    input: "sequence",
    cost: "O(n·(n/stride + k·sel + w))",
    tags: ["lm", "long"],
    summary:
      "Three branches, mixed per head and token by a learned gate. <b>Compressed:</b> blocks of keys are squeezed into one token each, and every query sees all of them. <b>Selected:</b> the compressed scores rank the blocks, and each query reads its top-k blocks at full resolution. <b>Sliding window:</b> exact local attention.",
    uses: ["Long-context LLMs (designed for 64k+ tokens)", "Training sparse attention end to end rather than adding it after training"],
    features: ["Grouped-query kv heads", "Differentiable top-k option", "Learned compressed memory key/values", "Heads can share their selected blocks"],
    caveats: ["No padding masks", "On a fresh VarMap the gate starts at zero; PyTorch starts it favouring the sliding window"],
    params: [N(24, [16, 24, 32]), CAUSAL(), { k: "w", label: "Sliding window", values: [2, 4], def: 4 }, { k: "stride", label: "Compress stride", values: [2, 4], def: 2 }, { k: "k", label: "Blocks selected", values: [1, 2], def: 2 }],
    build(P, ctx) {
      const n = P.n;
      const cb = 4;
      const st = P.stride;
      const sel = 4;
      const rows = tokRows(ctx, n);
      const cols = tokCols(ctx, n);
      const nc = Math.floor((n - cb) / st) + 1;
      const comp = range(0, nc).map((b) => ({ label: `c${b}`, tok: null, vec: meanOf(cols.map((c) => c.vec), range(b * st, b * st + cb)), b }));
      const memc = [{ label: "mem", tok: null, vec: ctx.rand(800, 0.5) }];
      const kvc = [...memc, ...comp];
      const visC = (i, j) => j === 0 || !P.causal || (j - 1 + 1) * st - 1 < i;
      const nsel = Math.floor(n / sel);
      const info = rows.map((r, i) => {
        const vis = kvc.map((_, j) => visC(i, j));
        const ls = kvc.map((c, j) => (vis[j] ? ctx.s(r.vec, c.vec) : -Infinity));
        const pc = softmax(ls);
        // block importance from the compressed probabilities
        const per = sel / st;
        let imp = range(0, nsel).map((j) => {
          const idx = range(j * per, (j + 1) * per).filter((b) => b < nc);
          return idx.length ? idx.reduce((a, b) => a + pc[b + 1], 0) / per : 0;
        });
        if (per !== 1) imp = imp.map((x, j) => (j === Math.floor(i / sel) ? 0 : x));
        const picked = imp.map((x, j) => [x, j]).filter((x) => x[0] > 1e-10).sort((a, b) => b[0] - a[0]).slice(0, P.k).map((x) => x[1]);
        const selKeys = new Set();
        picked.forEach((j) => range(j * sel, (j + 1) * sel).forEach((t) => selKeys.add(t)));
        if (P.causal) range(Math.floor(i / sel) * sel, i + 1).forEach((t) => selKeys.add(t));
        const bi = Math.floor(i / P.w);
        const slide = range(0, n).filter((t) => {
          if (P.causal && t > i) return false;
          const bt = Math.floor(t / P.w);
          return bt >= bi - 1 && bt <= bi + (P.causal ? 0 : 1);
        });
        const sk = [...selKeys].filter((t) => !P.causal || t <= i);
        const ps = softmax(sk.map((t) => ctx.s(r.vec, cols[t].vec)));
        const pw = softmax(slide.map((t) => ctx.s(r.vec, cols[t].vec)));
        const tok = new Array(n).fill(0);
        sk.forEach((t, k) => (tok[t] += ps[k] / 3));
        slide.forEach((t, k) => (tok[t] += pw[k] / 3));
        return { pc: pc.map((x) => x / 3), imp, picked, sel: new Set(sk), slide: new Set(slide), tok };
      });
      const C = kvc.length;
      const p = matrix(ctx, {
        title: "Three branches: compressed · selected · sliding",
        rows,
        cols: [...kvc, ...cols],
        mode: "raw",
        bands: [{ from: 0, to: C, label: "compressed" }, { from: C, to: C + n, label: "tokens" }],
        allow: (i, j) => {
          const f = info[i];
          if (j < C) return visC(i, j) ? { cat: j === 0 ? "memory" : "summary", w: f.pc[j], tip: j === 0 ? "learned compressed memory key/value" : `compressed block ${j - 1}: tokens ${(j - 1) * st}–${(j - 1) * st + cb - 1}` } : null;
          const t = j - C;
          const inS = f.sel.has(t);
          const inW = f.slide.has(t);
          if (!inS && !inW) return null;
          return { cat: inW ? "window" : "routed", w: f.tok[t], tip: [inS ? `selected block ${Math.floor(t / sel)}` : null, inW ? "sliding window" : null].filter(Boolean).join(" + ") };
        },
        sepCols: every(n, sel, C),
      });
      const imp = grid({
        title: "Block importance (from the compressed scores)",
        sub: "rows: queries · columns: selection blocks of 4",
        nr: n,
        nc: nsel,
        hover: "none",
        rowLabel: (i) => rows[i].label,
        colLabel: (j) => `${j * sel}–${j * sel + sel - 1}`,
        maxCell: 18,
        cell: (i, j) => (info[i].imp[j] > 1e-10 ? { cat: info[i].picked.includes(j) ? "routed" : "summary", w: info[i].imp[j] } : null),
      });
      imp.globalNorm = false;
      return { panels: [p, imp], legend: { routed: "Selected block (top-k by importance)", window: "Sliding window", summary: "Compressed block token / importance" } };
    },
    io: (P) => seqIO(P, { mask: false }),
    flow: (P) => [
      { op: "RMSNorm; project to Q (all heads) and K, V (kv heads)", shape: `Q (b, h, ${P.n}, d_h)`, note: "Grouped-query: several query heads share a kv head." },
      { op: `Compressed: blocks of 4 keys (stride ${P.stride}) → one token each by an MLP`, shape: `(b, kvh, ${Math.floor((P.n - 4) / P.stride) + 1} + mem, d_h)`, note: "Every query attends to all visible compressed tokens: a coarse view of the whole past." },
      { op: `Selected: rank blocks of 4 by compressed attention; keep the top ${P.k}`, shape: `(b, h, ${P.n}, ${P.k}·4)`, note: P.causal ? "In causal mode the query's own block is always added, causally." : "" },
      { op: `Sliding window: exact attention over the last ~${P.w}–${2 * P.w} tokens`, shape: "", note: "Keeps local detail sharp." },
      { op: "Gate: σ(W·x) mixes the three outputs per head and token", shape: `(b, h, ${P.n}, 3)`, note: "Learned, so the model decides which branch to trust." },
      mergeStep(P),
    ],
    costFn: (n) => n * (n / 16 + 16 * 64 + 512),
    costNote: "Paper settings: compress blocks of 32 with stride 16, 16 selected blocks of 64, window 512.",
    rustCode: "// dim, dim_head, heads, sliding_window_size, compress_block_size,\n// compress_block_sliding_stride, selection_block_size, num_selected_blocks\nlet mut cfg = NsaConfig::new(512, 64, 8, 512, 32, 16, 64, 16);\ncfg.causal = true;\ncfg.kv_heads = Some(2);\nlet attn = SparseAttention::new(cfg, vb.pp(\"attn\"))?;",
  });

  // ================================================================= RECURRENCE

  R({
    id: "infini",
    name: "Infini-attention",
    rust: "infini::InfiniAttention",
    family: "recurrence",
    docs: "modules/recurrence.md#infini-attention",
    paper: "Munkhdalai et al. 2024",
    repo: "infini-transformer-pytorch",
    causal: "yes",
    mask: false,
    exact: "approx",
    input: "sequence, in segments",
    cost: "O(n·L)",
    tags: ["stream", "long", "lm"],
    summary:
      "The input is processed in <b>segments</b>. Inside a segment, ordinary causal softmax attention. Everything earlier is read from a <b>compressive memory</b>: a fixed-size linear-attention matrix that each finished segment is added into. A learned gate per head mixes the two.",
    uses: ["Unbounded or streaming inputs with constant memory per layer", "Long-context LLMs (the paper reaches 1M-token passkey retrieval)"],
    features: ["Delta rule: only store what the memory can't already predict", "Learned write strength per token", "<code>forward_segment</code> carries the memory between calls"],
    caveats: ["No padding masks", "<code>SelfAttention::forward</code> treats the input as one segment; use <code>forward_segments</code> to stream"],
    params: [N(24, [16, 24, 32]), { k: "L", label: "Segment length", values: [4, 8], def: 4 }, { k: "g", label: "Gate (memory share)", values: [0.2, 0.5, 0.8], def: 0.5 }],
    build(P, ctx) {
      const n = P.n;
      const L = P.L;
      const rows = tokRows(ctx, n);
      const cols = tokCols(ctx, n);
      const W = rows.map((r, i) => {
        const s0 = Math.floor(i / L) * L;
        const local = range(s0, i + 1);
        const past = range(0, s0);
        const pl = softmax(local.map((j) => ctx.s(r.vec, cols[j].vec)));
        const fq = r.vec.map(elu1);
        const km = past.map((j) => dot(fq, cols[j].vec.map(elu1)));
        const z = km.reduce((a, b) => a + b, 0) || 1;
        const acc = new Array(n).fill(0);
        const gate = past.length ? P.g : 0;
        local.forEach((j, t) => (acc[j] += (1 - gate) * pl[t]));
        past.forEach((j, t) => (acc[j] += (gate * km[t]) / z));
        return acc;
      });
      const p = matrix(ctx, {
        title: "Segment attention + compressive memory",
        sub: `segments of ${L}`,
        rows,
        cols,
        mode: "raw",
        allow: (i, j) => {
          if (j > i) return null;
          const same = Math.floor(i / L) === Math.floor(j / L);
          return { cat: same ? "exact" : "memory", w: W[i][j], tip: same ? "same segment: exact causal softmax" : `segment ${Math.floor(j / L)}: read back from the d×d memory matrix, not stored individually` };
        },
        sepCols: every(n, L),
        sepRows: every(n, L),
      });
      return { panels: [p], legend: { exact: "Current segment: exact causal attention", memory: "Earlier segments: read from the compressive memory" }, note: `However long the input, the memory is one <b>d_h × d_h</b> matrix plus a normaliser per head.` };
    },
    io: (P) => ({
      in: [["x", `(b, ${P.n}, dim)`, "processed in segments of " + P.L], ["memories", "(b, h, d_h, d_h), (b, h, d_h)", "optional; from the previous call"]],
      out: [["y", `(b, ${P.n}, dim)`, ""], ["memories", "(b, h, d_h, d_h), (b, h, d_h)", "updated memory, to pass to the next call"]],
    }),
    flow: (P) => [
      projStep(P),
      { op: "Within the segment: causal softmax attention", shape: `(b, h, ${P.L}, ${P.L})`, note: "Exact, like standard attention." },
      { op: "Read the memory: σ(Q)·M / σ(Q)·z", shape: `(b, h, ${P.L}, d_h)`, note: "Linear attention over everything stored so far (σ = ELU + 1)." },
      { op: "Mix with a learned per-head gate", shape: "", note: "sigmoid(β) · memory + (1 − sigmoid(β)) · local." },
      { op: "Write: M += σ(K)ᵀ V (delta rule: subtract what M already predicts)", shape: "(b, h, d_h, d_h)", note: "The memory size never grows." },
      mergeStep(P),
    ],
    costFn: (n) => n * 512 + n * 64,
    costNote: "Segments of 512.",
    rustCode: "// dim, heads, dim_head, use_mem_delta_rule, learned_delta_update\nlet attn = InfiniAttention::new(512, 8, 64, true, false, vb.pp(\"attn\"))?;\nlet (y, memories) = attn.forward_segments(&x, 512, None)?;",
  });

  R({
    id: "block_recurrent",
    name: "Block-Recurrent attention",
    rust: "block_recurrent::BlockRecurrentAttention",
    family: "recurrence",
    docs: "modules/recurrence.md#block-recurrent-attention",
    paper: "Hutchins et al. 2022",
    repo: "block-recurrent-transformer-pytorch",
    causal: "yes",
    mask: false,
    exact: "restricted",
    input: "sequence, in blocks",
    cost: "O(n·W)",
    tags: ["stream", "long", "lm"],
    summary:
      "Processes the sequence in <b>blocks</b> of W tokens. Each block attends causally to itself and the <b>previous block</b> (Transformer-XL memory). A recurrent layer also keeps a few <b>state vectors</b>: every block reads them, and then rewrites them through a learned gate, like an LSTM over blocks.",
    uses: ["Book-length language modelling (PG-19)", "Streaming, where the state carries information beyond the cached block"],
    features: ["One shared key/value head", "xPos rotary", "QK RMSNorm", "<code>forward_blocks</code> carries memories and states"],
    caveats: ["No padding masks"],
    params: [N(16, [16, 24, 32]), { k: "W", label: "Block width W", values: [4, 8], def: 4 }, { k: "S", label: "State vectors", values: [0, 2, 4], def: 2 }],
    build(P, ctx, S) {
      const n = P.n;
      const W = P.W;
      const states = range(0, P.S).map((k) => ({ label: "state " + (k + 1), tok: null, vec: ctx.rand(900 + k, 1) }));
      const Sn = states.length;
      const rows = tokRows(ctx, n);
      const cols = tokCols(ctx, n);
      const p = matrix(ctx, {
        title: "Each block: itself, the previous block, and the states",
        rows,
        cols: [...states, ...cols],
        mode: "given",
        bands: Sn ? [{ from: 0, to: Sn, label: "states" }, { from: Sn, to: Sn + n, label: "tokens" }] : null,
        allow: (i, j) => {
          if (j < Sn) return { cat: "summary", w: Math.exp(ctx.s(rows[i].vec, states[j].vec)) * 0.4, tip: "read through a separate cross-attention, concatenated to the output" };
          const t = j - Sn;
          if (t > i) return null;
          const bi = Math.floor(i / W);
          const bt = Math.floor(t / W);
          if (bt === bi) return { cat: "exact", w: Math.exp(ctx.s(rows[i].vec, cols[t].vec)) };
          if (bt === bi - 1) return { cat: "memory", w: Math.exp(ctx.s(rows[i].vec, cols[t].vec)), tip: "previous block's keys and values (XL memory)" };
          return null;
        },
        sepCols: every(n, W, Sn),
        sepRows: every(n, W),
      });
      const panels = [p];
      if (Sn) {
        const fr = S.focus && S.focus.p === 0 ? S.focus.r : 0;
        const b0 = Math.floor(fr / W) * W;
        const blk = cols.slice(b0, b0 + W);
        panels.push(
          matrix(ctx, {
            title: `After block ${b0 / W}: the states are rewritten`,
            sub: "state self-attention + cross-attention to the block, then a gate",
            rows: states,
            cols: [...states, ...blk],
            rowName: "state",
            colName: "input",
            allow: (k, j) => (j < Sn ? "summary" : "exact"),
            strip: false,
          }),
        );
      }
      return { panels, legend: { summary: "Recurrent state vectors", memory: "Previous block (XL memory)", exact: "Current block, causal" } };
    },
    io: (P) => ({
      in: [["x", `(b, ${P.n}, dim)`, "processed in blocks of " + P.W], ["xl_memories", `(b, ${P.W}, d_h) ×2`, "optional"], ["states", `(b, ${P.S}, dim)`, "optional; learned initial states otherwise"]],
      out: [["y", `(b, ${P.n}, dim)`, ""], ["xl_memories", "", "the last block's keys/values"], ["states", `(b, ${P.S}, dim)`, "updated states"]],
    }),
    flow: (P) => [
      { op: "Project the block: multi-head Q, one shared K/V head", shape: `Q (b, h, ${P.W}, d_h)  K,V (b, ${P.W}, d_h)`, note: "" },
      { op: "Prepend the previous block's K, V", shape: `(b, ${2 * P.W}, d_h)`, note: "Transformer-XL memory, with xPos positions counted back from the end." },
      { op: "Causal attention over [previous block, this block]", shape: `(b, h, ${P.W}, ${2 * P.W})`, note: "" },
      { op: "Cross-attend to the state vectors; concatenate", shape: `(b, ${P.W}, …)`, note: "How information older than one block reaches the tokens." },
      { op: "Update states: self-attention + cross-attention to the block, gated", shape: `(b, ${P.S}, dim)`, note: "A learned gate decides how much of each state to overwrite, like an LSTM." },
    ],
    costFn: (n) => n * 1024,
    costNote: "Block width 512.",
    rustCode: "// dim, heads, dim_head, block_width, num_state_vectors\nlet cfg = BlockRecurrentConfig::new(512, 8, 64, 512, 512);\nlet attn = BlockRecurrentAttention::new(cfg, vb.pp(\"attn\"))?;\nlet (y, xl, states) = attn.forward_blocks(&x, None, None)?;",
  });

  R({
    id: "perceiver_ar",
    name: "Perceiver AR",
    rust: "perceiver_ar::CausalPrefixAttention",
    family: "recurrence",
    docs: "modules/recurrence.md#perceiver-ar",
    paper: "Hawthorne et al. 2022",
    repo: "perceiver-ar-pytorch",
    causal: "yes",
    mask: true,
    exact: "exact",
    input: "prefix + queries",
    cost: "O(q·(prefix + q))",
    tags: ["lm", "long"],
    summary:
      "Only the <b>last q positions</b> of a long sequence become queries. They attend to the whole <b>prefix</b> and causally to each other. After this first layer, the model only processes q positions, so a very long context costs about as much as one cross-attention.",
    uses: ["Long-context autoregressive generation: music, images, books", "When the context is much longer than the part being predicted"],
    features: ["Rotary positions: keys at 0..prefix+q, queries at prefix..prefix+q", "Prefix padding mask"],
    caveats: ["Only the first layer sees the prefix; the deeper layers work on q positions"],
    params: [{ k: "pre", label: "Prefix length", values: [8, 16, 24], def: 16 }, { k: "q", label: "Query positions", values: [4, 8], def: 8 }],
    build(P, ctx) {
      const pre = P.pre;
      const q = P.q;
      const p = matrix(ctx, {
        title: "Queries = the last positions; keys = prefix + queries",
        rows: tokRows(ctx, q, pre),
        cols: tokCols(ctx, pre + q),
        bands: [{ from: 0, to: pre, label: "prefix (context)" }, { from: pre, to: pre + q, label: "queries" }],
        allow: (i, j) => (j < pre ? { cat: "memory", tip: "prefix token: visible to every query" } : j - pre > i ? null : "exact"),
        sepCols: [pre],
      });
      return { panels: [p], legend: { memory: "Prefix: read once, by cross-attention", exact: "The query positions, causal" } };
    },
    io: (P) => ({
      in: [["x", `(b, ${P.q}, dim)`, "the last positions"], ["prefix", `(b, ${P.pre}, dim)`, "the long context"], ["prefix_mask", `(b, ${P.pre}) u8`, "optional"]],
      out: [["y", `(b, ${P.q}, dim)`, "only the query positions"]],
    }),
    flow: (P) => [
      { op: "Queries from the last positions; keys/values from prefix + those positions", shape: `Q (b, h, ${P.q}, d_h)  K,V (b, h, ${P.pre + P.q}, d_h)`, note: "" },
      { op: "Rotary with absolute positions", shape: "", note: "Queries sit at positions prefix … prefix+q−1." },
      { op: "Scores; prefix fully visible, query part causal", shape: `(b, h, ${P.q}, ${P.pre + P.q})`, note: "" },
      { op: "Softmax, weighted values, output projection", shape: `(b, ${P.q}, dim)`, note: "Later layers work on these q vectors only." },
    ],
    costFn: (n) => Math.min(n, 1024) * n,
    costNote: "With 1024 query positions.",
    rustCode: "// dim, heads, dim_head, rotary_dim\nlet attn = CausalPrefixAttention::new(512, 8, 64, Some(32), vb.pp(\"attn\"))?;\nlet y = attn.forward(&x, &prefix, Some(&prefix_mask))?;",
  });

  // ================================================================= LATENT

  R({
    id: "perceiver",
    name: "Perceiver attention",
    rust: "perceiver::PerceiverAttention",
    family: "latent",
    docs: "modules/latent.md#perceiver-attention",
    paper: "Jaegle et al. 2021",
    repo: "perceiver-pytorch",
    causal: "no",
    mask: true,
    exact: "exact",
    input: "latents + any input",
    cost: "O(n·m)",
    tags: ["sets", "vision", "long"],
    summary:
      "A small array of m <b>latent</b> vectors <b>cross-attends</b> to a large input (pixels, audio, points, text), then the latents self-attend. The cost is n·m instead of n², and the input can be any modality.",
    uses: ["Multimodal models over images, audio, video and point clouds", "Resampling many tokens to a fixed number (the Flamingo resampler)", "Slot attention (with inverted attention)"],
    features: ["<code>queries_contribute_kv</code>: latents also join the keys (Perceiver IO)", "Inverted attention: softmax over the latents, so they compete for inputs", "PreNorm or bare parameters"],
    caveats: ["Outputs at masked positions aren't zeroed, as in PyTorch"],
    params: [N(16, [8, 16, 24, 32]), { k: "m", label: "Latents m", values: [2, 4, 6, 8], def: 4 }, { k: "qkv", type: "bool", label: "Latents join the keys", def: false }, { k: "inv", type: "bool", label: "Inverted (slot) attention", def: false }],
    build(P, ctx) {
      const n = P.n;
      const lat = range(0, P.m).map((k) => ({ label: "latent " + (k + 1), tok: null, vec: ctx.rand(1000 + k, 1.2) }));
      const cols = [...(P.qkv ? lat : []), ...tokCols(ctx, n)];
      const L = P.qkv ? P.m : 0;
      let w;
      const logit = (i, j) => ctx.s(lat[i].vec, cols[j].vec);
      if (P.inv) {
        const colP = cols.map((_, j) => softmax(lat.map((_, i) => logit(i, j))));
        w = lat.map((_, i) => cols.map((_, j) => colP[j][i]));
      } else w = lat.map((_, i) => softmax(cols.map((_, j) => logit(i, j))));
      const p = matrix(ctx, {
        title: P.inv ? "Inverted: softmax over the latents, then renormalised" : "Latents cross-attend to the input",
        rows: lat,
        cols,
        rowName: "latent",
        mode: "given",
        bands: L ? [{ from: 0, to: L, label: "latents" }, { from: L, to: L + n, label: "input" }] : null,
        allow: (i, j) => ({ cat: j < L ? "summary" : "exact", w: w[i][j], tip: P.inv ? "the latents competed for this input" : null }),
      });
      const self = matrix(ctx, { title: "Then the latents self-attend", rows: lat, cols: lat, rowName: "latent", allow: () => "summary", strip: false });
      return { panels: [p, self], legend: { summary: "Latents", exact: "Input tokens" } };
    },
    io: (P) => ({ in: [["latents", `(b, ${P.m}, dim)`, "learned array"], ["input", `(b, ${P.n}, context_dim)`, "any modality, flattened"], ["mask", `(b, ${P.n}) u8`, "over the input"]], out: [["latents", `(b, ${P.m}, dim)`, "updated; the output size doesn't depend on n"]] }),
    flow: (P) => [
      { op: "LayerNorm latents and input (PreNorm)", shape: "", note: "" },
      { op: "Q from the latents; K, V from the input (and latents, if they join)", shape: `Q (b, h, ${P.m}, d_h)  K,V (b, h, ${P.n + (P.qkv ? P.m : 0)}, d_h)`, note: "" },
      { op: P.inv ? "Softmax over the latents (columns), then L1-normalise rows" : "Softmax over the input (rows)", shape: `(b, h, ${P.m}, ${P.n + (P.qkv ? P.m : 0)})`, note: P.inv ? "Inverted attention: each input is shared out among the latents, as in slot attention." : "Each latent gathers what it needs from the input." },
      { op: "Weighted values, output projection", shape: `(b, ${P.m}, dim)`, note: "" },
      { op: "Latent self-attention (a second module)", shape: `(b, ${P.m}, dim)`, note: "Cheap: m × m." },
    ],
    costFn: (n) => n * 256,
    costNote: "With 256 latents.",
    rustCode: "// dim, context_dim, heads, dim_head, queries_contribute_kv, prenorm\nlet cross = PerceiverAttention::new(512, Some(64), 1, 64, false, true, vb.pp(\"cross\"))?;\nlet latents = cross.forward_with_context(&latents, Some(&input), Some(&mask), false)?;",
  });

  R({
    id: "isab",
    name: "Induced Set Attention Block",
    rust: "isab::Isab",
    family: "latent",
    docs: "modules/latent.md#induced-set-attention-block",
    paper: "Lee et al. 2019 (Set Transformer)",
    repo: "isab-pytorch",
    causal: "no",
    mask: true,
    exact: "exact",
    input: "set",
    cost: "O(n·m)",
    tags: ["sets"],
    summary:
      "Attention for <b>sets</b>, where order doesn't matter. A few <b>inducing points</b> (latents) first attend to the whole set, then every element attends back to the updated latents. Two n × m attentions replace one n × n.",
    uses: ["Point clouds, sets of detections, multiple-instance learning", "Amortised clustering and other set-to-set functions"],
    features: ["Learned latents, or passed per call", "Latents can also self-attend", "Inverted attention in the first step"],
    caveats: ["Inner attentions use dim_head = 64, as in ISAB"],
    params: [N(12, [8, 12, 16, 24]), { k: "m", label: "Inducing points m", values: [2, 4, 6], def: 4 }],
    focusPanel: 1,
    build(P, ctx) {
      const n = P.n;
      const lat = range(0, P.m).map((k) => ({ label: "induced " + (k + 1), tok: null, vec: ctx.rand(1100 + k, 1.2) }));
      const p0 = matrix(ctx, { title: "1 · Inducing points attend to the set", rows: lat, cols: tokCols(ctx, n), rowName: "point", colName: "element", allow: () => "exact", strip: false });
      const upd = lat.map((l, i) => ({ ...l, vec: meanOf(tokCols(ctx, n).map((c) => c.vec), range(0, n).filter((j) => p0.cells[i][j].w > 1 / n)) }));
      const p1 = matrix(ctx, { title: "2 · Each element attends to the updated points", rows: tokRows(ctx, n), cols: upd, rowName: "element", colName: "point", allow: () => "summary" });
      return { panels: [p0, p1], focusPanel: 1, defaultFocus: { p: 1, r: Math.floor(n * 0.6), c: 0 }, legend: { exact: "Set elements", summary: "Updated inducing points" } };
    },
    io: (P) => ({ in: [["x", `(b, ${P.n}, dim)`, "a set: order doesn't matter"], ["latents", `(${P.m}, dim)`, "optional, if not learned"], ["mask", `(b, ${P.n}) u8`, ""]], out: [["out", `(b, ${P.n}, dim)`, ""], ["latents", `(b, ${P.m}, dim)`, "the updated inducing points"]] }),
    flow: (P) => [
      { op: "Latents attend to the set", shape: `(b, h, ${P.m}, ${P.n})`, note: "Each inducing point summarises part of the set." },
      { op: "(optional) latents self-attend", shape: `(b, h, ${P.m}, ${P.m})`, note: "" },
      { op: "The set attends to the updated latents", shape: `(b, h, ${P.n}, ${P.m})`, note: "Every element is updated from the summaries. No position information is used anywhere, so the block is permutation-equivariant." },
    ],
    costFn: (n) => 2 * n * 16,
    costNote: "With 16 inducing points.",
    rustCode: "// dim, heads, num_latents, latent_self_attend, inverted_attention\nlet isab = Isab::new(512, 8, Some(16), false, false, vb.pp(\"isab\"))?;\nlet (out, latents) = isab.forward(&x, None, None)?;",
  });

  R({
    id: "bidirectional",
    name: "Bidirectional cross-attention",
    rust: "bidirectional::BidirectionalCrossAttention",
    family: "latent",
    docs: "modules/latent.md#bidirectional-cross-attention",
    paper: "—",
    repo: "bidirectional-cross-attention",
    causal: "no",
    mask: true,
    exact: "exact",
    input: "two sequences",
    cost: "O(n·m)",
    tags: ["sets"],
    summary:
      "Two sequences update <b>each other in one step</b> from a single shared similarity matrix. Its softmax over the rows updates the sequence from the context, and its softmax over the columns updates the context from the sequence.",
    uses: ["Fusing two modalities (audio and video, text and image)", "Two-stream architectures that exchange information each layer"],
    features: ["One similarity matrix, two softmaxes", "Different widths for the two sides", "Talking heads; PreNorm"],
    caveats: [],
    params: [N(8, [6, 8, 10, 12]), { k: "m", label: "Context length m", values: [4, 6, 8], def: 6 }],
    build(P, ctx) {
      const n = P.n;
      const m = P.m;
      const xs = tokRows(ctx, n);
      const cs = tokCols(ctx, m, 40);
      const Sm = xs.map((x) => cs.map((c) => ctx.s(x.vec, c.vec)));
      const p0 = matrix(ctx, { title: "Sequence reads context: softmax across each row", rows: xs, cols: cs, colName: "context token", allow: (i, j) => ({ cat: "exact", logit: Sm[i][j] }) });
      const p1 = matrix(ctx, {
        title: "Context reads sequence: softmax down each column of the same matrix",
        rows: cs.map((c) => ({ ...c })),
        cols: xs.map((x) => ({ ...x })),
        rowName: "context token",
        colName: "sequence token",
        allow: (j, i) => ({ cat: "summary", logit: Sm[i][j] }),
      });
      return { panels: [p0, p1], legend: { exact: "Context → sequence", summary: "Sequence → context (same scores, transposed)" } };
    },
    io: (P) => ({ in: [["x", `(b, ${P.n}, dim)`, ""], ["context", `(b, ${P.m}, context_dim)`, ""], ["masks", `(b, ${P.n}), (b, ${P.m})`, "optional"]], out: [["x_out", `(b, ${P.n}, dim)`, ""], ["context_out", `(b, ${P.m}, context_dim)`, ""]] }),
    flow: (P) => [
      { op: "Project x to shared-QK and values; same for the context", shape: "", note: "" },
      { op: "One similarity matrix", shape: `(b, h, ${P.n}, ${P.m})`, note: "" },
      { op: "Softmax over the context → update x", shape: `(b, ${P.n}, dim)`, note: "" },
      { op: "Softmax over x → update the context", shape: `(b, ${P.m}, context_dim)`, note: "The same scores, normalised the other way." },
    ],
    costFn: (n) => n * n,
    costNote: "With a context as long as the sequence.",
    rustCode: "// dim, heads, dim_head, context_dim, talking_heads, prenorm\nlet attn = BidirectionalCrossAttention::new(512, 8, 64, Some(256), false, true, vb.pp(\"bidir\"))?;\nlet (x, context) = attn.forward(&x, &context, None, None)?;",
  });

  // ================================================================= VISION

  const pixVec = (ctx, k) => ctx.k[k % 96];

  R({
    id: "axial",
    name: "Axial attention",
    rust: "axial::AxialAttention",
    family: "vision",
    docs: "modules/vision.md#axial-attention",
    paper: "Ho et al. 2019",
    repo: "axial-attention",
    causal: "no",
    mask: false,
    exact: "restricted",
    input: "image / video (N-D)",
    cost: "O(n·√n)",
    tags: ["vision"],
    summary:
      "Full attention along <b>one axis at a time</b>: each pixel attends to its row, then (or in parallel) to its column, with the other axes folded into the batch. Two axial steps let information reach any pixel, at a fraction of full 2-D attention's cost.",
    uses: ["High-resolution images and feature maps", "Video, with a third (time) axis", "Image generation (the paper's use)"],
    features: ["Any number of dimensions", "Channels first or last", "Sum the per-axis outputs, or apply them in sequence"],
    caveats: ["One axial step can't reach a pixel in a different row and column"],
    params: [{ k: "H", label: "Grid size", values: [4, 6, 8], def: 6 }, { k: "dims", type: "select", label: "Dimensions", def: "2", options: [["2", "2-D image"], ["3", "3-D video (3 frames)"]] }],
    anim: false,
    build(P, ctx, S) {
      const H = P.H;
      const T = P.dims === "3" ? 3 : 1;
      const f = S.focus;
      const ft = T > 1 ? Math.min(f.p, T - 1) : 0;
      const idx = (t, r, c) => t * H * H + r * H + c;
      const q = pixVec(ctx, idx(ft, f.r, f.c));
      const sm = (cells) => softmax(cells.map(([t, r, c]) => ctx.s(q, pixVec(ctx, idx(t, r, c)))));
      const row = range(0, H).map((c) => [ft, f.r, c]);
      const col = range(0, H).map((r) => [ft, r, f.c]);
      const tim = range(0, T).map((t) => [t, f.r, f.c]);
      const W = {};
      [[row, "exact"], [col, "window"], ...(T > 1 ? [[tim, "special"]] : [])].forEach(([cells, cat]) => {
        const p = sm(cells);
        cells.forEach((k, i) => {
          const key = k.join(",");
          if (!W[key] || cat === "exact") W[key] = { cat, w: p[i] };
        });
      });
      const panels = range(0, T).map((t) =>
        grid({
          title: T > 1 ? `frame ${t + 1}` : "Image: hover a pixel",
          nr: H,
          nc: H,
          maxCell: 30,
          noLabels: true,
          cell: (r, c) => W[[t, r, c].join(",")] || null,
          describe: () => "",
        }),
      );
      const readout = `Pixel (${f.r}, ${f.c})${T > 1 ? ` in frame ${ft + 1}` : ""} reads its <b>row</b> (${H} pixels) and its <b>column</b> (${H})${T > 1 ? ` and the <b>same pixel in every frame</b> (${T})` : ""}: ${H * 2 + (T > 1 ? T : 0) - (T > 1 ? 3 : 2) + 1} pixels instead of all ${H * H * T}.`;
      return { panels, readout, defaultFocus: { p: 0, r: Math.floor(H / 2), c: Math.floor(H / 3) }, legend: { exact: "Same row (attention along the width axis)", window: "Same column (attention along the height axis)", special: "Same pixel in other frames (time axis)" }, stack: false };
    },
    io: (P) => (P.dims === "3" ? { in: [["video", `(b, 3, ${P.H}, ${P.H}, c)`, "channels last"]], out: [["y", `(b, 3, ${P.H}, ${P.H}, c)`, "same shape"]] } : { in: [["image", `(b, ${P.H}, ${P.H}, c)`, "or (b, c, h, w) with dim_index = 1"]], out: [["y", `(b, ${P.H}, ${P.H}, c)`, "same shape"]] }),
    flow: (P) => [
      { op: "Fold every axis but one into the batch", shape: `(b·${P.H}, ${P.H}, c)`, note: "For the width axis, every row becomes its own short sequence." },
      { op: "Full self-attention along that axis", shape: `(b·${P.H}, h, ${P.H}, ${P.H})`, note: "Each axis has its own attention module and weights." },
      { op: "Repeat for each axis", shape: "", note: P.dims === "3" ? "Three axes: time, height, width." : "Two axes: height and width." },
      { op: "Sum the per-axis outputs (or chain them)", shape: P.dims === "3" ? `(b, 3, ${P.H}, ${P.H}, c)` : `(b, ${P.H}, ${P.H}, c)`, note: "With sum_axial_out = true, each pixel adds what it got from every axis." },
    ],
    costFn: (n) => 2 * n * Math.sqrt(n),
    costNote: "For a square image of n pixels.",
    rustCode: "// dim, num_dimensions, heads, dim_head, dim_index, sum_axial_out\nlet attn = AxialAttention::new(64, 2, 8, None, -1, true, vb.pp(\"axial\"))?;\nlet y = attn.forward(&image)?; // (b, h, w, c)",
  });

  R({
    id: "segformer",
    name: "Segformer efficient self-attention",
    rust: "segformer::EfficientSelfAttention",
    family: "vision",
    docs: "modules/vision.md#segformer-efficient-self-attention",
    paper: "Xie et al. 2021",
    repo: "segformer-pytorch",
    causal: "no",
    mask: false,
    exact: "approx",
    input: "feature map",
    cost: "O(n²/r²)",
    tags: ["vision"],
    summary:
      "<b>Spatial-reduction attention.</b> Every pixel is a query, but keys and values come from a strided r × r convolution, so each covers an r × r patch. h·w queries attend to (h/r)·(w/r) keys.",
    uses: ["Semantic segmentation backbones (SegFormer, PVT)", "Dense prediction on high-resolution feature maps"],
    features: ["Queries from a 1×1 conv; keys/values from an r×r stride-r conv", "Channels-first input"],
    caveats: ["No masks"],
    params: [{ k: "H", label: "Feature map size", values: [8], def: 8 }, { k: "r", label: "Reduction ratio r", values: [2, 4], def: 2 }],
    anim: false,
    build(P, ctx, S) {
      const H = P.H;
      const r = P.r;
      const h2 = H / r;
      const f = !S.initial && S.focus.p === 0 ? S.focus : { r: 3, c: 4 };
      const q = pixVec(ctx, f.r * H + f.c);
      const patch = (a, b) => meanOf(range(0, r * r).map((k) => pixVec(ctx, (a * r + Math.floor(k / r)) * H + b * r + (k % r))), range(0, r * r));
      const w = softmax(range(0, h2 * h2).map((k) => ctx.s(q, patch(Math.floor(k / h2), k % h2))));
      const pix = grid({ title: "Queries: every pixel (hover one)", nr: H, nc: H, maxCell: 26, noLabels: true, cell: (a, b) => ({ cat: "summary", w: w[Math.floor(a / r) * h2 + Math.floor(b / r)] }), sepCols: every(H, r), sepRows: every(H, r) });
      const red = grid({ title: `Keys/values: ${h2} × ${h2} patches`, nr: h2, nc: h2, maxCell: 26 * r, hover: "none", noLabels: true, cell: (a, b) => ({ cat: "summary", w: w[a * h2 + b] }) });
      return { panels: [pix, red], readout: `Pixel (${f.r}, ${f.c}) attends to <b>${h2 * h2}</b> patch tokens instead of ${H * H} pixels. Each pixel on the left is shaded by the weight of the patch it belongs to.`, defaultFocus: { p: 0, r: 3, c: 4 }, legend: { summary: "Patch token (r × r pixels, from a strided conv)" } };
    },
    io: (P) => ({ in: [["fmap", `(b, dim, ${P.H}, ${P.H})`, "channels first"]], out: [["y", `(b, dim, ${P.H}, ${P.H})`, "same shape"]] }),
    flow: (P) => [
      { op: "Queries: 1×1 conv over every pixel", shape: `(b, h, ${P.H * P.H}, d_h)`, note: "" },
      { op: `Keys, values: ${P.r}×${P.r} conv with stride ${P.r}`, shape: `(b, h, ${(P.H / P.r) ** 2}, d_h)`, note: "Each key summarises an r × r patch." },
      { op: "Attention: every pixel over every patch", shape: `(b, h, ${P.H * P.H}, ${(P.H / P.r) ** 2})`, note: "r² times fewer scores than full attention." },
      { op: "1×1 conv out", shape: `(b, dim, ${P.H}, ${P.H})`, note: "" },
    ],
    costFn: (n) => (n * n) / 64,
    costNote: "With r = 8, as in SegFormer's first stage.",
    rustCode: "// dim, heads, reduction_ratio\nlet attn = EfficientSelfAttention::new(64, 1, 8, vb.pp(\"attn\"))?;\nlet y = attn.forward(&fmap)?; // (b, dim, h, w)",
  });

  R({
    id: "timesformer",
    name: "TimeSformer divided attention",
    rust: "timesformer::DividedSpaceTimeAttention",
    family: "vision",
    docs: "modules/vision.md#timesformer-divided-space-time-attention",
    paper: "Bertasius et al. 2021",
    repo: "TimeSformer-pytorch",
    causal: "no",
    mask: false,
    exact: "restricted",
    input: "video patches + CLS",
    cost: "O(n·(T + P))",
    tags: ["vision"],
    summary:
      "Video as a <b>CLS token</b> plus frames × patches. <b>Time attention:</b> each patch attends to the same patch position in every frame. <b>Space attention:</b> each patch attends to every patch in its own frame. Both include the CLS token. A TimeSformer block applies time, then space.",
    uses: ["Video classification and action recognition", "Any (time × space) token grid"],
    features: ["CLS token attends to everything", "Frame-major token order"],
    caveats: ["The full model's rotary embeddings and frame masks aren't ported"],
    params: [{ k: "T", label: "Frames", values: [2, 3, 4], def: 3 }, { k: "axis", type: "select", label: "Attention", def: "time", options: [["time", "Time"], ["space", "Space"]] }],
    anim: false,
    build(P, ctx, S) {
      const T = P.T;
      const G = 3;
      const f = S.focus;
      const isCls = f.p === 0;
      const ft = isCls ? -1 : Math.min(f.p - 1, T - 1);
      const vec = (t, r, c) => pixVec(ctx, 5 + t * 9 + r * 3 + c);
      const qv = isCls ? ctx.rand(1200, 1) : vec(ft, f.r, f.c);
      const keys = [["cls"]];
      for (let t = 0; t < T; t++)
        for (let r = 0; r < G; r++)
          for (let c = 0; c < G; c++) {
            if (isCls || (P.axis === "time" ? r === f.r && c === f.c : t === ft)) keys.push([t, r, c]);
          }
      const ws = softmax(keys.map((k) => ctx.s(qv, k[0] === "cls" ? ctx.rand(1200, 1) : vec(...k))));
      const W = {};
      keys.forEach((k, i) => (W[k.join(",")] = ws[i]));
      const cls = grid({ title: "CLS", nr: 1, nc: 1, maxCell: 34, noLabels: true, cell: () => ({ cat: "special", w: W.cls }) });
      const frames = range(0, T).map((t) =>
        grid({ title: `frame ${t + 1}`, nr: G, nc: G, maxCell: 34, noLabels: true, cell: (r, c) => (W[[t, r, c].join(",")] != null ? { cat: "exact", w: W[[t, r, c].join(",")] } : null) }),
      );
      const readout = isCls
        ? `The <b>CLS</b> token attends to all ${T * 9 + 1} tokens.`
        : `Patch (${f.r}, ${f.c}) of frame ${ft + 1} attends to the CLS token and ${P.axis === "time" ? `the same patch in all ${T} frames` : "all 9 patches of its frame"}: <b>${keys.length}</b> of ${T * 9 + 1} tokens.`;
      return { panels: [cls, ...frames], readout, defaultFocus: { p: 1, r: 1, c: 1 }, legend: { special: "CLS token", exact: P.axis === "time" ? "Same patch, every frame" : "Every patch of the same frame" } };
    },
    io: (P) => ({ in: [["x", `(b, 1 + ${P.T}·9, dim)`, "CLS, then frames × patches, frame-major"], ["frames", `${P.T}`, ""], ["axis", "Time | Space", ""]], out: [["y", `(b, 1 + ${P.T}·9, dim)`, "same shape"]] }),
    flow: (P) => [
      { op: "Split off the CLS token; reshape patches to (frames, patches)", shape: `(b, ${P.T}, 9, dim)`, note: "" },
      { op: P.axis === "time" ? "Fold patches into the batch: sequences over frames" : "Fold frames into the batch: sequences over patches", shape: P.axis === "time" ? `(b·9, ${P.T}, dim)` : `(b·${P.T}, 9, dim)`, note: "" },
      { op: "Each sequence also attends to the CLS token", shape: P.axis === "time" ? `(…, ${P.T}, 1 + ${P.T})` : "(…, 9, 1 + 9)", note: "" },
      { op: "CLS attends to every token", shape: `(b, 1, 1 + ${P.T}·9)`, note: "" },
      { op: "Unfold back to the token sequence", shape: `(b, 1 + ${P.T}·9, dim)`, note: "" },
    ],
    costFn: (n) => n * (8 + n / 8),
    costNote: "8 frames; n = 8 × patches per frame.",
    rustCode: "let time = DividedSpaceTimeAttention::new(512, 8, 64, vb.pp(\"time\"))?;\nlet space = DividedSpaceTimeAttention::new(512, 8, 64, vb.pp(\"space\"))?;\nlet v = (time.forward(&video, frames, DividedAxis::Time)? + &video)?;\nlet v = (space.forward(&v, frames, DividedAxis::Space)? + &v)?;",
  });

  // ================================================================= ALPHAFOLD

  const pairVec = (ctx, n, i, j) => ctx.k[(i * n + j) % 96];
  const msaVec = (ctx, n, s, i) => ctx.k[(s * n + i + 37) % 96];

  /** Pair/MSA views for one AlphaFold operation. Returns {pair, msa} cell maps keyed "i,j". */
  function afOp(op, ctx, n, Rr, f) {
    const pair = {};
    const msa = {};
    const sm = (q, keys, vec, bias) => softmax(keys.map((k, t) => ctx.s(q, vec(k)) + (bias ? bias[t] : 0)));
    if (op === "tri_start" || op === "tri_end") {
      const [i, j] = [f.r, f.c];
      const ks = range(0, n);
      const att = op === "tri_start" ? ks.map((k) => [i, k]) : ks.map((k) => [k, j]);
      const bia = op === "tri_start" ? ks.map((k) => [j, k]) : ks.map((k) => [k, i]);
      const b = bia.map(([a, c]) => 0.5 * dot(pairVec(ctx, n, a, c), ctx.rand(1300, 0.4)));
      bia.forEach(([a, c]) => (pair[a + "," + c] = { cat: "bias", w: null, tip: "edge bias" }));
      const w = sm(pairVec(ctx, n, i, j), att, ([a, c]) => pairVec(ctx, n, a, c), b);
      att.forEach(([a, c], t) => (pair[a + "," + c] = { cat: "exact", w: w[t] }));
    } else if (op === "tri_out" || op === "tri_in") {
      const [i, j] = [f.r, f.c];
      range(0, n).forEach((k) => {
        if (op === "tri_out") {
          pair[j + "," + k] = { cat: "window" };
          pair[i + "," + k] = { cat: "exact" };
        } else {
          pair[k + "," + i] = { cat: "window" };
          pair[k + "," + j] = { cat: "exact" };
        }
      });
    } else if (op === "outer") {
      const [i, j] = [f.r, f.c];
      range(0, Rr).forEach((s) => {
        msa[s + "," + j] = { cat: "window" };
        msa[s + "," + i] = { cat: "exact" };
      });
    } else if (op === "msa_row") {
      const [s, i] = [f.r, f.c];
      const ks = range(0, n);
      const b = ks.map((k) => 0.5 * dot(pairVec(ctx, n, i, k), ctx.rand(1301, 0.4)));
      const w = sm(msaVec(ctx, n, s, i), ks, (k) => msaVec(ctx, n, s, k), b);
      ks.forEach((k, t) => (msa[s + "," + k] = { cat: "exact", w: w[t] }));
      ks.forEach((k) => (pair[i + "," + k] = { cat: "bias", tip: "pair-representation bias" }));
    } else if (op === "msa_col" || op === "msa_global") {
      const [s, i] = [f.r, f.c];
      const rs = range(0, Rr);
      const q = op === "msa_global" ? mean(rs.map((t) => msaVec(ctx, n, t, i))) : msaVec(ctx, n, s, i);
      const w = sm(q, rs, (t) => msaVec(ctx, n, t, i));
      rs.forEach((t, k) => (msa[t + "," + i] = { cat: "exact", w: w[k] }));
    }
    return { pair, msa };
  }
  const AF_LEGENDS = {
    tri_start: { exact: "Edges (i, k): attended", bias: "Edges (j, k): bias on the logits", desc: (i, j) => `Pair (${i}, ${j}) attends along row ${i} to every edge (${i}, k), biased by edge (${j}, k): the third side of triangle i–j–k.` },
    tri_end: { exact: "Edges (k, j): attended", bias: "Edges (k, i): bias on the logits", desc: (i, j) => `Pair (${i}, ${j}) attends along column ${j} to every edge (k, ${j}), biased by edge (k, ${i}).` },
    tri_out: { exact: "Left edges (i, k)", window: "Right edges (j, k)", desc: (i, j) => `Outgoing: pair (${i}, ${j}) = Σₖ left(${i}, k) · right(${j}, k): edges leaving i and j towards a shared k.` },
    tri_in: { exact: "Left edges (k, j)", window: "Right edges (k, i)", desc: (i, j) => `Incoming: pair (${i}, ${j}) = Σₖ left(k, ${j}) · right(k, ${i}): edges arriving at i and j from a shared k.` },
    outer: { exact: "MSA column i", window: "MSA column j", desc: (i, j) => `Pair (${i}, ${j}) gets the mean over MSA rows of the outer product of columns ${i} and ${j}.` },
    msa_row: { exact: "Same MSA row: attended", bias: "Pair row i: bias on the logits", desc: (s, i) => `MSA entry (sequence ${s + 1}, residue ${i}) attends along its row, biased by the pair representation (${i}, k).` },
    msa_col: { exact: "Same residue, every sequence", desc: (s, i) => `MSA entry (sequence ${s + 1}, residue ${i}) attends down column ${i}: the same residue in every aligned sequence.` },
    msa_global: { exact: "Same residue, every sequence", desc: (s, i) => `Global column attention: one query, the mean of column ${i}, so every row of the column gets the same weights. Cheaper for deep MSAs.` },
  };
  function afPanels(op, ctx, n, Rr, S, showMsa) {
    const isMsaOp = op.startsWith("msa");
    const fpanel = isMsaOp ? 0 : showMsa ? 1 : 0;
    const f = !S.initial && S.focus.p === fpanel ? S.focus : isMsaOp ? { r: 1, c: Math.floor(n / 2) } : { r: 1, c: Math.floor(n * 0.6) };
    const { pair, msa } = afOp(op, ctx, n, Rr, f);
    const panels = [];
    if (showMsa)
      panels.push(
        grid({
          title: "MSA representation (rows: aligned sequences × residues)",
          nr: Rr,
          nc: n,
          maxCell: 24,
          hover: isMsaOp ? "cell" : "none",
          rowLabel: (s) => "seq " + (s + 1),
          colLabel: (i) => "res " + i,
          cell: (s, i) => msa[s + "," + i] || null,
          marks: isMsaOp ? [] : [],
        }),
      );
    panels.push(
      grid({
        title: "Pair representation (residue × residue)",
        nr: n,
        nc: n,
        maxCell: 24,
        hover: isMsaOp ? "none" : "cell",
        rowLabel: (i) => "res " + i,
        colLabel: (j) => "" + j,
        cell: (i, j) => pair[i + "," + j] || null,
        mirrorFocus: false,
      }),
    );
    const L = AF_LEGENDS[op];
    return { panels, readout: L.desc(f.r, f.c), legend: L, defaultFocus: { p: fpanel, r: f.r, c: f.c }, focusPanel: fpanel };
  }

  R({
    id: "af_axial",
    name: "Triangle & MSA attention",
    rust: "alphafold::AxialAttention",
    family: "alphafold",
    docs: "modules/alphafold.md#axial-and-triangle-attention",
    paper: "Jumper et al. 2021 (AlphaFold2)",
    repo: "alphafold2",
    causal: "no",
    mask: true,
    exact: "exact",
    input: "pair (n × n) or MSA (rows × n)",
    cost: "O(n³)",
    tags: ["protein"],
    summary:
      "Gated attention along the <b>rows or columns</b> of a 2-D representation, optionally <b>biased by an edge tensor</b>. On the pair representation this is <b>triangle attention</b>: edge (i, j) attends to edges (i, k), biased by the third edge (j, k), so the three sides of every triangle stay consistent. On the MSA it is row attention (biased by the pairs) and column attention.",
    uses: ["Protein structure prediction (the Evoformer)", "Any model over pairwise (graph-edge) features"],
    features: ["Edge bias from any tensor", "Sigmoid gate on the output", "Global column attention for deep MSAs", "Masks hide queries and keys alike"],
    caveats: ["Cost is cubic in the number of residues on the pair representation"],
    params: [{ k: "n", label: "Residues", values: [6, 8, 10], def: 8 }, { k: "op", type: "select", label: "Variant", def: "tri_start", options: [["tri_start", "Triangle attention, starting node"], ["tri_end", "Triangle attention, ending node"], ["msa_row", "MSA row attention (pair bias)"], ["msa_col", "MSA column attention"], ["msa_global", "MSA global column attention"]] }],
    anim: false,
    build(P, ctx, S) {
      return afPanels(P.op, ctx, P.n, 4, S, P.op.startsWith("msa"));
    },
    io: (P) =>
      P.op.startsWith("msa")
        ? { in: [["msa", `(b, rows, ${P.n}, dim)`, ""], ["edges", `(b, ${P.n}, ${P.n}, dim)`, P.op === "msa_row" ? "the pair representation" : "not used"], ["mask", `(b, rows, ${P.n}) u8`, ""]], out: [["update", `(b, rows, ${P.n}, dim)`, "added as a residual"]] }
        : { in: [["pair", `(b, ${P.n}, ${P.n}, dim)`, ""], ["edges", `(b, ${P.n}, ${P.n}, dim)`, "the pair itself"], ["mask", `(b, ${P.n}, ${P.n}) u8`, ""]], out: [["update", `(b, ${P.n}, ${P.n}, dim)`, "added as a residual"]] },
    flow: (P) => [
      { op: "LayerNorm (the edges stay unnormalised)", shape: "", note: "" },
      { op: P.op.endsWith("col") || P.op === "tri_end" || P.op === "msa_global" ? "Fold rows into the batch: attend down each column" : "Fold columns into the batch: attend along each row", shape: "", note: "Axial attention on a 2-D grid." },
      { op: "Add the per-head edge bias to the logits", shape: `(b, h, ${P.n}, ${P.n})`, note: "A linear layer turns each edge into one bias per head." },
      { op: "Softmax, weighted values", shape: "", note: "" },
      { op: "Multiply by a sigmoid gate; output projection", shape: "", note: "The gate is computed from the input." },
    ],
    rustCode: "// dim, heads, dim_head, row_attn, accept_edges, global_query_attn\nlet tri = AlphaFoldAxialAttention::new(128, 4, 32, true, true, false, vb.pp(\"tri_start\"))?;\nlet update = tri.forward(&pair, Some(&pair), Some(&pair_mask))?;",
  });

  R({
    id: "tri_mult",
    name: "Triangle multiplicative update",
    rust: "alphafold::TriangleMultiplicativeModule",
    family: "alphafold",
    docs: "modules/alphafold.md#triangle-multiplicative-update",
    paper: "Jumper et al. 2021 (AlphaFold2)",
    repo: "alphafold2",
    causal: "no",
    mask: true,
    exact: "different",
    input: "pair (n × n)",
    cost: "O(n³)",
    tags: ["protein"],
    summary:
      "Not attention but its cheaper cousin. Edge (i, j) is updated from the <b>two other sides</b> of every triangle i–j–k, through gated linear projections: <code>Σₖ left(i, k) · right(j, k)</code> (outgoing) or <code>Σₖ left(k, j) · right(k, i)</code> (incoming).",
    uses: ["The pair stack of the Evoformer", "Enforcing triangle-inequality-like consistency in pairwise features"],
    features: ["Outgoing and incoming variants", "Gated projections and output gate"],
    caveats: [],
    params: [{ k: "n", label: "Residues", values: [6, 8, 10], def: 8 }, { k: "op", type: "select", label: "Direction", def: "tri_out", options: [["tri_out", "Outgoing"], ["tri_in", "Incoming"]] }],
    anim: false,
    build(P, ctx, S) {
      return afPanels(P.op, ctx, P.n, 4, S, false);
    },
    io: (P) => ({ in: [["pair", `(b, ${P.n}, ${P.n}, dim)`, ""], ["mask", `(b, ${P.n}, ${P.n}) u8`, ""]], out: [["update", `(b, ${P.n}, ${P.n}, dim)`, ""]] }),
    flow: (P) => [
      { op: "LayerNorm; gated projections to left and right", shape: `(b, ${P.n}, ${P.n}, hidden) ×2`, note: "" },
      { op: P.op === "tri_out" ? "out[i, j] = Σₖ left[i, k] · right[j, k]" : "out[i, j] = Σₖ left[k, j] · right[k, i]", shape: `(b, ${P.n}, ${P.n}, hidden)`, note: "An einsum over the shared third residue k." },
      { op: "LayerNorm, output gate, projection", shape: `(b, ${P.n}, ${P.n}, dim)`, note: "" },
    ],
    rustCode: "// dim, hidden_dim, outgoing\nlet tri_out = TriangleMultiplicativeModule::new(128, 128, true, vb.pp(\"tri_out\"))?;\nlet update = tri_out.forward(&pair, None)?;",
  });

  R({
    id: "evoformer",
    name: "Evoformer block",
    rust: "alphafold::EvoformerBlock",
    family: "alphafold",
    docs: "modules/alphafold.md#the-evoformer-block",
    paper: "Jumper et al. 2021 (AlphaFold2)",
    repo: "alphafold2",
    causal: "no",
    mask: true,
    exact: "exact",
    input: "MSA + pair",
    cost: "O(n³ + rows·n²)",
    tags: ["protein"],
    summary:
      "The trunk block of AlphaFold2. The <b>MSA stack</b> updates the alignment (row attention biased by the pairs, then column attention). The <b>pair stack</b> then pulls information from the MSA (outer-product mean) and makes the pairs consistent (two triangle updates, two triangle attentions). Step through the tabs to see what each operation reads.",
    uses: ["Protein structure prediction trunks", "Co-evolution models over sequence alignments"],
    features: ["Parameters named <code>layer.0</code>–<code>layer.3</code>, as in PyTorch", "GEGLU transitions", "Stack with <code>vb.pp(\"layers\").pp(i)</code>"],
    caveats: ["The outer-product mean divides masked means twice, as in alphafold2-pytorch", "Not ported: embeddings, recycling, templates, structure heads"],
    params: [{ k: "n", label: "Residues", values: [6, 8], def: 8 }],
    stages: [
      ["msa_row", "1 · MSA row"],
      ["msa_col", "2 · MSA column"],
      ["outer", "3 · Outer mean"],
      ["tri_out", "4 · Tri out"],
      ["tri_in", "5 · Tri in"],
      ["tri_start", "6 · Tri attn start"],
      ["tri_end", "7 · Tri attn end"],
    ],
    anim: false,
    build(P, ctx, S) {
      return afPanels(S.stage || "msa_row", ctx, P.n, 4, S, true);
    },
    io: (P) => ({ in: [["pair", `(b, ${P.n}, ${P.n}, dim)`, ""], ["msa", `(b, rows, ${P.n}, dim)`, ""], ["masks", `(b, ${P.n}, ${P.n}), (b, rows, ${P.n})`, ""]], out: [["pair", `(b, ${P.n}, ${P.n}, dim)`, ""], ["msa", `(b, rows, ${P.n}, dim)`, ""]] }),
    flow: () => [
      { op: "MSA row attention, biased by the pair representation", shape: "", note: "Residues in one sequence talk to each other; the pairs say who should listen to whom." },
      { op: "MSA column attention", shape: "", note: "The same residue across aligned sequences: evolutionary information." },
      { op: "MSA transition (GEGLU feed-forward)", shape: "", note: "" },
      { op: "Outer-product mean: MSA → pair", shape: "", note: "Co-variation between columns i and j becomes pair features." },
      { op: "Triangle multiplicative updates (outgoing, incoming)", shape: "", note: "" },
      { op: "Triangle attention (starting node, ending node)", shape: "", note: "" },
      { op: "Pair transition", shape: "", note: "Each step is added as a residual." },
    ],
    rustCode: "// dim, heads, dim_head, global_column_attn\nlet block = EvoformerBlock::new(128, 4, 32, false, vb.pp(\"evoformer\"))?;\nlet (pair, msa) = block.forward(&pair, &msa, Some(&pair_mask), Some(&msa_mask))?;",
  });

  R({
    id: "ipa",
    name: "Invariant Point Attention",
    rust: "ipa::InvariantPointAttention",
    family: "alphafold",
    docs: "modules/alphafold.md#invariant-point-attention",
    paper: "Jumper et al. 2021 (AlphaFold2)",
    repo: "invariant-point-attention",
    causal: "no",
    mask: true,
    exact: "exact",
    input: "residues + rigid frames",
    cost: "O(n²)",
    tags: ["protein"],
    summary:
      "Each residue has a position and an orientation (a <b>rigid frame</b>). Besides ordinary scalar attention, each residue places <b>query and key points</b> in its own frame, and the logits reward query points that land near key points in 3-D. Distances don't change when the whole structure moves, so the output is <b>invariant to global rotation and translation</b>. Press the button to check.",
    uses: ["AlphaFold2's structure module", "Protein design and docking models over backbone frames"],
    features: ["Scalar + point + pairwise logits", "IpaBlock adds a feed-forward; IpaTransformer predicts quaternion and translation updates", "A property test checks the invariance"],
    caveats: ["Drawn in 2-D here; the module works in 3-D"],
    params: [{ k: "n", label: "Residues", values: [6, 8, 10], def: 8 }],
    anim: false,
    build(P, ctx, S) {
      const n = P.n;
      const app = S.app;
      const st = app ? app._ipa || (app._ipa = { phi: 0, tx: 0, ty: 0 }) : { phi: 0, tx: 0, ty: 0 };
      const focus = !S.initial && S.focus && S.focus.r < n ? S.focus.r : 2;
      const rng = mulberry32(ctx.seed * 71 + 3);
      // local structure: positions on a wiggly chain, frame angles
      const base = range(0, n).map((i) => [i * 1.0 - n / 2, Math.sin(i * 1.1) * 1.6 + gauss(rng) * 0.3]);
      const ang = range(0, n).map(() => rng() * Math.PI * 2);
      const qp = range(0, n).map(() => [gauss(rng) * 1.2, gauss(rng) * 1.2]);
      const kp = range(0, n).map(() => [gauss(rng) * 1.2, gauss(rng) * 1.2]);
      const rot = (v, a) => [v[0] * Math.cos(a) - v[1] * Math.sin(a), v[0] * Math.sin(a) + v[1] * Math.cos(a)];
      const world = (i, local) => {
        const p = rot(base[i], st.phi);
        const g = rot(local, ang[i] + st.phi);
        return [p[0] + g[0] + st.tx, p[1] + g[1] + st.ty];
      };
      const pos = range(0, n).map((i) => world(i, [0, 0]));
      const Q = range(0, n).map((i) => world(i, qp[i]));
      const K = range(0, n).map((i) => world(i, kp[i]));
      const weights = (fi) => softmax(range(0, n).map((j) => ctx.s(ctx.q[fi], ctx.k[j]) - 0.25 * ((Q[fi][0] - K[j][0]) ** 2 + (Q[fi][1] - K[j][1]) ** 2)));
      const w = weights(focus);
      if (!st.ref || st.refFocus !== focus || st.refSeed !== ctx.seed || st.refN !== n) Object.assign(st, { ref: w, refFocus: focus, refSeed: ctx.seed, refN: n });
      const drift = Math.max(...w.map((x, j) => Math.abs(x - st.ref[j])));
      const panel = {
        kind: "custom",
        title: "Residues with their frames · click one",
        cats: ["exact", "special", "routed"],
        render: (application, width) => {
          const Wd = Math.min(width, 560);
          const Hd = 340;
          const all = [...pos, ...Q, ...K];
          const cx = mean(all.map((p) => [p[0], p[1]]));
          const span = Math.max(...all.map((p) => Math.max(Math.abs(p[0] - cx[0]), Math.abs(p[1] - cx[1])))) + 1;
          const sc = (0.95 * Math.min(Wd, Hd)) / 2 / span;
          const X = (p) => Wd / 2 + (p[0] - cx[0]) * sc;
          const Y = (p) => Hd / 2 - (p[1] - cx[1]) * sc;
          const parts = [];
          for (let i = 0; i + 1 < n; i++) parts.push(`<line class="av-chain" x1="${X(pos[i])}" y1="${Y(pos[i])}" x2="${X(pos[i + 1])}" y2="${Y(pos[i + 1])}"/>`);
          const mx = Math.max(...w);
          range(0, n).forEach((j) => parts.push(`<line class="av-attnline" x1="${X(Q[focus])}" y1="${Y(Q[focus])}" x2="${X(K[j])}" y2="${Y(K[j])}" stroke-width="${(1 + 9 * (w[j] / mx)).toFixed(1)}" stroke-opacity="${(0.25 + 0.75 * (w[j] / mx)).toFixed(2)}"/>`));
          range(0, n).forEach((i) => {
            const ax = world(i, [0.9, 0]);
            const ay = world(i, [0, 0.9]);
            parts.push(`<line class="av-frame" x1="${X(pos[i])}" y1="${Y(pos[i])}" x2="${X(ax)}" y2="${Y(ax)}"/><line class="av-frame av-frame--y" x1="${X(pos[i])}" y1="${Y(pos[i])}" x2="${X(ay)}" y2="${Y(ay)}"/>`);
            parts.push(`<circle class="${i === focus ? "av-res av-res--focus" : "av-res"}" cx="${X(pos[i])}" cy="${Y(pos[i])}" r="9"/><text class="av-celltext" x="${X(pos[i])}" y="${Y(pos[i]) + 3.5}" text-anchor="middle">${i}</text>`);
            if (i !== focus) parts.push(`<circle class="c-routed" cx="${X(K[i])}" cy="${Y(K[i])}" r="4" fill-opacity="0.9"/>`);
          });
          parts.push(`<circle class="c-special" cx="${X(Q[focus])}" cy="${Y(Q[focus])}" r="6" fill-opacity="0.95"/>`);
          const el = document.createElement("div");
          el.className = "av-svg";
          el.innerHTML = `<svg viewBox="0 0 ${Wd} ${Hd}" width="${Wd}" height="${Hd}" role="img" aria-label="residues, frames and point attention">${parts.join("")}</svg>`;
          el.querySelector("svg").addEventListener("click", (ev) => {
            const rect = ev.currentTarget.getBoundingClientRect();
            const x = ((ev.clientX - rect.left) / rect.width) * Wd;
            const y = ((ev.clientY - rect.top) / rect.height) * Hd;
            let best = 0;
            pos.forEach((p, i) => (Math.hypot(X(p) - x, Y(p) - y) < Math.hypot(X(pos[best]) - x, Y(pos[best]) - y) ? (best = i) : 0));
            application.focus = { p: 0, r: best, c: 0 };
            application.renderStage();
          });
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "av-btn";
          btn.textContent = "⟳ Rotate and move the whole structure";
          btn.addEventListener("click", () => {
            const target = st.phi + 0.6 + Math.random() * 2;
            const tx = (Math.random() - 0.5) * 6;
            const ty = (Math.random() - 0.5) * 4;
            const [p0, x0, y0] = [st.phi, st.tx, st.ty];
            let k = 0;
            const t = setInterval(() => {
              k++;
              const a = k / 20;
              st.phi = p0 + (target - p0) * a;
              st.tx = x0 + (tx - x0) * a;
              st.ty = y0 + (ty - y0) * a;
              application.renderStage();
              if (k >= 20) clearInterval(t);
            }, 40);
          });
          const wrap = document.createElement("div");
          wrap.append(el, btn);
          return wrap;
        },
      };
      const top = w.map((x, j) => [x, j]).sort((a, b) => b[0] - a[0]).slice(0, 3);
      const readout = `Residue <b>${focus}</b> attends most to ${top.map(([x, j]) => `residue ${j} (${fmt(x, 3)})`).join(", ")}. Largest change in its weights since the last re-draw: <b>${drift.toExponential(1)}</b>: moving the whole structure doesn't change the attention.`;
      return { panels: [panel], readout, legend: { exact: "Attention from the selected residue (thicker = larger weight)", special: "Its query point, placed in its own frame", routed: "Other residues' key points, in their frames" }, defaultFocus: { p: 0, r: 2, c: 0 } };
    },
    io: () => ({
      in: [["single", "(b, n, dim)", "per-residue features"], ["pairwise", "(b, n, n, pair_dim)", "optional"], ["rotations", "(b, n, 3, 3)", "frame orientations"], ["translations", "(b, n, 3)", "frame positions"], ["mask", "(b, n) u8", ""]],
      out: [["y", "(b, n, dim)", "invariant to a global rigid motion"]],
    }),
    flow: () => [
      { op: "Scalar queries, keys, values (as in normal attention)", shape: "(b, h, n, 16)", note: "" },
      { op: "Query, key and value points in each residue's local frame", shape: "(b, h, n, 4, 3)", note: "Each residue proposes a few 3-D points relative to itself." },
      { op: "Map the points to global coordinates: p·R + t", shape: "", note: "Now points from different residues can be compared." },
      { op: "Logits = scalar q·k − γ·Σ|q_point − k_point|² + pair bias", shape: "(b, h, n, n)", note: "Only distances enter, and distances don't change under a global rotation or translation." },
      { op: "Softmax; gather scalar values, points (mapped back to the local frame) and pair features", shape: "", note: "Mapping the output points back to the local frame is what keeps the output invariant." },
      { op: "Concatenate and project", shape: "(b, n, dim)", note: "" },
    ],
    costFn: (n) => n * n,
    costNote: "Quadratic, like exact attention, with a few extra terms per pair.",
    rustCode: "let cfg = IpaConfig::new(384); // 8 heads, scalar dims 16, point dims 4\nlet ipa = InvariantPointAttention::new(cfg, vb.pp(\"ipa\"))?;\nlet y = ipa.forward(&single, Some(&pair), &rotations, &translations, Some(&mask))?;",
    thumbSvg:
      '<svg viewBox="0 0 64 64" width="64" height="64"><path class="av-chain" d="M6,40 L16,26 L26,34 L36,20 L46,30 L58,18" fill="none"/><g class="c-exact"><circle cx="6" cy="40" r="4"/><circle cx="16" cy="26" r="4"/><circle cx="26" cy="34" r="4"/><circle cx="36" cy="20" r="4"/><circle cx="46" cy="30" r="4"/><circle cx="58" cy="18" r="4"/></g></svg>',
  });
})();
