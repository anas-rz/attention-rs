/*
 * Interactive attention explorer for the attention-rs docs (docs/visualizer.md).
 *
 * core.js holds the engine: toy data, small linear-algebra helpers, rendering and interaction.
 * modules.js registers one entry per attention module with AttentionViz.register(...).
 * No dependencies; everything is drawn as inline SVG/HTML so the page works offline.
 */
(() => {
  "use strict";

  // ---------------------------------------------------------------- maths helpers

  function mulberry32(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(rng) {
    const u = Math.max(rng(), 1e-12);
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
  }
  const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
  const add = (a, b) => a.map((x, i) => x + b[i]);
  const scale = (a, s) => a.map((x) => x * s);
  const norm = (a) => Math.sqrt(dot(a, a));
  function mean(vs) {
    const out = new Array(vs[0].length).fill(0);
    vs.forEach((v) => v.forEach((x, i) => (out[i] += x / vs.length)));
    return out;
  }
  function softmax(xs) {
    const m = Math.max(...xs);
    const e = xs.map((x) => Math.exp(x - m));
    const s = e.reduce((a, b) => a + b, 0);
    return e.map((x) => x / s);
  }
  const matmul = (A, B) => A.map((row) => B[0].map((_, j) => row.reduce((s, x, k) => s + x * B[k][j], 0)));
  const transpose = (A) => A[0].map((_, j) => A.map((r) => r[j]));
  const eye = (n, s = 1) => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? s : 0)));
  const msub = (A, B) => A.map((r, i) => r.map((x, j) => x - B[i][j]));
  const mscale = (A, s) => A.map((r) => r.map((x) => x * s));
  /** Iterative Moore-Penrose pseudo-inverse, as in the Nystromformer paper. */
  function pinv(K, iters = 6) {
    const n = K.length;
    const absK = K.map((r) => r.map(Math.abs));
    const rowMax = Math.max(...absK.map((r) => r.reduce((a, b) => a + b, 0)));
    const colMax = Math.max(...transpose(absK).map((r) => r.reduce((a, b) => a + b, 0)));
    let Z = mscale(transpose(K), 1 / (rowMax * colMax));
    const I = eye(n);
    for (let t = 0; t < iters; t++) {
      const KZ = matmul(K, Z);
      const inner = msub(mscale(I, 7), KZ);
      const mid = msub(mscale(I, 15), matmul(KZ, inner));
      Z = mscale(matmul(Z, msub(mscale(I, 13), matmul(KZ, mid))), 0.25);
    }
    return Z;
  }
  const elu1 = (x) => (x > 0 ? x + 1 : Math.exp(x));

  // ---------------------------------------------------------------- toy data

  /*
   * A short "document" whose words come from four topics. Words of the same topic get nearby
   * vectors, so content-based modules (Routing, Reformer, Sinkhorn, NSA) visibly group them.
   */
  const PRESETS = {
    story:
      "the cat sat on the warm mat while a dog slept near the old barn . birds sang in the tall " +
      "trees and the farmer walked to the river with his dog before rain came over the hills . " +
      "the cat watched the birds from the barn roof as the sun went down behind the trees",
    code:
      "fn attend ( q , k , v ) { let sim = matmul ( q , k ) ; let attn = softmax ( sim ) ; " +
      "let out = matmul ( attn , v ) ; return out }",
    echo:
      "cat dog bird cat river dog bird cat barn river dog cat bird roof cat dog",
    recall:
      "key alpha is red ; key beta is blue ; key gamma is gold ; key delta is green ; " +
      "question : what color is beta ? answer : blue",
  };
  const TEXT = PRESETS.story.split(" ");
  const TOPIC = {};
  ["cat", "dog", "birds", "bird", "farmer", "alpha", "beta", "gamma", "delta"].forEach((w) => (TOPIC[w] = 0));
  ["mat", "barn", "trees", "river", "hills", "roof", "sun", "rain", "red", "blue", "gold", "green"].forEach((w) => (TOPIC[w] = 1));
  ["sat", "slept", "sang", "walked", "came", "watched", "went", "matmul", "softmax", "attend", "return"].forEach((w) => (TOPIC[w] = 2));
  const TOPIC_NAMES = ["animals / keys", "places / values", "actions / ops", "small words"];
  const D = 6;

  function hashWord(w) {
    let h = 2166136261 >>> 0;
    for (let i = 0; i < w.length; i++) {
      h ^= w.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return h >>> 0;
  }

  function makeCtx(seed, customText = "", temp = 1.0) {
    const rng = mulberry32(1000 + seed * 7919);
    const centers = Array.from({ length: 4 }, () => Array.from({ length: D }, () => gauss(rng) * 1.3));
    const wordVec = {};
    const customTokens = (customText || "")
      .trim()
      .split(/\s+/)
      .filter(Boolean);
    const baseWords = customTokens.length >= 2 ? customTokens : TEXT;
    const N = 96;
    const words = Array.from({ length: N }, (_, t) => baseWords[t % baseWords.length]);
    const k = [];
    const q = [];
    const v = [];
    words.forEach((w) => {
      const wl = w.toLowerCase();
      const topic = TOPIC[wl] != null ? TOPIC[wl] : hashWord(wl) % 4;
      if (!wordVec[wl]) {
        const wr = mulberry32(hashWord(wl) ^ (seed * 2654435761));
        wordVec[wl] = add(
          centers[topic],
          Array.from({ length: D }, () => gauss(wr) * 0.55),
        );
      }
      const kv = add(wordVec[wl], Array.from({ length: D }, () => gauss(rng) * 0.22));
      k.push(kv);
      q.push(add(kv, Array.from({ length: D }, () => gauss(rng) * 0.3)));
      v.push(Array.from({ length: D }, () => gauss(rng)));
    });
    const safeTemp = Math.max(0.15, Number(temp) || 1.0);
    const sc = 1.6 / (Math.sqrt(D) * safeTemp);
    return {
      seed,
      customText,
      temp: safeTemp,
      rng,
      D,
      words,
      topic: (t) => {
        const wl = words[t].toLowerCase();
        return TOPIC[wl] != null ? TOPIC[wl] : hashWord(wl) % 4;
      },
      k,
      q,
      v,
      /** scaled dot product between two vectors (scaled by 1 / temperature) */
      s: (a, b) => dot(a, b) * sc,
      sc,
      /** a fresh random vector, deterministic for a given (seed, salt) */
      rand: (salt, s = 1) => {
        const r = mulberry32(seed * 31 + salt * 977 + 17);
        return Array.from({ length: D }, () => gauss(r) * s);
      },
    };
  }

  // ---------------------------------------------------------------- categories (legend)

  /*
   * Fixed meaning -> fixed colour, across every module ("colour follows the entity"). Modules may
   * relabel a category for their own legend, but the meaning stays close.
   */
  const CATS = {
    exact: { slot: 1, label: "Exact attention: a softmax weight per query-key pair" },
    window: { slot: 2, label: "Local window: nearby tokens only" },
    summary: { slot: 3, label: "Summary token: pooled, projected, compressed or latent" },
    memory: { slot: 4, label: "Memory: memory key/values, cached block, compressive memory" },
    routed: { slot: 5, label: "Content-chosen: routed, hashed or selected by score" },
    special: { slot: 6, label: "Special token: CLS, null key, learned sink" },
    kernel: { slot: 7, label: "Kernel / linear: mixed through a shared summary, no per-pair softmax" },
    bias: { slot: 8, label: "Bias source: adds to the logits, isn't attended to" },
  };

  // ---------------------------------------------------------------- panel builders

  const tokCols = (ctx, n, from = 0) =>
    Array.from({ length: n }, (_, j) => ({ label: ctx.words[from + j], tok: from + j, vec: ctx.k[from + j] }));
  const tokRows = (ctx, n, from = 0) =>
    Array.from({ length: n }, (_, i) => ({ label: ctx.words[from + i], tok: from + i, vec: ctx.q[from + i] }));

  /**
   * A query x key matrix. `allow(i, j)` returns null (not attended), a category name, or
   * `{cat, logit?, w?, tip?}`. Weights are normalised per row:
   *   mode "softmax": softmax of the logits (default: scaled q.k) over the allowed entries;
   *   mode "given":   the provided non-negative `w`, divided by the row sum;
   *   mode "raw":     the provided `w`, as is (e.g. ReLU attention, which isn't normalised).
   */
  function matrix(ctx, o) {
    const rows = o.rows;
    const cols = o.cols;
    const mode = o.mode || "softmax";
    const cells = rows.map((r, i) => {
      const out = new Array(cols.length).fill(null);
      const live = [];
      cols.forEach((c, j) => {
        let a = o.allow(i, j);
        if (!a) return;
        if (typeof a === "string") a = { cat: a };
        const logit = a.logit ?? (r.vec && c.vec ? ctx.s(r.vec, c.vec) : 0);
        out[j] = { cat: a.cat, tip: a.tip, logit, w: a.w };
        live.push(j);
      });
      if (!live.length) return out;
      if (mode === "softmax") {
        const p = softmax(live.map((j) => out[j].logit));
        live.forEach((j, t) => (out[j].w = p[t]));
      } else if (mode === "given") {
        const s = live.reduce((acc, j) => acc + Math.max(0, out[j].w), 0) || 1;
        live.forEach((j) => (out[j].w = Math.max(0, out[j].w) / s));
      }
      return out;
    });
    return {
      kind: "grid",
      hover: "row",
      title: o.title,
      sub: o.sub,
      nr: rows.length,
      nc: cols.length,
      cells,
      rowLabel: (i) => rows[i].label,
      colLabel: (j) => cols[j].label,
      rowTok: (i) => rows[i].tok,
      colTok: (j) => cols[j].tok,
      bands: o.bands,
      rowBands: o.rowBands,
      sepCols: o.sepCols,
      sepRows: o.sepRows,
      strip: o.strip !== false,
      overlay: o.overlay,
      valueName: o.valueName,
      rowName: o.rowName || "query",
      colName: o.colName || "key",
    };
  }

  /** Separators every `k` columns/rows (for windows, buckets, blocks). */
  const every = (n, k, offset = 0) => {
    const out = [];
    for (let x = k; x < n; x += k) out.push(x + offset);
    return out;
  };

  /** A spatial grid (images, pair representations). `cell(r, c)` returns null or {cat, w, tip, text}. */
  function grid(o) {
    const cells = Array.from({ length: o.nr }, (_, r) => Array.from({ length: o.nc }, (_, c) => o.cell(r, c)));
    return { kind: "grid", hover: o.hover || "cell", strip: false, ...o, cells };
  }

  /** Mean of `vecs[idx]`. */
  const meanOf = (vecs, idx) => mean(idx.map((i) => vecs[i]));
  const range = (a, b) => Array.from({ length: Math.max(0, b - a) }, (_, i) => a + i);

  /** Mean |difference| between two row-normalised weight grids over the shared shape. */
  function weightError(A, B) {
    let s = 0;
    let c = 0;
    A.forEach((row, i) =>
      row.forEach((x, j) => {
        const a = x ? x.w : 0;
        const b = B[i][j] ? B[i][j].w : 0;
        s += Math.abs(a - b);
        c += 1;
      }),
    );
    return s / c;
  }

  // ---------------------------------------------------------------- DOM helpers

  const esc = (s) =>
    String(s).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch]);
  function h(tag, attrs = {}, ...kids) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "html") el.innerHTML = v;
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids.flat()) {
      if (kid == null || kid === false) continue;
      el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
    return el;
  }
  const fmt = (x, d = 2) => (Math.abs(x) >= 100 ? x.toFixed(0) : x.toFixed(d));
  function fmtBig(x) {
    if (x >= 1e9) return (x / 1e9).toFixed(1) + "B";
    if (x >= 1e6) return (x / 1e6).toFixed(1) + "M";
    if (x >= 1e3) return (x / 1e3).toFixed(1) + "k";
    return x.toFixed(0);
  }

  // ---------------------------------------------------------------- grid rendering

  function cellAt(p, r, c) {
    return p.cells[r] ? p.cells[r][c] : null;
  }

  function gridGeometry(p, maxW) {
    const showRowLabels = p.rowLabel && !p.noLabels;
    const lw = showRowLabels ? 58 : 4;
    const fit = Math.floor((maxW - lw - 6) / p.nc);
    const cs = Math.max(6, Math.min(p.maxCell || 24, fit));
    const showColLabels = p.colLabel && !p.noLabels && cs >= 11;
    const bandH = p.bands && p.bands.length ? 16 : 0;
    const top = bandH + (showColLabels ? 44 : 4);
    return { lw, cs, top, bandH, showRowLabels, showColLabels, w: lw + p.nc * cs + 6, h: top + p.nr * cs + 4 };
  }

  function renderGrid(p, focus, maxW, thumb = false) {
    const g = thumb ? { lw: 0, cs: Math.max(2, Math.floor(maxW / Math.max(p.nc, p.nr))), top: 0, bandH: 0 } : gridGeometry(p, maxW);
    if (thumb) {
      g.w = p.nc * g.cs;
      g.h = p.nr * g.cs;
    }
    const { lw, cs, top } = g;
    const parts = [];
    const rowMax = p.cells.map((row) => Math.max(1e-9, ...row.map((x) => (x && x.w > 0 ? x.w : 0))));
    const globalMax = p.globalNorm ? Math.max(...rowMax) : null;
    for (let r = 0; r < p.nr; r++) {
      for (let c = 0; c < p.nc; c++) {
        const x = lw + c * cs;
        const y = top + r * cs;
        const cell = cellAt(p, r, c);
        const gap = cs >= 8 ? 1 : 0;
        if (!cell || !cell.cat) {
          parts.push(`<rect class="av-empty" x="${x}" y="${y}" width="${cs - gap}" height="${cs - gap}" rx="${cs > 10 ? 2 : 0}"/>`);
        } else {
          const w = cell.w == null ? 1 : Math.max(0, cell.w);
          const m = globalMax ?? rowMax[r];
          const op = cell.w == null ? 0.9 : w <= 0 ? 0.12 : 0.22 + 0.78 * Math.min(1, w / m);
          parts.push(
            `<rect class="c-${cell.cat}" x="${x}" y="${y}" width="${cs - gap}" height="${cs - gap}" rx="${cs > 10 ? 2 : 0}" fill-opacity="${op.toFixed(3)}"/>`,
          );
        }
        if (!thumb && cell && cell.text != null && cs >= 14) {
          parts.push(`<text class="av-celltext" x="${x + cs / 2 - 0.5}" y="${y + cs / 2 + 3.5}" text-anchor="middle">${esc(cell.text)}</text>`);
        }
      }
    }
    if (!thumb) {
      (p.sepCols || []).forEach((c) => {
        const x = lw + c * cs - 0.5;
        parts.push(`<line class="av-sep" x1="${x}" y1="${top - 2}" x2="${x}" y2="${top + p.nr * cs}"/>`);
      });
      (p.sepRows || []).forEach((r) => {
        const y = top + r * cs - 0.5;
        parts.push(`<line class="av-sep" x1="${lw - 2}" y1="${y}" x2="${lw + p.nc * cs}" y2="${y}"/>`);
      });
      (p.bands || []).forEach((b) => {
        const x1 = lw + b.from * cs;
        const x2 = lw + b.to * cs - 1;
        parts.push(`<line class="av-band" x1="${x1}" y1="10" x2="${x2}" y2="10"/>`);
        parts.push(`<text class="av-bandtext" x="${(x1 + x2) / 2}" y="7" text-anchor="middle">${esc(b.label)}</text>`);
      });
      if (g.showColLabels) {
        for (let c = 0; c < p.nc; c++) {
          const x = lw + c * cs + cs / 2 + 3;
          parts.push(
            `<text class="av-label" transform="translate(${x},${top - 4}) rotate(-60)">${esc(p.colLabel(c))}</text>`,
          );
        }
      }
      if (g.showRowLabels) {
        const stepR = cs >= 11 ? 1 : Math.ceil(11 / cs);
        for (let r = 0; r < p.nr; r += stepR) {
          parts.push(
            `<text class="av-label" x="${lw - 4}" y="${top + r * cs + cs / 2 + 3}" text-anchor="end">${esc(p.rowLabel(r))}</text>`,
          );
        }
      }
      if (p.overlay) {
        const o = p.overlay;
        parts.push(
          `<rect class="av-overlay" x="${lw + o.c0 * cs - 1.5}" y="${top + o.r0 * cs - 1.5}" width="${(o.c1 - o.c0) * cs + 2}" height="${(o.r1 - o.r0) * cs + 2}" rx="3"/>`,
        );
      }
      (p.marks || []).forEach(([r, c]) => {
        parts.push(`<rect class="av-mark" x="${lw + c * cs - 0.5}" y="${top + r * cs - 0.5}" width="${cs}" height="${cs}" rx="2"/>`);
      });
      if (focus && focus.r != null) {
        if (p.hover === "row" && focus.r < p.nr) {
          parts.push(`<rect class="av-focus" x="${lw - 1.5}" y="${top + focus.r * cs - 1.5}" width="${p.nc * cs + 2}" height="${cs + 2}" rx="3"/>`);
        } else if (p.hover === "col" && focus.c < p.nc) {
          parts.push(`<rect class="av-focus" x="${lw + focus.c * cs - 1.5}" y="${top - 1.5}" width="${cs + 2}" height="${p.nr * cs + 2}" rx="3"/>`);
        } else if (p.hover === "cell" && focus.r < p.nr && focus.c < p.nc) {
          parts.push(`<rect class="av-focus" x="${lw + focus.c * cs - 1.5}" y="${top + focus.r * cs - 1.5}" width="${cs + 2}" height="${cs + 2}" rx="3"/>`);
        }
      }
    }
    return { svg: `<svg viewBox="0 0 ${g.w} ${g.h}" width="${g.w}" height="${g.h}" role="img">${parts.join("")}</svg>`, g };
  }

  // ---------------------------------------------------------------- the app

  const FAMILIES = [
    ["exact", "Exact"],
    ["frontier", "Frontier & serving"],
    ["efficient", "Efficient"],
    ["sparse", "Content-based sparse"],
    ["recurrence", "Memory & recurrence"],
    ["latent", "Latent & cross"],
    ["vision", "Vision & video"],
    ["alphafold", "AlphaFold2"],
  ];
  const TAGS = [
    ["lm", "Language models (causal)"],
    ["serving", "Production serving / KV cache"],
    ["long", "Long sequences"],
    ["stream", "Streaming / unbounded input"],
    ["exact-result", "Needs the exact result"],
    ["sets", "Sets, multimodal, latents"],
    ["vision", "Images & video"],
    ["protein", "Proteins & 3-D structure"],
    ["encoder", "Encoders / classification"],
  ];

  const COMPARE_PRESETS = [
    ["MHA vs Differential", "mha", "diff_attn"],
    ["MHA vs NSA", "mha", "nsa"],
    ["Linear vs Gated DeltaNet", "linear", "gated_delta"],
    ["MHA vs FlexAttention", "mha", "flex"],
    ["Local vs StreamingLLM/Flex", "local", "flex"],
    ["MHA vs MLA (DeepSeek)", "mha", "mla"],
    ["Padded vs Varlen", "mha", "varlen"],
  ];

  function gridSparsity(p) {
    if (!p || p.kind !== "grid" || !p.nr || !p.nc) return null;
    let active = 0;
    const total = p.nr * p.nc;
    for (let r = 0; r < p.nr; r++) {
      for (let c = 0; c < p.nc; c++) {
        if (p.cells[r][c] && p.cells[r][c].cat) active++;
      }
    }
    return { active, total, pct: ((1 - active / total) * 100).toFixed(0) };
  }

  function rowEntropy(row) {
    const ws = row.filter((x) => x && x.cat && x.w > 0).map((x) => x.w);
    const sum = ws.reduce((a, b) => a + b, 0);
    if (!ws.length || sum <= 0) return null;
    let H = 0;
    for (const w of ws) {
      const p = w / sum;
      if (p > 1e-12) H -= p * Math.log2(p);
    }
    return H;
  }

  /** BertViz-style curved Bezier attention arcs for the currently focused query row. */
  function renderArcs(p, r, onPickRow) {
    const nc = p.nc;
    if (nc > 36 || !p.colLabel || !p.rowLabel) return null;
    const row = p.cells[r] || [];
    const maxW = Math.max(1e-9, ...row.map((x) => (x && x.w > 0 ? x.w : 0)));
    const slotW = Math.max(28, Math.min(48, Math.floor(680 / Math.max(nc, 6))));
    const W = Math.max(300, nc * slotW + 24);
    const arcH = 74;
    const H = arcH + 34;
    const xOf = (c) => 12 + c * slotW + slotW / 2;
    const selfCol = p.rowTok && p.colTok ? range(0, nc).find((c) => p.colTok(c) === p.rowTok(r)) : r < nc ? r : 0;
    const qx = xOf(selfCol != null ? selfCol : Math.min(r, nc - 1));
    const parts = [];
    for (let c = 0; c < nc; c++) {
      const cell = row[c];
      if (!cell || !cell.cat) continue;
      const kx = xOf(c);
      const normW = cell.w == null ? 0.75 : Math.max(0, Math.min(1, cell.w / maxW));
      if (normW < 0.02) continue;
      const sw = (1.1 + 3.6 * normW).toFixed(2);
      const op = (0.18 + 0.8 * normW).toFixed(2);
      const dist = Math.abs(kx - qx);
      if (dist < 1) {
        // Self-attention loop above the token
        parts.push(
          `<path class="av-arc c-${cell.cat}" d="M${qx - 6},${arcH} C${qx - 16},${arcH - 36} ${qx + 16},${arcH - 36} ${qx + 6},${arcH}" stroke-width="${sw}" stroke-opacity="${op}"/>`,
        );
      } else {
        const lift = Math.min(arcH - 8, 20 + dist * 0.24);
        const mx = (qx + kx) / 2;
        parts.push(
          `<path class="av-arc c-${cell.cat}" d="M${qx},${arcH} Q${mx},${arcH - lift} ${kx},${arcH}" stroke-width="${sw}" stroke-opacity="${op}"/>`,
        );
      }
    }
    const labels = [];
    for (let c = 0; c < nc; c++) {
      const cx = xOf(c);
      const isSelf = c === selfCol;
      const cell = row[c];
      const lbl = p.colLabel(c);
      const short = lbl.length > 7 ? lbl.slice(0, 6) + "…" : lbl;
      const cls = "av-arctok" + (isSelf ? " is-self" : cell && cell.cat ? " is-hit" : "");
      labels.push(
        `<g class="${cls}" data-c="${c}" transform="translate(${cx},${arcH + 16})"><text text-anchor="middle">${esc(short)}</text></g>`,
      );
    }
    const wrap = h(
      "div",
      { class: "av-arcs" },
      h("div", { class: "av-arcs-head" }, `Attention arcs from query ${r} “${p.rowLabel(r)}” (click any token below to jump)`),
      h("div", {
        class: "av-svg",
        html: `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Token attention arcs">${parts.join("")}${labels.join("")}</svg>`,
      }),
    );
    wrap.querySelectorAll(".av-arctok").forEach((gEl) => {
      gEl.addEventListener("click", () => {
        const c = Number(gEl.getAttribute("data-c"));
        const tok = p.colTok ? p.colTok(c) : c;
        if (tok != null && tok >= 0 && tok < p.nr && onPickRow) onPickRow(tok);
      });
    });
    return wrap;
  }

  const registry = [];
  const AV = (window.AttentionViz = {
    register: (m) => registry.push(m),
    h: { mulberry32, gauss, dot, add, scale, norm, mean, softmax, matmul, transpose, pinv, elu1, meanOf, range, every, weightError },
    tokCols,
    tokRows,
    matrix,
    grid,
    CATS,
    TOPIC_NAMES,
    esc,
    fmt,
  });

  function docsUrl(path) {
    // Pages are built with directory URLs: docs/visualizer.md is served at <site>/visualizer/.
    const [page, anchor] = path.split("#");
    const base = page.replace(/\.md$/, "/");
    try {
      return new URL("../" + base, window.location.href).pathname + (anchor ? "#" + anchor : "");
    } catch (e) {
      return "../" + base + (anchor ? "#" + anchor : "");
    }
  }

  class App {
    constructor(root) {
      this.root = root;
      this.mods = registry;
      this.byId = Object.fromEntries(this.mods.map((m) => [m.id, m]));
      const fromUrl = new URLSearchParams(window.location.search).get("m");
      this.state = {
        id: this.byId[fromUrl] ? fromUrl : "mha",
        family: "all",
        tag: "all",
        q: "",
        seed: 1,
        customText: "",
        temp: 1.0,
        showArcs: true,
        mode: "explore", // "explore" | "compare" | "quiz"
        cmpA: "mha",
        cmpB: "diff_attn",
        cmpRow: 8,
        quiz: { score: 0, total: 0, streak: 0, current: null, options: [], picked: null },
      };
      this.params = {};
      this.focus = null;
      this.stage = {};
      this.timers = [];
      this.build();
    }

    P(m = this.mod()) {
      if (!this.params[m.id]) this.params[m.id] = Object.fromEntries(m.params.map((p) => [p.k, p.def]));
      return this.params[m.id];
    }
    mod() {
      return this.byId[this.state.id];
    }
    ctx() {
      if (
        !this._ctx ||
        this._ctx.seed !== this.state.seed ||
        this._ctx.customText !== this.state.customText ||
        this._ctx.temp !== this.state.temp
      ) {
        this._ctx = makeCtx(this.state.seed, this.state.customText, this.state.temp);
      }
      return this._ctx;
    }

    build() {
      this.root.innerHTML = "";
      this.root.classList.add("av");

      // Fun interactive playground bar: custom sentence, presets, temperature, and modes
      const sentenceInput = h("input", {
        type: "text",
        class: "av-prompt-input",
        value: this.state.customText,
        placeholder: "Type your own sentence to test live (e.g. 'the cat watched the cat near the river')…",
        "aria-label": "Custom input tokens",
        oninput: (e) => {
          this.state.customText = e.target.value;
          this._thumbs = {};
          this.renderActiveView();
        },
      });
      const presetBtns = [
        ["Story", ""],
        ["Code", PRESETS.code],
        ["Echo", PRESETS.echo],
        ["Recall", PRESETS.recall],
      ].map(([label, text]) =>
        h(
          "button",
          {
            type: "button",
            class: "av-chip av-preset",
            onclick: () => {
              this.state.customText = text;
              sentenceInput.value = text;
              this._thumbs = {};
              this.renderActiveView();
            },
          },
          label,
        ),
      );

      const tempOut = h("output", {}, "1.0×");
      const tempSlider = h("input", {
        type: "range",
        min: 0.2,
        max: 3.0,
        step: 0.1,
        value: this.state.temp,
        "aria-label": "Softmax temperature",
        oninput: (e) => {
          this.state.temp = parseFloat(e.target.value);
          tempOut.textContent = this.state.temp.toFixed(1) + "×";
          this.renderActiveView();
        },
      });

      const modeBtns = [
        ["explore", "🧭 Explore"],
        ["compare", "⚖️ Compare two"],
        ["quiz", "🎯 Quiz me!"],
      ].map(([k, label]) =>
        h(
          "button",
          {
            type: "button",
            class: "av-tab av-modebtn",
            "data-mode": k,
            "aria-selected": String(this.state.mode === k),
            onclick: () => this.setMode(k),
          },
          label,
        ),
      );
      const surpriseBtn = h(
        "button",
        {
          type: "button",
          class: "av-btn av-surprise",
          title: "Jump to a random attention mechanism",
          onclick: () => {
            const others = this.mods.filter((x) => x.id !== this.state.id);
            const pick = others[Math.floor(Math.random() * others.length)] || this.mods[0];
            this.setMode("explore");
            this.select(pick.id, true);
          },
        },
        "🎲 Surprise me",
      );
      this.modeBtns = modeBtns;

      const playground = h(
        "div",
        { class: "av-playground" },
        h(
          "div",
          { class: "av-playground-row" },
          h("div", { class: "av-modebar", role: "tablist" }, modeBtns),
          surpriseBtn,
          h("label", { class: "av-tempctl", title: "Lower τ = sharper focus; higher τ = flatter weights" }, "Temperature τ ", tempOut, tempSlider),
        ),
        h(
          "div",
          { class: "av-playground-row av-prompt-row" },
          h("span", { class: "av-prompt-label" }, "Your tokens:"),
          sentenceInput,
          h("div", { class: "av-presets" }, presetBtns),
        ),
      );

      // Explore toolbar + gallery
      const search = h("input", {
        type: "search",
        class: "av-search",
        placeholder: "Search: name, paper, feature…",
        "aria-label": "Search attention types",
        oninput: (e) => {
          this.state.q = e.target.value.toLowerCase();
          this.renderGallery();
        },
      });
      const famChips = h(
        "div",
        { class: "av-chips", role: "group", "aria-label": "Family" },
        [["all", "All"], ...FAMILIES].map(([k, label]) =>
          h("button", { type: "button", class: "av-chip", "data-k": k, onclick: () => this.setFilter("family", k) }, label),
        ),
      );
      const tagSel = h(
        "select",
        { class: "av-select", "aria-label": "Use case", onchange: (e) => this.setFilter("tag", e.target.value) },
        h("option", { value: "all" }, "Any use case"),
        TAGS.map(([k, label]) => h("option", { value: k }, label)),
      );
      this.famChips = famChips;
      this.gallery = h("div", { class: "av-gallery", role: "list" });
      this.count = h("span", { class: "av-count" });
      this.detail = h("section", { class: "av-detail", "aria-live": "polite" });
      this.exploreWrap = h("div", { class: "av-explorewrap" }, h("div", { class: "av-toolbar" }, search, tagSel, this.count), famChips, this.gallery, this.detail);
      this.compareWrap = h("section", { class: "av-compare-arena", hidden: true });
      this.quizWrap = h("section", { class: "av-quiz-arena", hidden: true });
      this.table = h("div", { class: "av-tablewrap" });
      this.root.append(
        playground,
        this.exploreWrap,
        this.compareWrap,
        this.quizWrap,
        h("details", { class: "av-compare" }, h("summary", {}, "Compare every attention type in one table"), this.table),
      );
      this.renderGallery();
      this.renderDetail();
      this.renderTable();
      window.addEventListener("resize", () => {
        clearTimeout(this._rz);
        this._rz = setTimeout(() => this.renderActiveView(), 120);
      });
    }

    setMode(mode) {
      this.state.mode = mode;
      this.stopTimers();
      this.modeBtns.forEach((b) => b.setAttribute("aria-selected", String(b.dataset.mode === mode)));
      this.exploreWrap.hidden = mode !== "explore";
      this.compareWrap.hidden = mode !== "compare";
      this.quizWrap.hidden = mode !== "quiz";
      if (mode === "quiz" && !this.state.quiz.current) this.nextQuiz();
      this.renderActiveView();
    }

    renderActiveView() {
      if (this.state.mode === "explore") this.renderStage();
      else if (this.state.mode === "compare") this.renderCompare();
      else if (this.state.mode === "quiz") this.renderQuiz();
    }

    setFilter(k, v) {
      this.state[k] = v;
      this.renderGallery();
    }

    visible(m) {
      const s = this.state;
      if (s.family !== "all" && m.family !== s.family) return false;
      if (s.tag !== "all" && !(m.tags || []).includes(s.tag)) return false;
      if (s.q) {
        const hay = [m.name, m.rust, m.paper, m.repo, m.summary, ...(m.features || []), ...(m.uses || [])].join(" ").toLowerCase();
        if (!s.q.split(/\s+/).every((w) => hay.includes(w))) return false;
      }
      return true;
    }

    thumb(m) {
      if (!this._thumbs) this._thumbs = {};
      if (this._thumbs[m.id] != null) return this._thumbs[m.id];
      let html = "";
      try {
        const P = Object.fromEntries(m.params.map((p) => [p.k, p.def]));
        const built = m.build(P, makeCtx(1), { focus: { p: 0, r: 0, c: 0 }, stage: m.thumbStage, thumb: true, initial: true });
        const fp = built.panels[built.focusPanel || 0];
        const p = fp && fp.kind === "grid" ? fp : built.panels.find((x) => x.kind === "grid") || null;
        if (p) html = renderGrid({ ...p, overlay: null }, null, 64, true).svg;
        else if (m.thumbSvg) html = m.thumbSvg;
      } catch (e) {
        console.error("attention-viz thumbnail", m.id, e);
      }
      this._thumbs[m.id] = html;
      return html;
    }

    renderGallery() {
      this.famChips.querySelectorAll(".av-chip").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.k === this.state.family)));
      this.gallery.innerHTML = "";
      let shown = 0;
      for (const m of this.mods) {
        if (!this.visible(m)) continue;
        shown++;
        const card = h(
          "button",
          {
            type: "button",
            role: "listitem",
            class: "av-card" + (m.id === this.state.id ? " is-active" : ""),
            "aria-current": m.id === this.state.id ? "true" : null,
            onclick: () => this.select(m.id, true),
          },
          h("span", { class: "av-thumb", html: this.thumb(m) }),
          h("span", { class: "av-cardtext" }, h("strong", {}, m.name), h("small", {}, m.cost || "")),
        );
        this.gallery.append(card);
      }
      this.count.textContent = `${shown} of ${this.mods.length} shown`;
      if (!shown) this.gallery.append(h("p", { class: "av-none" }, "Nothing matches these filters."));
    }

    select(id, scroll) {
      this.state.id = id;
      this.focus = null;
      this.stopTimers();
      try {
        const url = new URL(window.location.href);
        url.searchParams.set("m", id);
        window.history.replaceState(null, "", url);
      } catch (e) {
        /* file:// or sandboxed: ignore */
      }
      this.renderGallery();
      this.renderDetail();
      if (scroll) this.detail.scrollIntoView({ behavior: "smooth", block: "start" });
    }

    stopTimers() {
      this.timers.forEach((t) => clearInterval(t));
      this.timers = [];
      this.root.querySelectorAll(".av-play[aria-pressed='true']").forEach((b) => b.setAttribute("aria-pressed", "false"));
    }

    // ------------------------------------------------------------ detail

    renderDetail() {
      const m = this.mod();
      const P = this.P(m);
      const d = this.detail;
      d.innerHTML = "";
      const badge = (txt, kind) => h("span", { class: "av-badge" + (kind ? " av-badge--" + kind : "") }, txt);
      const causal = { yes: "Causal ✓", no: "No causal mode", approx: "Causal* (routing sees the future)" }[m.causal];
      const exact = { exact: "Exact softmax", approx: "Approximation", different: "Different attention function", restricted: "Exact on a restricted pattern" }[m.exact];
      d.append(
        h(
          "header",
          { class: "av-head" },
          h("div", {}, h("h2", { class: "av-title", id: "av-" + m.id }, m.name), h("code", { class: "av-rust" }, m.rust)),
          h(
            "div",
            { class: "av-badges" },
            badge(FAMILIES.find((f) => f[0] === m.family)[1]),
            badge(causal, m.causal === "yes" ? "ok" : null),
            badge(m.mask ? "Padding masks ✓" : "No masks", m.mask ? "ok" : null),
            badge(exact),
            m.cost ? badge(m.cost, "mono") : null,
          ),
        ),
        h("p", { class: "av-summary", html: m.summary }),
      );

      // controls
      const controls = h("div", { class: "av-controls" });
      m.params.forEach((p) => controls.append(this.control(m, P, p)));
      controls.append(
        h("button", { type: "button", class: "av-btn", onclick: () => { this.state.seed++; this.renderStage(); }, title: "Draw new random token vectors and weights" }, "↻ New random input"),
        h(
          "button",
          {
            type: "button",
            class: "av-btn",
            "aria-pressed": String(this.state.showArcs),
            title: "Toggle curved attention arcs between tokens",
            onclick: (e) => {
              this.state.showArcs = !this.state.showArcs;
              e.target.setAttribute("aria-pressed", String(this.state.showArcs));
              this.renderStage();
            },
          },
          "🌈 Token arcs",
        ),
      );
      if (m.stages) {
        const cur = this.stage[m.id] || m.stages[0][0];
        this.stage[m.id] = cur;
        controls.prepend(
          h(
            "div",
            { class: "av-tabs", role: "tablist" },
            m.stages.map(([k, label]) =>
              h(
                "button",
                {
                  type: "button",
                  role: "tab",
                  class: "av-tab",
                  "aria-selected": String(k === cur),
                  onclick: (e) => {
                    this.stage[m.id] = k;
                    this.focus = null;
                    e.target.parentNode.querySelectorAll(".av-tab").forEach((b) => b.setAttribute("aria-selected", String(b === e.target)));
                    this.renderStage();
                  },
                },
                label,
              ),
            ),
          ),
        );
      }

      this.stageEl = h("div", { class: "av-stage" });
      const left = h("div", { class: "av-left" }, controls, this.stageEl);
      const right = h("aside", { class: "av-right" });
      d.append(h("div", { class: "av-main" }, left, right));
      this.right = right;
      this.renderStage();
      this.renderSide();

      // info cards
      const list = (title, items, cls) =>
        items && items.length
          ? h("div", { class: "av-info " + (cls || "") }, h("h3", {}, title), h("ul", {}, items.map((x) => h("li", { html: x }))))
          : null;
      const links = h(
        "p",
        { class: "av-links" },
        h("a", { href: docsUrl(m.docs) }, "Module docs and options →"),
        m.paper ? h("span", {}, " · Paper: " + m.paper) : null,
        m.repo ? h("span", {}, " · Ported from ", h("code", {}, m.repo)) : null,
      );
      d.append(
        h(
          "div",
          { class: "av-infos" },
          list("Commonly used for", m.uses, "av-info--uses"),
          list("Special features", m.features, "av-info--features"),
          list("Watch out for", m.caveats, "av-info--caveats"),
        ),
        m.rustCode ? h("div", { class: "av-code" }, h("h3", {}, "In Rust"), h("pre", {}, h("code", {}, m.rustCode))) : null,
        links,
      );
    }

    control(m, P, p) {
      const onChange = (v) => {
        P[p.k] = v;
        if (m.fix) m.fix(P);
        this.focus = null;
        this.stopTimers();
        this.renderDetail();
      };
      const id = `av-${m.id}-${p.k}`;
      if (p.type === "bool") {
        return h(
          "label",
          { class: "av-ctl av-ctl--bool", title: p.help || null },
          h("input", { type: "checkbox", id, checked: P[p.k] ? true : null, onchange: (e) => onChange(e.target.checked) }),
          h("span", {}, p.label),
        );
      }
      if (p.type === "select") {
        return h(
          "label",
          { class: "av-ctl", title: p.help || null },
          h("span", {}, p.label),
          h(
            "select",
            { id, class: "av-select", onchange: (e) => onChange(e.target.value) },
            p.options.map(([v, label]) => h("option", { value: v, selected: v === P[p.k] ? true : null }, label)),
          ),
        );
      }
      const values = typeof p.values === "function" ? p.values(P) : p.values;
      let idx = values.indexOf(P[p.k]);
      if (idx < 0) {
        idx = 0;
        P[p.k] = values[0];
      }
      const out = h("output", { for: id }, String(P[p.k]));
      return h(
        "label",
        { class: "av-ctl", title: p.help || null },
        h("span", {}, p.label, " ", out),
        h("input", {
          type: "range",
          id,
          min: 0,
          max: values.length - 1,
          step: 1,
          value: idx,
          oninput: (e) => {
            out.textContent = String(values[+e.target.value]);
          },
          onchange: (e) => onChange(values[+e.target.value]),
        }),
      );
    }

    built(m, P) {
      const S = { focus: this.focus || { p: 0, r: 0, c: 0 }, stage: this.stage[m.id], anim: this.anim, app: this, initial: !this.focus };
      let b = m.build(P, this.ctx(), S);
      if (!this.focus) {
        const p0 = b.panels[b.focusPanel || 0];
        this.focus =
          b.defaultFocus ||
          (p0 && p0.kind === "grid"
            ? { p: b.focusPanel || 0, r: Math.min(p0.nr - 1, Math.floor(p0.nr * 0.6)), c: Math.floor(p0.nc / 2) }
            : { p: 0, r: 0, c: 0 });
        b = m.build(P, this.ctx(), { ...S, focus: this.focus, initial: false });
      }
      return b;
    }

    renderStage() {
      const m = this.mod();
      const P = this.P(m);
      const el = this.stageEl;
      if (!el) return;
      let b;
      try {
        b = this.built(m, P);
      } catch (e) {
        console.error("attention-viz", m.id, e);
        el.innerHTML = `<p class="av-error">This view failed to render: ${esc(e.message)}</p>`;
        return;
      }
      el.innerHTML = "";
      if (b.note) el.append(h("p", { class: "av-note", html: b.note }));
      const wrap = h("div", { class: "av-panels" });
      const avail = Math.max(240, (el.clientWidth || this.root.clientWidth || 640) - 4);
      const gridCount = b.panels.length;
      const perPanel = gridCount > 1 && avail > 640 && !b.stack ? Math.floor(avail / Math.min(gridCount, 3)) - 18 : avail;
      const cats = new Set();
      b.panels.forEach((p, pi) => {
        const box = h("figure", { class: "av-panel" });
        if (p.title) box.append(h("figcaption", { html: p.title + (p.sub ? `<small>${p.sub}</small>` : "") }));
        if (p.kind === "grid") {
          p.cells.forEach((row) => row.forEach((x) => x && x.cat && cats.add(x.cat)));
          const focus = this.focus && this.focus.p === pi ? this.focus : p.mirrorFocus ? { ...this.focus } : null;
          const { svg, g } = renderGrid(p, focus, p.width || perPanel);
          const holder = h("div", { class: "av-svg", tabindex: p.hover === "none" ? null : 0, html: svg, "aria-label": p.title ? p.title.replace(/<[^>]+>/g, "") : "attention pattern" });
          if (p.hover !== "none") this.attachHover(holder, p, g, pi);
          box.append(holder);
        } else if (p.kind === "custom") {
          (p.cats || []).forEach((c) => cats.add(c));
          box.append(p.render(this, perPanel));
        }
        wrap.append(box);
      });
      el.append(wrap);

      // legend
      const legend = h("ul", { class: "av-legend", "aria-label": "Legend" });
      Object.keys(CATS).forEach((k) => {
        if (!cats.has(k)) return;
        const label = (b.legend && b.legend[k]) || (m.legend && m.legend[k]) || CATS[k].label;
        legend.append(h("li", {}, h("span", { class: "av-swatch c-" + k }), label));
      });
      if (b.panels.some((p) => p.kind === "grid"))
        legend.append(h("li", {}, h("span", { class: "av-swatch av-empty" }), (b.legend && b.legend.empty) || (m.legend && m.legend.empty) || "Not attended (masked or out of pattern)"));
      el.append(legend);
      if (b.panels.some((p) => p.kind === "grid" && p.cells.some((r) => r.some((x) => x && x.w != null))))
        el.append(h("p", { class: "av-hint" }, "Darker = larger weight. Weights come from toy token vectors; press ↻ for new ones. Hover or tap a row or cell, or focus the grid and use the arrow keys."));

      // token strip + arcs + readout
      const fp = b.panels[this.focus.p];
      if (fp && fp.kind === "grid" && fp.strip && fp.hover === "row") {
        el.append(this.strip(fp, this.focus.r));
        if (this.state.showArcs) {
          const arcs = renderArcs(fp, this.focus.r, (newR) => {
            this.focus = { ...this.focus, r: newR };
            this.renderStage();
          });
          if (arcs) el.append(arcs);
        }
      }
      const ro = b.readout != null ? b.readout : fp && fp.kind === "grid" ? this.readout(fp, this.focus) : "";
      if (ro) el.append(h("div", { class: "av-readout", html: ro }));

      // animation
      const anim = m.anim === false ? null : m.anim || { label: "▶ Sweep queries", frames: () => (fp && fp.kind === "grid" ? fp.nr : 0) };
      if (anim && fp && fp.kind === "grid") {
        const btn = h(
          "button",
          {
            type: "button",
            class: "av-btn av-play",
            "aria-pressed": String(this.timers.length > 0),
            onclick: () => {
              if (this.timers.length) {
                this.stopTimers();
                this.anim = null;
                this.renderStage();
                return;
              }
              const frames = anim.frames(P, fp);
              let k = 0;
              const tick = () => {
                if (k >= frames) {
                  this.stopTimers();
                  this.anim = null;
                  this.renderStage();
                  return;
                }
                if (anim.apply) anim.apply(this, k, P);
                else this.focus = { ...this.focus, p: this.focus.p, r: k };
                this.anim = { k };
                k++;
                this.renderStage();
              };
              this.timers.push(setInterval(tick, anim.ms || 420));
              tick();
            },
          },
          this.timers.length ? "■ Stop" : anim.label,
        );
        el.append(h("div", { class: "av-animrow" }, btn, anim.help ? h("span", { class: "av-hint" }, anim.help) : null));
      }
      if (b.after) el.append(b.after);
    }

    attachHover(holder, p, g, pi) {
      const pick = (ev) => {
        const svg = holder.querySelector("svg");
        const rect = svg.getBoundingClientRect();
        const sx = g.w / rect.width;
        const x = (ev.clientX - rect.left) * sx - g.lw;
        const y = (ev.clientY - rect.top) * sx - g.top;
        const c = Math.floor(x / g.cs);
        const r = Math.floor(y / g.cs);
        if (r < 0 || c < 0 || r >= p.nr || c >= p.nc) return;
        if (p.canFocus && !p.canFocus(r, c)) return;
        const f = this.focus || {};
        if (f.p === pi && f.r === r && f.c === c) return;
        if (this.timers.length) return;
        this.focus = { p: pi, r, c };
        this.renderStage();
        const again = this.stageEl.querySelectorAll(".av-svg")[this.gridIndex(pi)];
        if (again && document.activeElement === holder) again.focus();
      };
      holder.addEventListener("mousemove", pick);
      holder.addEventListener("click", pick);
      holder.addEventListener("keydown", (ev) => {
        const d = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[ev.key];
        if (!d) return;
        ev.preventDefault();
        const f = this.focus && this.focus.p === pi ? this.focus : { p: pi, r: 0, c: 0 };
        const r = Math.max(0, Math.min(p.nr - 1, f.r + d[0]));
        const c = Math.max(0, Math.min(p.nc - 1, f.c + d[1]));
        this.focus = { p: pi, r, c };
        this.renderStage();
        const again = this.stageEl.querySelectorAll(".av-svg")[this.gridIndex(pi)];
        if (again) again.focus();
      });
    }

    gridIndex(pi) {
      // index of panel pi among focusable grid holders
      const m = this.mod();
      const b = this.built(m, this.P(m));
      let k = 0;
      for (let i = 0; i < pi; i++) if (b.panels[i].kind === "grid" && b.panels[i].hover !== "none") k++;
      return k;
    }

    strip(p, r) {
      const box = h("div", { class: "av-strip", "aria-label": "What the highlighted query reads" });
      const rowName = p.rowLabel ? p.rowLabel(r) : r;
      box.append(h("span", { class: "av-strip-q" }, `${p.rowName} “${rowName}” reads:`));
      const row = p.cells[r];
      const max = Math.max(1e-9, ...row.map((x) => (x && x.w > 0 ? x.w : 0)));
      for (let c = 0; c < p.nc; c++) {
        const cell = row[c];
        const isSelf = p.rowTok && p.colTok && p.colTok(c) != null && p.colTok(c) === p.rowTok(r);
        const style = cell && cell.cat ? `--op:${(cell.w == null ? 0.9 : 0.22 + 0.78 * Math.min(1, Math.max(0, cell.w) / max)).toFixed(2)}` : "";
        box.append(
          h(
            "span",
            {
              class: "av-tok" + (cell && cell.cat ? " is-on c-" + cell.cat : "") + (isSelf ? " is-self" : ""),
              style,
              title: cell && cell.cat ? `${CATS[cell.cat] ? CATS[cell.cat].label.split(":")[0] : cell.cat}${cell.w != null ? ", weight " + fmt(cell.w, 3) : ""}` : "not attended",
            },
            p.colLabel(c),
          ),
        );
      }
      return box;
    }

    readout(p, f) {
      if (p.hover === "row") {
        const row = p.cells[f.r] || [];
        const counts = {};
        let top = null;
        row.forEach((x, c) => {
          if (!x || !x.cat) return;
          counts[x.cat] = (counts[x.cat] || 0) + 1;
          if (x.w != null && (!top || x.w > top.w)) top = { w: x.w, c };
        });
        const total = Object.values(counts).reduce((a, b) => a + b, 0);
        const parts = Object.entries(counts).map(([k, v]) => `<b>${v}</b> ${esc((CATS[k] ? CATS[k].label : k).split(":")[0].toLowerCase())}`);
        const name = p.rowLabel ? `“${esc(p.rowLabel(f.r))}”` : f.r;
        let s = `<b>${esc(p.rowName)} ${f.r}</b> ${name} reads <b>${total}</b> of ${p.nc} ${esc(p.colName)} columns`;
        if (parts.length) s += `: ${parts.join(", ")}`;
        if (top) s += `. Largest weight: ${esc(p.colName)} ${top.c} “${esc(p.colLabel(top.c))}” (${fmt(top.w, 3)})`;
        const H = rowEntropy(row);
        const sp = gridSparsity(p);
        if (H != null || sp) {
          const bits = H != null ? `Row entropy: <b>${H.toFixed(2)} bits</b>` : "";
          const spTxt = sp ? `Matrix sparsity: <b>${sp.pct}%</b> (${sp.active}/${sp.total} active cells)` : "";
          s += `<br><span class="av-tip">${[bits, spTxt].filter(Boolean).join(" · ")}</span>`;
        }
        const cell = row[f.c];
        if (cell && cell.tip) s += `<br><span class="av-tip">${cell.tip}</span>`;
        return s + ".";
      }
      const cell = p.cells[f.r] && p.cells[f.r][f.c];
      if (p.describe) return p.describe(f.r, f.c);
      return cell && cell.tip ? cell.tip : "";
    }

    // ------------------------------------------------------------ side column

    renderSide() {
      const m = this.mod();
      const P = this.P(m);
      const r = this.right;
      r.innerHTML = "";
      const io = m.io(P);
      const shapeList = (title, items) =>
        h(
          "div",
          { class: "av-io" },
          h("h3", {}, title),
          h(
            "ul",
            {},
            items.map(([name, shape, note]) =>
              h("li", {}, h("code", { class: "av-name" }, name), h("code", { class: "av-shape" }, shape), note ? h("small", { html: note }) : null),
            ),
          ),
        );
      r.append(shapeList("Inputs", io.in), shapeList("Outputs", io.out));
      if (io.legend) r.append(h("p", { class: "av-hint", html: io.legend }));

      // how it works: a step list with a play button
      const steps = m.flow(P);
      const ol = h("ol", { class: "av-flow" });
      const desc = h("p", { class: "av-flowdesc" });
      steps.forEach((s, i) =>
        ol.append(
          h(
            "li",
            {
              tabindex: 0,
              onmouseenter: () => this.flowStep(ol, desc, steps, i),
              onfocus: () => this.flowStep(ol, desc, steps, i),
              onclick: () => this.flowStep(ol, desc, steps, i),
            },
            h("span", { class: "av-op", html: s.op }),
            s.shape ? h("code", { class: "av-shape" }, s.shape) : null,
          ),
        ),
      );
      const play = h(
        "button",
        {
          type: "button",
          class: "av-btn av-play",
          "aria-pressed": "false",
          onclick: () => {
            if (this.flowTimer) {
              clearInterval(this.flowTimer);
              this.flowTimer = null;
              play.textContent = "▶ Play the steps";
              return;
            }
            let i = 0;
            play.textContent = "■ Stop";
            const tick = () => {
              if (i >= steps.length) {
                clearInterval(this.flowTimer);
                this.flowTimer = null;
                play.textContent = "▶ Play the steps";
                return;
              }
              this.flowStep(ol, desc, steps, i++);
            };
            tick();
            this.flowTimer = setInterval(tick, 1800);
          },
        },
        "▶ Play the steps",
      );
      r.append(h("div", { class: "av-how" }, h("h3", {}, "How it works, step by step"), play, ol, desc));
      this.flowStep(ol, desc, steps, 0);

      if (m.costFn) r.append(this.costChart(m, P));
    }

    flowStep(ol, desc, steps, i) {
      ol.querySelectorAll("li").forEach((li, k) => li.classList.toggle("is-on", k === i));
      desc.innerHTML = `<b>Step ${i + 1}.</b> ${steps[i].note || steps[i].op}`;
    }

    costChart(m, P) {
      const W = 300;
      const H = 170;
      const pad = { l: 40, r: 10, t: 12, b: 28 };
      const ns = [];
      for (let e = 8; e <= 17; e += 0.25) ns.push(Math.round(2 ** e));
      const full = (n) => n * n;
      const series = ns.map((n) => ({ n, y: m.costFn(n, P), f: full(n) }));
      const ys = series.flatMap((s) => [s.y, s.f]).filter((x) => x > 0);
      const y0 = Math.floor(Math.log10(Math.min(...ys)));
      const y1 = Math.ceil(Math.log10(Math.max(...ys)));
      const X = (n) => pad.l + ((Math.log2(n) - 8) / 9) * (W - pad.l - pad.r);
      const Y = (v) => pad.t + (1 - (Math.log10(Math.max(v, 1)) - y0) / (y1 - y0)) * (H - pad.t - pad.b);
      const path = (k) => series.map((s, i) => `${i ? "L" : "M"}${X(s.n).toFixed(1)},${Y(s[k]).toFixed(1)}`).join("");
      const parts = [];
      for (let e = y0; e <= y1; e += Math.max(1, Math.round((y1 - y0) / 4))) {
        parts.push(`<line class="av-grid" x1="${pad.l}" x2="${W - pad.r}" y1="${Y(10 ** e)}" y2="${Y(10 ** e)}"/>`);
        parts.push(`<text class="av-axis" x="${pad.l - 4}" y="${Y(10 ** e) + 3}" text-anchor="end">1e${e}</text>`);
      }
      [256, 1024, 4096, 16384, 131072].forEach((n) => {
        parts.push(`<text class="av-axis" x="${X(n)}" y="${H - 10}" text-anchor="middle">${fmtBig(n)}</text>`);
      });
      parts.push(`<text class="av-axis" x="${(W + pad.l) / 2}" y="${H}" text-anchor="middle">sequence length n (log scale)</text>`);
      parts.push(`<path class="av-ref" d="${path("f")}"/>`);
      parts.push(`<path class="av-line" d="${path("y")}"/>`);
      const last = series[series.length - 1];
      const yf = Y(last.f);
      const yl = Y(last.y);
      const sameAsFull = Math.abs(last.y - last.f) / last.f < 0.05;
      parts.push(`<text class="av-axis" x="${X(last.n) - 2}" y="${yf - 5}" text-anchor="end">exact n²${sameAsFull ? " = this module" : ""}</text>`);
      if (!sameAsFull) {
        // below its own line, and never on top of the reference label
        const y = Math.min(H - pad.b - 2, Math.max(yl + 12, yf + 14));
        parts.push(`<text class="av-linelabel" x="${X(last.n) - 2}" y="${y}" text-anchor="end">${esc(m.name.length > 18 ? "this module" : m.name)}</text>`);
      }
      parts.push(`<g class="av-cross" style="display:none"><line class="av-crossline" y1="${pad.t}" y2="${H - pad.b}"/><circle class="av-dot" r="4"/><circle class="av-dot av-dot--ref" r="4"/></g>`);
      const svg = h("div", { class: "av-chart", html: `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Cost against sequence length">${parts.join("")}</svg>` });
      const tip = h("div", { class: "av-charttip" }, "Hover the chart");
      const s = svg.querySelector("svg");
      s.addEventListener("mousemove", (ev) => {
        const rect = s.getBoundingClientRect();
        const x = ((ev.clientX - rect.left) / rect.width) * W;
        let best = series[0];
        series.forEach((p) => {
          if (Math.abs(X(p.n) - x) < Math.abs(X(best.n) - x)) best = p;
        });
        const g = s.querySelector(".av-cross");
        g.style.display = "";
        g.querySelector("line").setAttribute("x1", X(best.n));
        g.querySelector("line").setAttribute("x2", X(best.n));
        const [d1, d2] = g.querySelectorAll("circle");
        d1.setAttribute("cx", X(best.n));
        d1.setAttribute("cy", Y(best.y));
        d2.setAttribute("cx", X(best.n));
        d2.setAttribute("cy", Y(best.f));
        tip.innerHTML = `n = <b>${fmtBig(best.n)}</b>: ${esc(m.name)} ≈ <b>${fmtBig(best.y)}</b> vs exact <b>${fmtBig(best.f)}</b> (${best.y < best.f ? (best.f / best.y).toFixed(1) + "× less" : (best.y / best.f).toFixed(1) + "× more"} work)`;
      });
      s.addEventListener("mouseleave", () => {
        s.querySelector(".av-cross").style.display = "none";
      });
      return h(
        "div",
        { class: "av-cost" },
        h("h3", {}, "How the cost grows"),
        h("p", { class: "av-hint", html: (m.costNote || "") + " Units: query-key interactions per head (one dot product of size dim_head)." }),
        svg,
        tip,
      );
    }

    // ------------------------------------------------------------ side-by-side compare mode

    renderCompare() {
      const wrap = this.compareWrap;
      wrap.innerHTML = "";
      const seqMods = this.mods.filter((m) => m.input === "sequence" || m.id === "flex" || m.id === "varlen" || m.id === "mla");
      if (!this.byId[this.state.cmpA]) this.state.cmpA = seqMods[0].id;
      if (!this.byId[this.state.cmpB]) this.state.cmpB = seqMods[1] ? seqMods[1].id : seqMods[0].id;

      const sel = (key) =>
        h(
          "select",
          {
            class: "av-select",
            onchange: (e) => {
              this.state[key] = e.target.value;
              this.renderCompare();
            },
          },
          seqMods.map((m) => h("option", { value: m.id, selected: m.id === this.state[key] ? true : null }, `${m.name} (${m.cost || ""})`)),
        );

      const quick = h(
        "div",
        { class: "av-chips" },
        COMPARE_PRESETS.filter(([, a, b]) => this.byId[a] && this.byId[b]).map(([label, a, b]) =>
          h(
            "button",
            {
              type: "button",
              class: "av-chip",
              "aria-pressed": String(this.state.cmpA === a && this.state.cmpB === b),
              onclick: () => {
                this.state.cmpA = a;
                this.state.cmpB = b;
                this.renderCompare();
              },
            },
            label,
          ),
        ),
      );

      const mA = this.byId[this.state.cmpA];
      const mB = this.byId[this.state.cmpB];
      const ctx = this.ctx();
      const buildOne = (m) => {
        const P = Object.fromEntries(m.params.map((p) => [p.k, p.def]));
        if ("n" in P) P.n = 16;
        if ("causal" in P) P.causal = true;
        const b = m.build(P, ctx, { focus: { p: 0, r: this.state.cmpRow, c: 0 }, initial: false });
        const fp = b.panels[b.focusPanel || 0];
        const p = fp && fp.kind === "grid" ? fp : b.panels.find((x) => x.kind === "grid");
        return { m, P, b, p };
      };
      const A1 = buildOne(mA);
      const B1 = buildOne(mB);
      const maxRow = Math.min(A1.p ? A1.p.nr - 1 : 0, B1.p ? B1.p.nr - 1 : 0);
      this.state.cmpRow = Math.max(0, Math.min(this.state.cmpRow, maxRow));

      const avail = Math.max(260, Math.floor(((this.root.clientWidth || 720) - 48) / 2));
      const colCard = (item, sideLabel) => {
        const p = item.p;
        const sp = gridSparsity(p);
        const { svg, g } = p ? renderGrid(p, { r: this.state.cmpRow, c: 0 }, avail) : { svg: "<p>No grid view</p>", g: null };
        const holder = h("div", { class: "av-svg", html: svg });
        if (p && g) {
          holder.addEventListener("mousemove", (ev) => {
            const rect = holder.querySelector("svg").getBoundingClientRect();
            const r = Math.floor(((ev.clientY - rect.top) * (g.w / rect.width) - g.top) / g.cs);
            if (r >= 0 && r < p.nr && r !== this.state.cmpRow) {
              this.state.cmpRow = r;
              this.renderCompare();
            }
          });
        }
        return h(
          "div",
          { class: "av-cmp-card" },
          h(
            "div",
            { class: "av-cmp-head" },
            h("strong", {}, `${sideLabel}: ${item.m.name}`),
            h("code", { class: "av-badge av-badge--mono" }, item.m.cost || "—"),
            sp ? h("span", { class: "av-badge" }, `${sp.pct}% sparse`) : null,
          ),
          holder,
          p && p.strip ? this.strip(p, Math.min(this.state.cmpRow, p.nr - 1)) : null,
          h("p", { class: "av-hint", html: item.m.summary }),
        );
      };

      const metrics = [];
      if (A1.p && B1.p && A1.p.nr === B1.p.nr && A1.p.nc === B1.p.nc) {
        metrics.push(`Mean |weight diff|: <b>${fmt(weightError(A1.p.cells, B1.p.cells), 4)}</b>`);
      }
      if (mA.costFn && mB.costFn) {
        const cA = mA.costFn(16384, A1.P);
        const cB = mB.costFn(16384, B1.P);
        if (cA > 0 && cB > 0) {
          const ratio = cA > cB ? `${(cA / cB).toFixed(1)}× less work in ${esc(mB.name)}` : `${(cB / cA).toFixed(1)}× less work in ${esc(mA.name)}`;
          metrics.push(`At n = 16k: <b>${ratio}</b>`);
        }
      }

      wrap.append(
        h("h3", {}, "Side-by-side attention comparison"),
        quick,
        h(
          "div",
          { class: "av-toolbar" },
          h("span", {}, "Left:"),
          sel("cmpA"),
          h("span", {}, "Right:"),
          sel("cmpB"),
          h("button", { type: "button", class: "av-btn", onclick: () => { this.state.seed++; this.renderCompare(); } }, "↻ New input"),
        ),
        metrics.length ? h("div", { class: "av-readout", html: metrics.join(" · ") + " · Hover either grid to sync rows." }) : null,
        h("div", { class: "av-cmp-grid" }, colCard(A1, "A"), colCard(B1, "B")),
      );
    }

    // ------------------------------------------------------------ guess-the-attention quiz mode

    quizPool() {
      const preferred = [
        "mha", "local", "linformer", "nystrom", "linear", "performer", "memory_compressed",
        "long_short", "h_transformer", "flash", "sinkhorn", "routing", "reformer", "nsa",
        "infini", "block_recurrent", "perceiver", "axial", "diff_attn", "gated_delta",
        "mmdit", "flex", "paged", "varlen", "mla",
      ];
      return preferred.map((id) => this.byId[id]).filter(Boolean);
    }

    nextQuiz() {
      const pool = this.quizPool();
      const prev = this.state.quiz.current;
      const choices = pool.filter((m) => m.id !== prev);
      const target = choices[Math.floor(Math.random() * choices.length)] || pool[0];
      const distractors = pool.filter((m) => m.id !== target.id).sort(() => Math.random() - 0.5).slice(0, 3);
      const options = [target, ...distractors].sort(() => Math.random() - 0.5);
      this.state.quiz.current = target.id;
      this.state.quiz.options = options.map((m) => m.id);
      this.state.quiz.picked = null;
      this.state.seed++;
    }

    renderQuiz() {
      const wrap = this.quizWrap;
      wrap.innerHTML = "";
      const q = this.state.quiz;
      if (!q.current) this.nextQuiz();
      const target = this.byId[q.current];
      const P = Object.fromEntries(target.params.map((p) => [p.k, p.def]));
      const b = target.build(P, this.ctx(), { focus: { p: 0, r: 6, c: 3 }, initial: false });
      const fp = b.panels[b.focusPanel || 0];
      const p = fp && fp.kind === "grid" ? fp : b.panels.find((x) => x.kind === "grid");
      const visual = p
        ? h("div", { class: "av-svg", html: renderGrid(p, { r: Math.min(6, p.nr - 1), c: 0 }, 420).svg })
        : fp && fp.kind === "custom"
          ? fp.render(this, 420)
          : h("p", {}, "(Visual unavailable)");

      const answered = q.picked != null;
      const correct = q.picked === target.id;

      const optBtns = q.options.map((oid) => {
        const om = this.byId[oid];
        let cls = "av-btn av-quiz-opt";
        if (answered) {
          if (oid === target.id) cls += " is-correct";
          else if (oid === q.picked) cls += " is-wrong";
        }
        return h(
          "button",
          {
            type: "button",
            class: cls,
            disabled: answered ? true : null,
            onclick: () => {
              if (q.picked != null) return;
              q.picked = oid;
              q.total++;
              if (oid === target.id) {
                q.score++;
                q.streak++;
              } else {
                q.streak = 0;
              }
              this.renderQuiz();
            },
          },
          h("strong", {}, om.name),
          h("small", {}, om.cost || ""),
        );
      });

      wrap.append(
        h(
          "div",
          { class: "av-quiz-head" },
          h("h3", {}, "🎯 Guess the attention mechanism!"),
          h(
            "div",
            { class: "av-badges" },
            h("span", { class: "av-badge av-badge--ok" }, `Score: ${q.score} / ${q.total}`),
            h("span", { class: "av-badge" }, q.streak >= 2 ? `🔥 Streak: ${q.streak}` : `Streak: ${q.streak}`),
          ),
        ),
        h(
          "p",
          { class: "av-hint" },
          `Clues: family = ${FAMILIES.find((f) => f[0] === target.family)[1]} · complexity = ${target.cost || "—"} · causal = ${target.causal}`,
        ),
        h("div", { class: "av-quiz-stage" }, visual, h("div", { class: "av-quiz-opts" }, optBtns)),
        answered
          ? h(
              "div",
              { class: "av-readout" },
              h("div", {
                html:
                  (correct ? "<b>✅ Spot on!</b> " : `<b>❌ Almost!</b> It was <b>${esc(target.name)}</b>. `) +
                  target.summary,
              }),
              h(
                "div",
                { class: "av-animrow" },
                h("button", { type: "button", class: "av-btn", onclick: () => { this.nextQuiz(); this.renderQuiz(); } }, "Next mystery →"),
                h(
                  "button",
                  {
                    type: "button",
                    class: "av-btn",
                    onclick: () => {
                      this.setMode("explore");
                      this.select(target.id, true);
                    },
                  },
                  `Explore ${target.name} →`,
                ),
              ),
            )
          : null,
      );
    }

    // ------------------------------------------------------------ table

    renderTable() {
      const rows = this.mods.map((m) =>
        h(
          "tr",
          {},
          h("td", {}, h("a", { href: "?m=" + m.id, onclick: (e) => { e.preventDefault(); this.select(m.id, true); } }, m.name)),
          h("td", {}, FAMILIES.find((f) => f[0] === m.family)[1]),
          h("td", {}, h("code", {}, m.cost || "—")),
          h("td", {}, { yes: "✓", no: "—", approx: "✓*" }[m.causal]),
          h("td", {}, m.mask ? "✓" : "—"),
          h("td", {}, { exact: "exact", approx: "approximate", different: "different function", restricted: "exact, restricted" }[m.exact]),
          h("td", {}, m.input),
          h("td", { html: (m.uses || [])[0] || "" }),
        ),
      );
      this.table.append(
        h(
          "table",
          { class: "av-table" },
          h("thead", {}, h("tr", {}, ["Module", "Family", "Cost", "Causal", "Masks", "Result", "Input", "Typical use"].map((t) => h("th", {}, t)))),
          h("tbody", {}, rows),
        ),
        h("p", { class: "av-hint" }, "✓* — causal inside clusters or chunks, but the routing step sees the whole sequence."),
      );
    }
  }

  function boot() {
    const root = document.getElementById("attention-viz");
    if (!root || root.dataset.ready) return;
    root.dataset.ready = "1";
    try {
      AV.app = new App(root);
    } catch (e) {
      console.error("attention-viz", e);
      root.innerHTML = `<p class="av-error">The visualization failed to load: ${esc(e.message)}</p>`;
    }
  }
  AV.boot = boot;
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else setTimeout(boot, 0);
  // Material's instant navigation (if it is ever enabled) swaps pages without a reload.
  if (window.document$ && typeof window.document$.subscribe === "function") window.document$.subscribe(() => setTimeout(boot, 0));
})();
