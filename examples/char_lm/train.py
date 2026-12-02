"""Train a small character-level language model in PyTorch and export it for Rust.

The attention layers are lucidrains modules built by `attention_rs_bridge.SelfAttention`; the rest
(embeddings, LayerNorms, feed-forward, output head) is plain PyTorch. `examples/char_lm/main.rs`
builds the same model with candle from the exported bundle and serves it.

    parity/.venv/bin/python examples/char_lm/train.py                      # mha, a few minutes on a laptop CPU
    parity/.venv/bin/python examples/char_lm/train.py --attention local_mha --steps 500
    cargo run --release --example char_lm -- check char_lm.safetensors

The training text is this repository's own documentation (README.md and docs/).
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
try:
    import attention_rs_bridge as bridge
except ImportError:  # not pip-installed: use the copy in this repository
    import sys

    sys.path.insert(0, str(ROOT / "python"))
    import attention_rs_bridge as bridge


def attention_config(kind, dim, heads, max_len):
    """Causal attention layer configs (the keys are the bridge's config keys, see docs/bridge.md)."""
    base = dict(dim=dim, heads=heads, dim_head=dim // heads, causal=True)
    presets = {
        "mha": dict(module="mha", rotary_dim=(dim // heads) // 2),
        "local_mha": dict(module="local_mha", window_size=32, exact_windowsize=True),
        "linear": dict(module="linear"),
        "performer": dict(module="performer", nb_features=64),
        "flash": dict(module="flash", group_size=32, query_key_dim=64, norm="layer", shift_tokens=False,
                      laplace=False, reduce_group=True, rotary_dim=32),
    }
    if kind not in presets:
        raise SystemExit(f"--attention must be one of {sorted(presets)}")
    return {**base, **presets[kind]}


class Block(nn.Module):
    def __init__(self, dim, attention):
        super().__init__()
        self.residual_attn = attention["module"] not in ("flash", "gau")  # FLASH adds its input itself
        self.norm1 = nn.LayerNorm(dim)
        self.attn = bridge.SelfAttention(attention)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        if self.residual_attn:
            x = x + self.attn(self.norm1(x))
        else:
            x = self.attn(self.norm1(x))
        return x + self.ff(self.norm2(x))


class CharLM(nn.Module):
    def __init__(self, vocab, dim, depth, max_len, attention):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, dim)
        self.pos_emb = nn.Embedding(max_len, dim)
        self.blocks = nn.ModuleList([Block(dim, attention) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab)

    def forward(self, ids):
        pos = torch.arange(ids.shape[1], device=ids.device)
        x = self.tok_emb(ids) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


@torch.no_grad()
def generate(model, ids, tokens, max_len, temperature, generator):
    """Sample `tokens` characters. No KV cache: each step reruns the last `max_len` characters,
    exactly as the Rust example does, so the two can be timed against each other."""
    model.eval()
    ids = ids.clone()
    for _ in range(tokens):
        logits = model(ids[:, -max_len:])[:, -1] / temperature
        nxt = torch.multinomial(F.softmax(logits, dim=-1), 1, generator=generator)
        ids = torch.cat([ids, nxt], dim=1)
    return ids


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--attention", default="mha")
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--steps", type=int, default=750)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--out", default="char_lm.safetensors")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed)

    files = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
    text = "\n\n".join(f.read_text() for f in files if "api" not in f.parts)
    vocab = sorted(set(text))
    stoi = {c: i for i, c in enumerate(vocab)}
    data = torch.tensor([stoi[c] for c in text])
    split = int(0.95 * len(data))
    train, val = data[:split], data[split:]
    print(f"{len(text):,} characters, vocabulary of {len(vocab)}")

    attention = attention_config(args.attention, args.dim, args.heads, args.max_len)
    model = CharLM(len(vocab), args.dim, args.depth, args.max_len, attention)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters, attention: {json.dumps(attention)}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)

    def batch(source):
        idx = torch.randint(len(source) - args.max_len - 1, (args.batch,))
        x = torch.stack([source[i:i + args.max_len] for i in idx])
        y = torch.stack([source[i + 1:i + args.max_len + 1] for i in idx])
        return x, y

    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        model.train()
        x, y = batch(train)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                vx, vy = batch(val)
                vloss = F.cross_entropy(model(vx).flatten(0, 1), vy.flatten())
            print(f"step {step:5d}  train loss {loss.item():.3f}  val loss {vloss.item():.3f}  "
                  f"({time.perf_counter() - start:.0f}s)")

    # A reference input and its logits, so the Rust side can check it computes the same model.
    model.eval()
    prompt = "Attention mechanisms in Rust"
    ref_ids = torch.tensor([[stoi[c] for c in prompt]])
    with torch.no_grad():
        ref_logits = model(ref_ids)
    config = dict(
        model="char_lm", vocab="".join(vocab), dim=args.dim, depth=args.depth, max_len=args.max_len,
        attention=attention,
    )
    bridge.save_bundle(args.out, model, config, tensors={"ref_ids": ref_ids, "ref_logits": ref_logits})
    print(f"wrote {args.out}")

    gen = torch.Generator().manual_seed(0)
    t0 = time.perf_counter()
    out = generate(model, ref_ids, 200, args.max_len, 0.8, gen)
    dt = time.perf_counter() - t0
    print(f"\nPyTorch sample ({200 / dt:.0f} chars/s, {torch.get_num_threads()} threads):")
    print("".join(vocab[i] for i in out[0].tolist()))


if __name__ == "__main__":
    main()
