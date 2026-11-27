"""Generate parity fixtures from lucidrains' PyTorch implementations.

Each case writes `fixtures/<name>.safetensors` with:
  * `model.<param>`  - the module's state_dict (lucidrains parameter names)
  * `x`, `mask`, `context`, `context_mask` - inputs (masks as uint8, 1 = keep)
  * `output`         - the PyTorch module's output
  * metadata `config` - JSON describing which Rust module to build and how

Run:  parity/.venv/bin/python parity/generate.py
"""

import json
import os
import sys
import warnings
from pathlib import Path

import torch
from safetensors.torch import save_file

warnings.filterwarnings("ignore")

FIXTURES = Path(__file__).parent / "fixtures"
DIM = 32
BATCH = 2


def make_mask(n, masked_tail):
    """Batch 0 keeps everything; batch 1 masks its last `masked_tail` positions."""
    mask = torch.ones(BATCH, n, dtype=torch.bool)
    if masked_tail:
        mask[1, -masked_tail:] = False
    return mask


def perturb_extras(module, std=0.3):
    """Add noise to every parameter except the main q/k/v/out projections.

    Many extras start at an identity or zero (talking heads use `dirac_`, gates start at zero, scales at
    one), and at those values a wrong implementation can still match PyTorch.
    """
    with torch.no_grad():
        for name, p in module.named_parameters():
            if not name.startswith(("to_q.", "to_k.", "to_v.", "to_out.")):
                p.add_(torch.randn_like(p) * std)


# ---------------------------------------------------------------------------- module builders
# Each builder returns (module, forward_fn(module, x, mask, context, context_mask) -> output).


def x_transformers_attention(cfg):
    from x_transformers.x_transformers import AlibiPositionalBias, Attention, RotaryEmbedding

    kwargs = dict(heads=cfg["heads"], dim_head=cfg["dim_head"], causal=cfg["causal"])
    if cfg.get("kv_heads"):
        kwargs["kv_heads"] = cfg["kv_heads"]
    if cfg.get("dim_context"):
        kwargs["dim_context"] = cfg["dim_context"]
    # Extra x-transformers Attention kwargs, passed through verbatim (Rust reads the same keys).
    kwargs.update(cfg.get("xt", {}))
    attn = Attention(cfg["dim"], **kwargs)
    if cfg.get("perturb"):
        perturb_extras(attn)
    rotary = RotaryEmbedding(cfg["rotary_dim"]) if cfg.get("rotary_dim") else None
    alibi = AlibiPositionalBias(heads=cfg["heads"]) if cfg.get("alibi") else None

    def fwd(m, x, mask, context, context_mask):
        kw = {}
        if rotary is not None:
            kw["rotary_pos_emb"] = rotary.forward_from_seq_len(x.shape[1])
        if alibi is not None:
            kw["rel_pos"] = alibi
        if context is not None:
            return m(x, context=context, context_mask=context_mask, **kw)
        return m(x, mask=mask, **kw)

    return attn, fwd


def memory_efficient(cfg):
    from memory_efficient_attention_pytorch import Attention

    m = Attention(
        dim=cfg["dim"], heads=cfg["heads"], dim_head=cfg["dim_head"], causal=cfg["causal"],
        memory_efficient=True, q_bucket_size=cfg["q_bucket_size"], k_bucket_size=cfg["k_bucket_size"],
    )
    return m, lambda m, x, mask, *_: m(x, mask=mask)


def linear_attention(cfg):
    from linear_attention_transformer.linear_attention_transformer import SelfAttention

    m = SelfAttention(cfg["dim"], cfg["heads"], causal=cfg["causal"], dim_head=cfg["dim_head"])
    return m, lambda m, x, mask, *_: m(x, input_mask=mask)


def performer(cfg):
    from performer_pytorch import SelfAttention

    # performer-pytorch prints a notice when the CUDA causal kernel is unavailable; silence it.
    stdout, sys.stdout = sys.stdout, open(os.devnull, "w")
    try:
        m = SelfAttention(
            dim=cfg["dim"], heads=cfg["heads"], dim_head=cfg["dim_head"],
            nb_features=cfg["nb_features"], causal=cfg["causal"],
        )
    finally:
        sys.stdout.close()
        sys.stdout = stdout
    return m, lambda m, x, mask, *_: m(x, mask=mask)


def linformer(cfg):
    from linformer import LinformerSelfAttention

    m = LinformerSelfAttention(
        dim=cfg["dim"], seq_len=cfg["seq_len"], k=cfg["k"], heads=cfg["heads"],
        dim_head=cfg["dim_head"], share_kv=cfg["share_kv"],
    )
    return m, lambda m, x, *_: m(x)


def nystrom(cfg):
    from nystrom_attention import NystromAttention

    m = NystromAttention(
        dim=cfg["dim"], dim_head=cfg["dim_head"], heads=cfg["heads"],
        num_landmarks=cfg["num_landmarks"], pinv_iterations=cfg["pinv_iterations"],
        residual=cfg["residual"], residual_conv_kernel=cfg["residual_conv_kernel"],
    )
    return m, lambda m, x, mask, *_: m(x, mask=mask)


def local_mha(cfg):
    from local_attention import LocalMHA

    m = LocalMHA(
        dim=cfg["dim"], window_size=cfg["window_size"], dim_head=cfg["dim_head"],
        heads=cfg["heads"], causal=cfg["causal"], exact_windowsize=cfg["exact_windowsize"],
    )
    return m, lambda m, x, mask, *_: m(x, mask=mask)


BUILDERS = {
    "mha": x_transformers_attention,
    "memory_efficient": memory_efficient,
    "linear": linear_attention,
    "performer": performer,
    "linformer": linformer,
    "nystrom": nystrom,
    "local_mha": local_mha,
}

# ---------------------------------------------------------------------------- cases
# `n` = sequence length, `masked_tail` = masked positions at the end of batch item 1 (0 = no mask).

H = dict(dim=DIM, heads=4, dim_head=8)

CASES = {
    # x-transformers Attention
    "mha": dict(module="mha", n=24, masked_tail=5, causal=False, **H),
    "mha_causal_rotary_gqa": dict(module="mha", n=24, masked_tail=0, causal=True, kv_heads=2, rotary_dim=4, **H),
    "mha_causal_alibi_mqa": dict(module="mha", n=24, masked_tail=3, causal=True, kv_heads=1, alibi=True, **H),
    "mha_full_rotary": dict(module="mha", n=24, masked_tail=0, causal=True, rotary_dim=8, **H),
    "mha_cross": dict(module="mha", n=12, masked_tail=0, causal=False, dim_context=24, context_len=17, context_masked_tail=4, **H),
    # x-transformers options (`xt` = extra Attention kwargs)
    "mha_qk_norm": dict(module="mha", n=24, masked_tail=5, causal=True, rotary_dim=4, xt=dict(qk_norm=True), **H),
    "mha_qk_norm_groups_scale": dict(module="mha", n=24, masked_tail=0, causal=False, xt=dict(qk_norm=True, qk_norm_groups=2, qk_norm_scale=4.0), **H),
    "mha_mem_kv": dict(module="mha", n=24, masked_tail=5, causal=True, rotary_dim=4, alibi=True, xt=dict(num_mem_kv=3), **H),
    "mha_mem_kv_qk_norm_gqa": dict(module="mha", n=24, masked_tail=0, causal=False, kv_heads=2, perturb=True, xt=dict(num_mem_kv=2, qk_norm=True, qk_norm_dim_scale=True), **H),
    "mha_zero_kv": dict(module="mha", n=24, masked_tail=5, causal=True, alibi=True, xt=dict(add_zero_kv=True, num_mem_kv=2), **H),
    "mha_talking_heads": dict(module="mha", n=24, masked_tail=5, causal=True, alibi=True, perturb=True, xt=dict(pre_talking_heads=True, post_talking_heads=True), **H),
    "mha_pre_talking_heads_gqa": dict(module="mha", n=24, masked_tail=0, causal=False, kv_heads=2, perturb=True, xt=dict(pre_talking_heads=True, num_mem_kv=2), **H),
    "mha_sparse_topk": dict(module="mha", n=24, masked_tail=5, causal=False, xt=dict(sparse_topk=4), **H),
    "mha_sparse_topk_causal": dict(module="mha", n=24, masked_tail=0, causal=True, alibi=True, xt=dict(sparse_topk=3, num_mem_kv=2), **H),
    "mha_softclamp": dict(module="mha", n=24, masked_tail=5, causal=True, alibi=True, xt=dict(softclamp_logits=True, logit_softclamp_value=1.5), **H),
    "mha_head_scale": dict(module="mha", n=24, masked_tail=5, causal=True, kv_heads=2, perturb=True, xt=dict(head_scale=True), **H),
    "mha_gate_values": dict(module="mha", n=24, masked_tail=5, causal=True, perturb=True, xt=dict(gate_values=True), **H),
    "mha_output_gate": dict(module="mha", n=24, masked_tail=0, causal=False, perturb=True, xt=dict(output_gate=True), **H),
    "mha_both_gates_cross": dict(module="mha", n=12, masked_tail=0, causal=False, dim_context=24, context_len=17, context_masked_tail=4, perturb=True, xt=dict(gate_values=True, output_gate=True), **H),
    "mha_attn_sink": dict(module="mha", n=24, masked_tail=5, causal=True, alibi=True, perturb=True, xt=dict(head_learned_sink=True), **H),
    "mha_attn_sink_topk_talking": dict(module="mha", n=24, masked_tail=0, causal=False, kv_heads=2, perturb=True, xt=dict(head_learned_sink=True, sparse_topk=4, post_talking_heads=True), **H),
    "mha_qk_norm_dim_scale": dict(module="mha", n=24, masked_tail=0, causal=True, kv_heads=2, perturb=True, xt=dict(qk_norm=True, qk_norm_dim_scale=True), **H),
    # memory-efficient-attention-pytorch
    "memory_efficient": dict(module="memory_efficient", n=50, masked_tail=9, causal=False, q_bucket_size=16, k_bucket_size=8, **H),
    "memory_efficient_causal": dict(module="memory_efficient", n=50, masked_tail=9, causal=True, q_bucket_size=16, k_bucket_size=8, **H),
    # linear-attention-transformer
    "linear": dict(module="linear", n=40, masked_tail=6, causal=False, **H),
    "linear_causal": dict(module="linear", n=40, masked_tail=6, causal=True, **H),
    # performer-pytorch
    "performer": dict(module="performer", n=40, masked_tail=6, causal=False, nb_features=64, **H),
    "performer_causal": dict(module="performer", n=40, masked_tail=0, causal=True, nb_features=64, **H),
    # linformer
    "linformer": dict(module="linformer", n=50, masked_tail=0, seq_len=64, k=16, share_kv=False, **H),
    "linformer_share_kv": dict(module="linformer", n=64, masked_tail=0, seq_len=64, k=16, share_kv=True, **H),
    # nystrom-attention
    "nystrom": dict(module="nystrom", n=50, masked_tail=0, num_landmarks=8, pinv_iterations=6, residual=True, residual_conv_kernel=33, **H),
    "nystrom_mask": dict(module="nystrom", n=50, masked_tail=11, num_landmarks=8, pinv_iterations=6, residual=True, residual_conv_kernel=33, **H),
    "nystrom_no_residual": dict(module="nystrom", n=48, masked_tail=0, num_landmarks=6, pinv_iterations=8, residual=False, residual_conv_kernel=33, **H),
    # local-attention (LocalMHA defaults: rotary + exact window size)
    "local_mha": dict(module="local_mha", n=64, masked_tail=0, window_size=16, causal=False, exact_windowsize=True, **H),
    "local_mha_causal": dict(module="local_mha", n=64, masked_tail=0, window_size=16, causal=True, exact_windowsize=True, **H),
    "local_mha_causal_windows": dict(module="local_mha", n=64, masked_tail=0, window_size=16, causal=True, exact_windowsize=False, **H),
    # Non-multiple length: lucidrains only masks autopadded keys via the key mask, so pass one.
    "local_mha_padded_mask": dict(module="local_mha", n=50, masked_tail=7, window_size=16, causal=False, exact_windowsize=True, **H),
}


def generate(name, cfg, seed):
    torch.manual_seed(seed)
    module, fwd = BUILDERS[cfg["module"]](cfg)
    module.eval()

    n = cfg["n"]
    x = torch.randn(BATCH, n, cfg["dim"])
    mask = make_mask(n, cfg["masked_tail"]) if cfg["masked_tail"] else None
    context = context_mask = None
    if cfg.get("context_len"):
        context = torch.randn(BATCH, cfg["context_len"], cfg["dim_context"])
        context_mask = make_mask(cfg["context_len"], cfg.get("context_masked_tail", 0))

    with torch.no_grad():
        out = fwd(module, x, mask, context, context_mask)

    tensors = {f"model.{k}": v.contiguous() for k, v in module.state_dict().items()}
    tensors["x"] = x
    tensors["output"] = out.contiguous()
    if mask is not None:
        tensors["mask"] = mask.to(torch.uint8)
    if context is not None:
        tensors["context"] = context
        tensors["context_mask"] = context_mask.to(torch.uint8)

    save_file(tensors, FIXTURES / f"{name}.safetensors", metadata={"config": json.dumps(cfg)})
    print(f"{name:28s} out={tuple(out.shape)} |out|max={out.abs().max():.3f}")


def main():
    FIXTURES.mkdir(exist_ok=True)
    only = set(sys.argv[1:])
    for seed, (name, cfg) in enumerate(CASES.items()):
        if not only or name in only:
            generate(name, cfg, seed)


if __name__ == "__main__":
    main()
