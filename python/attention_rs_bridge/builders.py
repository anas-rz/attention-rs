"""PyTorch builders for every module attention-rs ports.

Each builder takes a config dict (the same JSON the Rust side reads, see `attention_rs::bundle`) and
returns `(module, forward_fn)`. `module` is the lucidrains module itself, so its `state_dict` has the
parameter names the Rust port loads. `forward_fn(module, x, mask, context, context_mask)` runs it the
way the parity tests do.

`parity=True` adds the test-only changes used by `parity/generate.py`: parameters that start at
zero or the identity are perturbed so a no-op implementation can't pass. Leave it off when building
a module to train.
"""

import os
import sys
from pathlib import Path

import torch

HELPER_PREFIX = "_bridge_"


def attach(module, **helpers):
    """Register forward-time helpers (rotary tables, ALiBi, memory managers) as submodules, so
    `.to(device)` moves them, while keeping them out of `state_dict`: they have no learned weights and
    the Rust port recomputes them."""
    helpers = {k: v for k, v in helpers.items() if v is not None}
    if not helpers:
        return
    for name, helper in helpers.items():
        module.add_module(HELPER_PREFIX + name, helper)
    if getattr(module, "_bridge_hooks", False):
        return
    module._bridge_hooks = True

    def drop_helpers(mod, state_dict, prefix, local_metadata):
        for key in [k for k in state_dict if k.startswith(prefix + HELPER_PREFIX)]:
            del state_dict[key]

    def restore_helpers(mod, state_dict, prefix, local_metadata, strict, missing, unexpected, errors):
        for name, child in mod.named_children():
            if name.startswith(HELPER_PREFIX):
                for key, value in child.state_dict().items():
                    state_dict.setdefault(f"{prefix}{name}.{key}", value)

    module.register_state_dict_post_hook(drop_helpers)
    module.register_load_state_dict_pre_hook(restore_helpers)


def perturb_extras(module, std=0.3, only=None):
    """Add noise to every trainable parameter except the main q/k/v/out projections.

    Many extras start at an identity or zero (talking heads use `dirac_`, gates start at zero, scales at
    one), and at those values a wrong implementation can still match PyTorch.
    """
    with torch.no_grad():
        for name, p in module.named_parameters():
            # Skip frozen parameters such as rotary-embedding-torch's `freqs`.
            if only is not None and not any(key in name for key in only):
                continue
            if p.requires_grad and not name.startswith(("to_q.", "to_k.", "to_v.", "to_kv.", "to_qkv.", "to_out.")):
                p.add_(torch.randn_like(p) * std)


# ---------------------------------------------------------------------------- module builders
# Each builder returns (module, forward_fn(module, x, mask, context, context_mask) -> output).


def x_transformers_attention(cfg, parity=False):
    from x_transformers.x_transformers import (
        AlibiPositionalBias, Attention, DynamicPositionBias, RelativePositionBias, RotaryEmbedding,
    )

    kwargs = dict(heads=cfg["heads"], dim_head=cfg["dim_head"], causal=cfg["causal"])
    if cfg.get("kv_heads"):
        kwargs["kv_heads"] = cfg["kv_heads"]
    if cfg.get("dim_context"):
        kwargs["dim_context"] = cfg["dim_context"]
    # Extra x-transformers Attention kwargs, passed through verbatim (Rust reads the same keys).
    kwargs.update(cfg.get("xt", {}))
    attn = Attention(cfg["dim"], **kwargs)
    rotary = RotaryEmbedding(cfg["rotary_dim"]) if cfg.get("rotary_dim") else None
    alibi = AlibiPositionalBias(heads=cfg["heads"]) if cfg.get("alibi") else None
    attach(attn, rotary=rotary, alibi=alibi)

    # Learned position biases live on AttentionLayers in x-transformers. Built the same way here and
    # attached as `attn.rel_pos`, so their weights are saved under `rel_pos.*`.
    rp = cfg.get("rel_pos")
    if rp and rp["kind"] == "t5":
        attn.rel_pos = RelativePositionBias(
            scale=cfg["dim_head"] ** 0.5, causal=cfg["causal"], heads=cfg["heads"],
            num_buckets=rp["num_buckets"], max_distance=rp["max_distance"],
        )
    elif rp and rp["kind"] == "dynamic":
        attn.rel_pos = DynamicPositionBias(
            dim=rp["dim"], heads=cfg["heads"], depth=rp["depth"],
            log_distance=rp["log_distance"], norm=rp["norm"],
        )
    if parity and cfg.get("perturb"):
        perturb_extras(attn)

    def fwd(m, x, mask, context, context_mask):
        kw = {}
        if rotary is not None:
            kw["rotary_pos_emb"] = rotary.forward_from_seq_len(x.shape[1])
        if alibi is not None:
            kw["rel_pos"] = alibi
        if rp:
            kw["rel_pos"] = m.rel_pos
        if context is not None:
            return m(x, context=context, context_mask=context_mask, **kw)
        return m(x, mask=mask, **kw)

    return attn, fwd


def memory_efficient(cfg, parity=False):
    from memory_efficient_attention_pytorch import Attention

    m = Attention(
        dim=cfg["dim"], heads=cfg["heads"], dim_head=cfg["dim_head"], causal=cfg["causal"],
        memory_efficient=True, q_bucket_size=cfg["q_bucket_size"], k_bucket_size=cfg["k_bucket_size"],
    )
    return m, lambda m, x, mask, *_: m(x, mask=mask)


def linear_attention(cfg, parity=False):
    from linear_attention_transformer.linear_attention_transformer import SelfAttention

    m = SelfAttention(cfg["dim"], cfg["heads"], causal=cfg["causal"], dim_head=cfg["dim_head"])
    return m, lambda m, x, mask, *_: m(x, input_mask=mask)


def performer(cfg, parity=False):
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


def linformer(cfg, parity=False):
    from linformer import LinformerSelfAttention

    m = LinformerSelfAttention(
        dim=cfg["dim"], seq_len=cfg["seq_len"], k=cfg["k"], heads=cfg["heads"],
        dim_head=cfg["dim_head"], share_kv=cfg["share_kv"],
    )
    return m, lambda m, x, *_: m(x)


def nystrom(cfg, parity=False):
    from nystrom_attention import NystromAttention

    m = NystromAttention(
        dim=cfg["dim"], dim_head=cfg["dim_head"], heads=cfg["heads"],
        num_landmarks=cfg["num_landmarks"], pinv_iterations=cfg["pinv_iterations"],
        residual=cfg["residual"], residual_conv_kernel=cfg["residual_conv_kernel"],
    )
    return m, lambda m, x, mask, *_: m(x, mask=mask)


def local_mha(cfg, parity=False):
    from local_attention import LocalMHA

    m = LocalMHA(
        dim=cfg["dim"], window_size=cfg["window_size"], dim_head=cfg["dim_head"],
        heads=cfg["heads"], causal=cfg["causal"], exact_windowsize=cfg["exact_windowsize"],
    )
    return m, lambda m, x, mask, *_: m(x, mask=mask)


class DropCacheKey(torch.nn.Module):
    """Several lucidrains packages pass `cache_key=` to rotary-embedding-torch, which 0.9 removed."""

    def __init__(self, rot):
        super().__init__()
        self.rot = rot

    def forward(self, t, cache_key=None):
        return self.rot(t)


def fastformer(cfg, parity=False):
    from fast_transformer_pytorch.fast_transformer_pytorch import FastAttention
    from rotary_embedding_torch import RotaryEmbedding

    kw = dict(max_seq_len=cfg["n"], pos_emb=DropCacheKey(RotaryEmbedding(cfg["dim_head"] // 2))) if cfg["rotary"] else {}
    m = FastAttention(cfg["dim"], heads=cfg["heads"], dim_head=cfg["dim_head"], **kw)
    # With default init the pooling logits are tiny and the pooling is nearly uniform, which hides
    # mistakes in what gets pooled. Make the pooling selective.
    if parity:
        perturb_extras(m, std=1.5)

    def fwd(m, x, mask, *_):
        # The PyTorch module requires a mask; all-ones is the same as no mask.
        mask = mask if mask is not None else torch.ones(x.shape[:2], dtype=torch.bool)
        return m(x, mask=mask)

    return m, fwd


def memory_compressed(cfg, parity=False):
    from memory_compressed_attention import MemoryCompressedAttention

    m = MemoryCompressedAttention(
        cfg["dim"], heads=cfg["heads"], causal=cfg["causal"], compression_factor=cfg["compression_factor"],
    )
    if parity:
        perturb_extras(m)  # null_k / null_v start at zero
    return m, lambda m, x, mask, *_: m(x, input_mask=mask)


def rela(cfg, parity=False):
    from rela_transformer.rela_transformer import ReLA

    m = ReLA(
        dim=cfg["dim"], causal=cfg["causal"], dim_head=cfg["dim_head"], heads=cfg["heads"],
        num_memory_kv=cfg["num_memory_kv"], relu_squared=cfg["relu_squared"],
    )
    if parity:
        perturb_extras(m)  # gated RMSNorm weights start at one
    return m, lambda m, x, mask, *_: m(x, mask=mask)


def axial(cfg, parity=False):
    from axial_attention import AxialAttention

    m = AxialAttention(
        dim=cfg["dim"], num_dimensions=cfg["num_dimensions"], heads=cfg["heads"],
        dim_index=cfg["dim_index"], sum_axial_out=cfg["sum_axial_out"],
    )
    return m, lambda m, x, *_: m(x)


def isab(cfg, parity=False):
    from isab_pytorch import ISAB

    m = ISAB(
        dim=cfg["dim"], heads=cfg["heads"], num_latents=cfg.get("num_latents"),
        latent_self_attend=cfg["latent_self_attend"], inverted_attention=cfg["inverted_attention"],
    )
    # `context` carries externally supplied latents (saved as `latents`) when num_latents is None.
    return m, lambda m, x, mask, latents, _: m(x, latents=latents, mask=mask)


def bidirectional(cfg, parity=False):
    from bidirectional_cross_attention import BidirectionalCrossAttention

    m = BidirectionalCrossAttention(
        dim=cfg["dim"], heads=cfg["heads"], dim_head=cfg["dim_head"], context_dim=cfg.get("context_dim"),
        talking_heads=cfg["talking_heads"], prenorm=cfg["prenorm"],
    )
    if cfg["prenorm"]:
        if parity:
            perturb_extras(m)  # RMSNorm weights start at one
    return m, lambda m, x, mask, context, context_mask: m(x, context, mask=mask, context_mask=context_mask)


def segformer(cfg, parity=False):
    from segformer_pytorch.segformer_pytorch import EfficientSelfAttention

    m = EfficientSelfAttention(dim=cfg["dim"], heads=cfg["heads"], reduction_ratio=cfg["reduction_ratio"])
    return m, lambda m, x, *_: m(x)


def timesformer(cfg, parity=False):
    from timesformer_pytorch.timesformer_pytorch import Attention

    m = Attention(cfg["dim"], dim_head=cfg["dim_head"], heads=cfg["heads"])
    frames = cfg["frames"]
    patches = (cfg["n"] - 1) // frames

    def fwd(m, x, *_):
        if cfg["axis"] == "time":
            return m(x, "b (f n) d", "(b n) f d", n=patches)
        return m(x, "b (f n) d", "(b f) n d", f=frames)

    return m, fwd


def flash_gau(cfg, parity=False):
    import torch.nn as nn
    from flash_pytorch.flash_pytorch import GAU, ScaleNorm

    m = GAU(
        dim=cfg["dim"], query_key_dim=cfg["query_key_dim"], expansion_factor=2.0,
        add_residual=cfg["add_residual"], causal=cfg["causal"], laplace_attn_fn=cfg["laplace"],
        norm_klass=ScaleNorm if cfg["norm"] == "scale" else nn.LayerNorm,
    )
    if parity:
        perturb_extras(m, std=0.5, only=("offsetscale",))  # gammas start at N(0, 0.02)
    return m, lambda m, x, mask, *_: m(x, mask=mask)


def flash(cfg, parity=False):
    import torch.nn as nn
    from flash_pytorch.flash_pytorch import FLASH, ScaleNorm
    from rotary_embedding_torch import RotaryEmbedding

    m = FLASH(
        dim=cfg["dim"], group_size=cfg["group_size"], query_key_dim=cfg["query_key_dim"],
        expansion_factor=2.0, causal=cfg["causal"],
        rotary_pos_emb=RotaryEmbedding(cfg["rotary_dim"]) if cfg.get("rotary_dim") else None,
        norm_klass=ScaleNorm if cfg["norm"] == "scale" else nn.LayerNorm,
        shift_tokens=cfg["shift_tokens"], laplace_attn_fn=cfg["laplace"],
        reduce_group_non_causal_attn=cfg["reduce_group"],
    )
    if parity:
        perturb_extras(m, std=0.5, only=("qk_offset_scale",))  # gammas start at N(0, 0.02)
    return m, lambda m, x, mask, *_: m(x, mask=mask)


def long_short(cfg, parity=False):
    from long_short_transformer.long_short_transformer import LongShortAttention
    from rotary_embedding_torch import RotaryEmbedding

    m = LongShortAttention(
        dim=cfg["dim"], heads=cfg["heads"], dim_head=cfg["dim_head"], causal=cfg["causal"],
        window_size=cfg["window_size"], segment_size=cfg["segment_size"], r=cfg["r"],
        pos_emb=DropCacheKey(RotaryEmbedding(cfg["dim_head"])),
    )
    if parity:
        perturb_extras(m)  # LayerNorms start at identity
    return m, lambda m, x, mask, *_: m(x, mask=mask)


def h_transformer(cfg, parity=False):
    from h_transformer_1d.h_transformer_1d import HAttention1D
    from rotary_embedding_torch import RotaryEmbedding

    m = HAttention1D(
        cfg["dim"], heads=cfg["heads"], dim_head=cfg["dim_head"], block_size=cfg["block_size"],
        pos_emb=RotaryEmbedding(cfg["dim_head"]) if cfg["rotary"] else None,
    )
    return m, lambda m, x, mask, *_: m(x, mask=mask)


def agent(cfg, parity=False):
    from agent_attention_pytorch import AgentSelfAttention

    m = AgentSelfAttention(
        cfg["dim"], num_agent_tokens=cfg["num_agent_tokens"], dim_head=cfg["dim_head"],
        heads=cfg["heads"], talking_heads=cfg["talking_heads"], gate=cfg["gate"],
    )
    if parity:
        perturb_extras(m, std=1.0)  # agent tokens start at N(0, 0.02)
    return m, lambda m, x, mask, *_: m(x, mask=mask, return_agent_tokens=True)


def taylor(cfg, parity=False):
    from taylor_series_linear_attention import TaylorSeriesLinearAttn

    m = TaylorSeriesLinearAttn(
        cfg["dim"], dim_head=cfg["dim_head"], heads=cfg["heads"], one_headed_kv=cfg["one_headed_kv"],
        rotary_emb=cfg["rotary_emb"], gate_value_heads=cfg["gate_value_heads"], prenorm=cfg["prenorm"],
        shift_tokens=cfg["shift_tokens"], remove_even_power_dups=cfg["remove_even_power_dups"],
    )
    if cfg["prenorm"]:
        if parity:
            perturb_extras(m)
    return m, lambda m, x, mask, *_: m(x, mask=mask)


def infini(cfg, parity=False):
    from infini_transformer_pytorch.infini_transformer import CausalAttention

    m = CausalAttention(
        cfg["dim"], dim_head=cfg["dim_head"], heads=cfg["heads"],
        use_mem_delta_rule=cfg["use_mem_delta_rule"], learned_delta_update=cfg["learned_delta_update"],
    )
    if parity:
        perturb_extras(m)
    if parity:
        with torch.no_grad():
            # Gates start at 10 (sigmoid ~ 1, memory unused); spread them so both paths matter.
            m.fastweight_mem.head_gates.copy_(torch.randn(cfg["heads"]) * 1.5)

    def fwd(m, x, *_):
        # Consecutive segments, carrying the compressive memory. Outputs: the concatenated
        # segment outputs, then the final memory (kv matrix, normaliser).
        outs, mem = [], None
        for seg in x.split(cfg["segment_len"], dim=1):
            out, _, mem = m(seg, past_memories=mem, return_new_memories=True)
            outs.append(out)
        return torch.cat(outs, dim=1), mem.kv_mem, mem.k_norm

    return m, fwd


def perceiver(cfg, parity=False):
    from perceiver_pytorch.perceiver_pytorch import Attention, PreNorm

    attn = Attention(
        cfg["dim"], cfg.get("dim_context"), heads=cfg["heads"], dim_head=cfg["dim_head"],
        queries_contribute_kv=cfg["queries_contribute_kv"],
    )
    m = PreNorm(cfg["dim"], attn, context_dim=cfg.get("dim_context")) if cfg["prenorm"] else attn
    if parity:
        perturb_extras(m, only=("norm",))  # LayerNorms start at identity

    def fwd(m, x, mask, context, context_mask):
        if context is not None:
            return m(x, context=context, mask=context_mask, inverted_attention=cfg["inverted"])
        return m(x, mask=mask, inverted_attention=cfg["inverted"])

    return m, fwd


def perceiver_ar(cfg, parity=False):
    from perceiver_ar_pytorch.perceiver_ar_pytorch import CausalPrefixAttention, RotaryEmbedding

    m = CausalPrefixAttention(dim=cfg["dim"], dim_head=cfg["dim_head"], heads=cfg["heads"])
    if parity:
        perturb_extras(m, only=("norm",))
    # PerceiverAR's rotary: max(32, dim_head // 2) dims over the full (prefix + query) length.
    rotary = RotaryEmbedding(max(32, cfg["dim_head"] // 2))
    attach(m, rotary=rotary)

    def fwd(m, x, mask, context, context_mask):
        pos = rotary(context.shape[1] + x.shape[1], device=x.device)
        return m(x, context, context_mask=context_mask, rotary_pos_emb=pos)

    return m, fwd


def sinkhorn(cfg, parity=False):
    import inspect
    import textwrap

    import sinkhorn_transformer.sinkhorn_transformer as st

    # Upstream bug: without sortcut, the reordered *values* are built from the reordered keys
    # (`b_v_r = b_k_r.reshape(...)`). Compare against the fixed reference.
    if not getattr(st.SinkhornAttention, "_value_bug_fixed", False):
        src = textwrap.dedent(inspect.getsource(st.SinkhornAttention.forward))
        bug = "b_v_r = b_k_r.reshape(bh, buckets, -1, d_h)"
        assert src.count(bug) == 1
        ns = {}
        exec(src.replace(bug, "b_v_r = b_v_r.reshape(bh, buckets, -1, d_h)"), vars(st), ns)
        st.SinkhornAttention.forward = ns["forward"]
        st.SinkhornAttention._value_bug_fixed = True

    m = st.SinkhornSelfAttention(
        cfg["dim"], bucket_size=cfg["bucket_size"], max_seq_len=cfg["n"], heads=cfg["heads"],
        dim_head=cfg["dim_head"], kv_bucket_size=cfg.get("kv_bucket_size"), causal=cfg["causal"],
        n_sortcut=cfg["n_sortcut"], use_simple_sort_net=cfg["simple_sort_net"],
        n_local_attn_heads=cfg["n_local_attn_heads"], n_top_buckets=cfg["n_top_buckets"],
    )
    return m, lambda m, x, mask, *_: m(x, input_mask=mask)


def routing(cfg, parity=False):
    from routing_transformer.routing_transformer import FixedPositionalEmbedding, SelfAttention

    m = SelfAttention(
        cfg["dim"], 1, max_seq_len=cfg["n"], heads=cfg["heads"], local_attn_heads=cfg["local_attn_heads"],
        window_size=cfg["window_size"], dim_head=cfg["dim_head"],
        local_attn_window_size=cfg.get("local_attn_window_size"),
        local_attn_radius_blocks=cfg.get("local_attn_radius_blocks", 1), causal=cfg["causal"],
        num_mem_kv=cfg.get("num_mem_kv", 0), shared_qk=cfg["shared_qk"],
    )
    if hasattr(m, "global_attn"):
        # The centroids are initialised from the first batch (randperm) on the first forward; fix them
        # instead, as for a trained model.
        km = m.global_attn.kmeans
        with torch.no_grad():
            km.means.copy_(torch.nn.functional.normalize(torch.randn_like(km.means), dim=-1))
            km.initted.fill_(True)
    pos = FixedPositionalEmbedding(cfg["dim_head"], cfg["n"]) if cfg["rotary"] else None
    attach(m, pos=pos)

    def fwd(m, x, mask, *_):
        out, _loss = m(x, input_mask=mask, pos_emb=pos(x) if pos is not None else None)
        return out

    return m, fwd


def reformer(cfg, parity=False):
    import reformer_pytorch.reformer_pytorch as rp

    m = rp.LSHSelfAttention(
        cfg["dim"], heads=cfg["heads"], dim_head=cfg["dim_head"], bucket_size=cfg["bucket_size"],
        n_hashes=cfg["n_hashes"], causal=cfg["causal"], random_rotations_per_head=cfg["rotations_per_head"],
        attend_across_buckets=cfg["attend_across_buckets"], num_mem_kv=cfg["num_mem_kv"],
        one_value_head=cfg["one_value_head"], use_full_attn=cfg["use_full_attn"],
    )
    pos = rp.FixedPositionalEmbedding(cfg["dim_head"]) if cfg["rotary"] else None
    attach(m, pos=pos)

    def fwd(m, x, mask, *_):
        # The hash rotations are drawn with torch.randn inside forward; record them so Rust can use
        # the same ones.
        drawn, randn = [], torch.randn

        def recording_randn(*args, **kwargs):
            out = randn(*args, **kwargs)
            drawn.append(out)
            return out

        torch.randn = recording_randn
        try:
            out = m(x, input_mask=mask, pos_emb=pos(x) if pos is not None else None)
        finally:
            torch.randn = randn
        inputs = {"rotations": drawn[0]} if drawn else {}
        return {"outputs": (out,), "inputs": inputs}

    return m, fwd


def nsa(cfg, parity=False):
    from native_sparse_attention_pytorch import SparseAttention

    stdout, sys.stdout = sys.stdout, open(os.devnull, "w")  # silences the num_selected_blocks = 0 notice
    try:
        m = SparseAttention(
            cfg["dim"], cfg["dim_head"], cfg["heads"], sliding_window_size=cfg["sliding_window_size"],
            compress_block_size=cfg["compress_block_size"],
            compress_block_sliding_stride=cfg["compress_block_sliding_stride"],
            selection_block_size=cfg["selection_block_size"], num_selected_blocks=cfg["num_selected_blocks"],
            kv_heads=cfg.get("kv_heads"), num_compressed_mem_kv=cfg.get("num_compressed_mem_kv", 1),
            causal=cfg["causal"], use_diff_topk=cfg.get("use_diff_topk", False),
            query_heads_share_selected_kv=cfg.get("share_selected_kv", True),
        )
    finally:
        sys.stdout.close()
        sys.stdout = stdout
    # Memory kv and intra-block positions start at zero, the strategy gate at constant biases.
    if parity:
        perturb_extras(m, std=0.5, only=("compress_mem_kv", "intrablock_positions", "to_strategy_combine", "norm"))
    return m, lambda m, x, *_: m(x)


def block_recurrent(cfg, parity=False):
    import block_recurrent_transformer_pytorch.block_recurrent_transformer_pytorch as brt

    w = cfg["block_width"]
    m = brt.AttentionBlock(
        cfg["dim"], block_width=w, dim_head=cfg["dim_head"], heads=cfg["heads"],
        qk_rmsnorm=cfg["qk_rmsnorm"], num_state_vectors=cfg["num_state_vectors"],
    )
    if parity:
        perturb_extras(m)  # LayerNorm gammas and QK-norm scales start at one
    rotary = brt.RotaryEmbedding(cfg["dim_head"], width=2 * w, scale_base=cfg["xpos_scale_base"])
    mem_manager = brt.MemoryManager(cfg["dim_head"], layers=1, mem_lengths=w)
    attach(m, rotary=rotary, mem_manager=mem_manager)

    def fwd(m, x, *_):
        # BlockRecurrentTransformer's loop, for this single layer.
        attn_mask = ~torch.ones((w, w), dtype=torch.bool).triu(1)
        pos, xpos_scale = rotary()
        xl, states, outs = [], None, []
        for block in x.split(w, dim=1):
            if m.is_recurrent_layer:
                m.state_container.set_next_read_state(states)
            out, mems, new_states = m(
                block, rotary_pos_emb=pos, xpos_scale=xpos_scale, attn_mask=attn_mask,
                xl_memories=xl[0] if xl else None,
            )
            outs.append(out)
            if new_states is not None:
                states = new_states
            if block.shape[1] == w:
                xl = mem_manager(xl, [mems])
        result = (torch.cat(outs, dim=1), xl[0])
        return result + ((states,) if states is not None else ())

    return m, fwd


def alphafold2_classes():
    """The attention classes from alphafold2-pytorch, without its heavy imports (sidechainnet,
    pytorch3d): execute just their definitions."""
    import importlib.util

    import einops
    from einops.layers.torch import Rearrange

    path = Path(importlib.util.find_spec("invariant_point_attention").origin).parents[1] / "alphafold2_pytorch" / "alphafold2.py"
    src = path.read_text()
    start, end = src.index("class GEGLU(nn.Module):"), src.index("class Evoformer(nn.Module):")

    def init_zero_(layer):
        torch.nn.init.constant_(layer.weight, 0.0)
        if layer.bias is not None:
            torch.nn.init.constant_(layer.bias, 0.0)

    ns = dict(
        torch=torch, nn=torch.nn, einsum=torch.einsum, F=torch.nn.functional, rearrange=einops.rearrange,
        repeat=einops.repeat, Rearrange=Rearrange, exists=lambda v: v is not None,
        default=lambda v, d: v if v is not None else (d() if callable(d) else d), init_zero_=init_zero_,
    )
    exec(src[start:end], ns)
    return ns


def random_mask(*shape, keep=0.8):
    m = torch.rand(*shape) < keep
    m.view(shape[0], -1)[:, 0] = True  # never mask everything
    return m


def af2_axial(cfg, parity=False):
    af = alphafold2_classes()
    m = af["AxialAttention"](
        dim=cfg["dim"], heads=cfg["heads"], dim_head=cfg["dim_head"], row_attn=cfg["row_attn"],
        col_attn=not cfg["row_attn"], accept_edges=cfg["accept_edges"], global_query_attn=cfg["global_query_attn"],
    )
    if parity:
        perturb_extras(m)  # the gates start at weight 0 / bias 1 and the output projection at zero

    def fwd(m, x, *_):
        b, h, w, d = x.shape
        n = w if cfg["row_attn"] else h
        edges = torch.randn(b, n, n, d) if cfg["accept_edges"] else None
        mask = random_mask(b, h, w) if cfg["mask"] else None
        out = m(x, edges=edges, mask=mask)
        inputs = {}
        if edges is not None:
            inputs["edges"] = edges
        if mask is not None:
            inputs["mask"] = mask.to(torch.uint8)
        return {"outputs": (out,), "inputs": inputs}

    return m, fwd


def af2_triangle_mult(cfg, parity=False):
    af = alphafold2_classes()
    m = af["TriangleMultiplicativeModule"](dim=cfg["dim"], hidden_dim=cfg["hidden_dim"], mix=cfg["mix"])
    if parity:
        perturb_extras(m)  # gates start at weight 0 / bias 1

    def fwd(m, x, *_):
        mask = random_mask(*x.shape[:3]) if cfg["mask"] else None
        out = m(x, mask=mask)
        return {"outputs": (out,), "inputs": {"mask": mask.to(torch.uint8)} if mask is not None else {}}

    return m, fwd


def ipa(cfg, parity=False):
    from invariant_point_attention import InvariantPointAttention

    m = InvariantPointAttention(
        dim=cfg["dim"], heads=cfg["heads"], scalar_key_dim=cfg["scalar_key_dim"],
        scalar_value_dim=cfg["scalar_value_dim"], point_key_dim=cfg["point_key_dim"],
        point_value_dim=cfg["point_value_dim"], pairwise_repr_dim=cfg.get("pairwise_repr_dim"),
        require_pairwise_repr=cfg["pairwise"],
    )
    if parity:
        perturb_extras(m)  # point weights start at softplus^-1(1)

    def fwd(m, x, mask, *_):
        b, n, _ = x.shape
        # Random rigid frames: orthonormal rotations (det +1) and translations.
        q, r = torch.linalg.qr(torch.randn(b, n, 3, 3))
        q = q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1)).unsqueeze(-2)
        q[torch.det(q) < 0] *= -1
        trans = torch.randn(b, n, 3) * 3
        pair = torch.randn(b, n, n, cfg.get("pairwise_repr_dim") or cfg["dim"]) if cfg["pairwise"] else None
        out = m(x, pair, rotations=q, translations=trans, mask=mask)
        inputs = {"rotations": q.contiguous(), "translations": trans}
        if pair is not None:
            inputs["pairwise"] = pair
        return {"outputs": (out,), "inputs": inputs}

    return m, fwd


def install_pytorch3d_stand_in():
    """invariant-point-attention's IPATransformer imports quaternion helpers from pytorch3d, which has
    no pip wheels for this setup. Register a minimal `pytorch3d.transforms` with the two functions it
    uses: the standard quaternion-to-matrix formula (real part first, row-vector convention) and the
    Hamilton product standardised to a non-negative real part, as pytorch3d defines them."""
    import types

    if "pytorch3d.transforms" in sys.modules:
        return

    def quaternion_to_matrix(q):
        r, i, j, k = q.unbind(-1)
        two_s = 2.0 / (q * q).sum(-1)
        o = torch.stack((
            1 - two_s * (j * j + k * k), two_s * (i * j - k * r), two_s * (i * k + j * r),
            two_s * (i * j + k * r), 1 - two_s * (i * i + k * k), two_s * (j * k - i * r),
            two_s * (i * k - j * r), two_s * (j * k + i * r), 1 - two_s * (i * i + j * j),
        ), -1)
        return o.reshape(q.shape[:-1] + (3, 3))

    def quaternion_multiply(a, b):
        aw, ax, ay, az = a.unbind(-1)
        bw, bx, by, bz = b.unbind(-1)
        out = torch.stack((
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ), -1)
        return torch.where(out[..., 0:1] < 0, -out, out)

    pkg, transforms = types.ModuleType("pytorch3d"), types.ModuleType("pytorch3d.transforms")
    transforms.quaternion_to_matrix, transforms.quaternion_multiply = quaternion_to_matrix, quaternion_multiply
    pkg.transforms = transforms
    sys.modules["pytorch3d"], sys.modules["pytorch3d.transforms"] = pkg, transforms


def random_frames(b, n):
    """Random rigid frames: rotations with det +1 and translations."""
    q, r = torch.linalg.qr(torch.randn(b, n, 3, 3))
    q = q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1)).unsqueeze(-2)
    q[torch.det(q) < 0] *= -1
    return q.contiguous(), torch.randn(b, n, 3) * 3


def af2_outer_mean(cfg, parity=False):
    af = alphafold2_classes()
    m = af["OuterMean"](cfg["dim"], hidden_dim=cfg["hidden_dim"])
    if parity:
        perturb_extras(m)

    def fwd(m, x, *_):
        mask = random_mask(*x.shape[:3]) if cfg["mask"] else None
        out = m(x, mask=mask)
        return {"outputs": (out,), "inputs": {"mask": mask.to(torch.uint8)} if mask is not None else {}}

    return m, fwd


def af2_evoformer(cfg, parity=False):
    af = alphafold2_classes()
    m = af["EvoformerBlock"](
        dim=cfg["dim"], seq_len=cfg["shape"][1], heads=cfg["heads"], dim_head=cfg["dim_head"],
        attn_dropout=0.0, ff_dropout=0.0, global_column_attn=cfg["global_column_attn"],
    )
    if parity:
        perturb_extras(m, std=0.1)  # output projections, gates and transitions start at zero / identity

    def fwd(m, x, *_):
        b, n, _, d = x.shape
        msa = torch.randn(b, cfg["msa_rows"], n, d)
        mask = random_mask(b, n, n) if cfg["mask"] else None
        msa_mask = random_mask(b, cfg["msa_rows"], n) if cfg["mask"] else None
        x_out, m_out, *_ = m((x, msa, mask, msa_mask))
        inputs = {"msa": msa}
        if mask is not None:
            inputs.update(mask=mask.to(torch.uint8), msa_mask=msa_mask.to(torch.uint8))
        return {"outputs": (x_out, m_out), "inputs": inputs}

    return m, fwd


def ipa_block(cfg, parity=False):
    from invariant_point_attention import IPABlock

    m = IPABlock(
        dim=cfg["dim"], heads=cfg["heads"], post_norm=cfg["post_norm"], scalar_key_dim=8, scalar_value_dim=8,
        point_key_dim=4, point_value_dim=4, pairwise_repr_dim=cfg["pairwise_repr_dim"],
    )
    if parity:
        perturb_extras(m)

    def fwd(m, x, mask, *_):
        b, n, _ = x.shape
        rot, trans = random_frames(b, n)
        pair = torch.randn(b, n, n, cfg["pairwise_repr_dim"])
        out = m(x, pairwise_repr=pair, rotations=rot, translations=trans, mask=mask)
        return {"outputs": (out,), "inputs": {"rotations": rot, "translations": trans, "pairwise": pair}}

    return m, fwd


def ipa_transformer(cfg, parity=False):
    install_pytorch3d_stand_in()
    from invariant_point_attention import IPATransformer

    m = IPATransformer(
        dim=cfg["dim"], depth=cfg["depth"], predict_points=cfg["predict_points"], heads=cfg["heads"],
        scalar_key_dim=8, scalar_value_dim=8, point_key_dim=4, point_value_dim=4,
        pairwise_repr_dim=cfg["pairwise_repr_dim"],
    )
    if parity:
        perturb_extras(m)

    def fwd(m, x, *_):
        b, n, _ = x.shape
        pair = torch.randn(b, n, n, cfg["pairwise_repr_dim"])
        out = m(x, pairwise_repr=pair)
        return {"outputs": out if isinstance(out, tuple) else (out,), "inputs": {"pairwise": pair}}

    return m, fwd


BUILDERS = {
    "mha": x_transformers_attention,
    "memory_efficient": memory_efficient,
    "linear": linear_attention,
    "performer": performer,
    "linformer": linformer,
    "nystrom": nystrom,
    "local_mha": local_mha,
    "fastformer": fastformer,
    "memory_compressed": memory_compressed,
    "rela": rela,
    "axial": axial,
    "isab": isab,
    "bidirectional": bidirectional,
    "segformer": segformer,
    "timesformer": timesformer,
    "gau": flash_gau,
    "flash": flash,
    "long_short": long_short,
    "h_transformer": h_transformer,
    "agent": agent,
    "taylor": taylor,
    "infini": infini,
    "perceiver": perceiver,
    "perceiver_ar": perceiver_ar,
    "sinkhorn": sinkhorn,
    "routing": routing,
    "reformer": reformer,
    "nsa": nsa,
    "block_recurrent": block_recurrent,
    "af2_axial": af2_axial,
    "af2_triangle_mult": af2_triangle_mult,
    "ipa": ipa,
    "af2_outer_mean": af2_outer_mean,
    "af2_evoformer": af2_evoformer,
    "ipa_block": ipa_block,
    "ipa_transformer": ipa_transformer,
}
