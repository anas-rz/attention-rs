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


def x_transformers_attention(cfg):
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
    if cfg.get("perturb"):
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


class DropCacheKey(torch.nn.Module):
    """Several lucidrains packages pass `cache_key=` to rotary-embedding-torch, which 0.9 removed."""

    def __init__(self, rot):
        super().__init__()
        self.rot = rot

    def forward(self, t, cache_key=None):
        return self.rot(t)


def fastformer(cfg):
    from fast_transformer_pytorch.fast_transformer_pytorch import FastAttention
    from rotary_embedding_torch import RotaryEmbedding

    kw = dict(max_seq_len=cfg["n"], pos_emb=DropCacheKey(RotaryEmbedding(cfg["dim_head"] // 2))) if cfg["rotary"] else {}
    m = FastAttention(cfg["dim"], heads=cfg["heads"], dim_head=cfg["dim_head"], **kw)
    # With default init the pooling logits are tiny and the pooling is nearly uniform, which hides
    # mistakes in what gets pooled. Make the pooling selective.
    perturb_extras(m, std=1.5)

    def fwd(m, x, mask, *_):
        # The PyTorch module requires a mask; all-ones is the same as no mask.
        mask = mask if mask is not None else torch.ones(x.shape[:2], dtype=torch.bool)
        return m(x, mask=mask)

    return m, fwd


def memory_compressed(cfg):
    from memory_compressed_attention import MemoryCompressedAttention

    m = MemoryCompressedAttention(
        cfg["dim"], heads=cfg["heads"], causal=cfg["causal"], compression_factor=cfg["compression_factor"],
    )
    perturb_extras(m)  # null_k / null_v start at zero
    return m, lambda m, x, mask, *_: m(x, input_mask=mask)


def rela(cfg):
    from rela_transformer.rela_transformer import ReLA

    m = ReLA(
        dim=cfg["dim"], causal=cfg["causal"], dim_head=cfg["dim_head"], heads=cfg["heads"],
        num_memory_kv=cfg["num_memory_kv"], relu_squared=cfg["relu_squared"],
    )
    perturb_extras(m)  # gated RMSNorm weights start at one
    return m, lambda m, x, mask, *_: m(x, mask=mask)


def axial(cfg):
    from axial_attention import AxialAttention

    m = AxialAttention(
        dim=cfg["dim"], num_dimensions=cfg["num_dimensions"], heads=cfg["heads"],
        dim_index=cfg["dim_index"], sum_axial_out=cfg["sum_axial_out"],
    )
    return m, lambda m, x, *_: m(x)


def isab(cfg):
    from isab_pytorch import ISAB

    m = ISAB(
        dim=cfg["dim"], heads=cfg["heads"], num_latents=cfg.get("num_latents"),
        latent_self_attend=cfg["latent_self_attend"], inverted_attention=cfg["inverted_attention"],
    )
    # `context` carries externally supplied latents (saved as `latents`) when num_latents is None.
    return m, lambda m, x, mask, latents, _: m(x, latents=latents, mask=mask)


def bidirectional(cfg):
    from bidirectional_cross_attention import BidirectionalCrossAttention

    m = BidirectionalCrossAttention(
        dim=cfg["dim"], heads=cfg["heads"], dim_head=cfg["dim_head"], context_dim=cfg.get("context_dim"),
        talking_heads=cfg["talking_heads"], prenorm=cfg["prenorm"],
    )
    if cfg["prenorm"]:
        perturb_extras(m)  # RMSNorm weights start at one
    return m, lambda m, x, mask, context, context_mask: m(x, context, mask=mask, context_mask=context_mask)


def segformer(cfg):
    from segformer_pytorch.segformer_pytorch import EfficientSelfAttention

    m = EfficientSelfAttention(dim=cfg["dim"], heads=cfg["heads"], reduction_ratio=cfg["reduction_ratio"])
    return m, lambda m, x, *_: m(x)


def timesformer(cfg):
    from timesformer_pytorch.timesformer_pytorch import Attention

    m = Attention(cfg["dim"], dim_head=cfg["dim_head"], heads=cfg["heads"])
    frames = cfg["frames"]
    patches = (cfg["n"] - 1) // frames

    def fwd(m, x, *_):
        if cfg["axis"] == "time":
            return m(x, "b (f n) d", "(b n) f d", n=patches)
        return m(x, "b (f n) d", "(b f) n d", f=frames)

    return m, fwd


def flash_gau(cfg):
    import torch.nn as nn
    from flash_pytorch.flash_pytorch import GAU, ScaleNorm

    m = GAU(
        dim=cfg["dim"], query_key_dim=cfg["query_key_dim"], expansion_factor=2.0,
        add_residual=cfg["add_residual"], causal=cfg["causal"], laplace_attn_fn=cfg["laplace"],
        norm_klass=ScaleNorm if cfg["norm"] == "scale" else nn.LayerNorm,
    )
    perturb_extras(m, std=0.5, only=("offsetscale",))  # gammas start at N(0, 0.02)
    return m, lambda m, x, mask, *_: m(x, mask=mask)


def flash(cfg):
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
    perturb_extras(m, std=0.5, only=("qk_offset_scale",))  # gammas start at N(0, 0.02)
    return m, lambda m, x, mask, *_: m(x, mask=mask)


def long_short(cfg):
    from long_short_transformer.long_short_transformer import LongShortAttention
    from rotary_embedding_torch import RotaryEmbedding

    m = LongShortAttention(
        dim=cfg["dim"], heads=cfg["heads"], dim_head=cfg["dim_head"], causal=cfg["causal"],
        window_size=cfg["window_size"], segment_size=cfg["segment_size"], r=cfg["r"],
        pos_emb=DropCacheKey(RotaryEmbedding(cfg["dim_head"])),
    )
    perturb_extras(m)  # LayerNorms start at identity
    return m, lambda m, x, mask, *_: m(x, mask=mask)


def h_transformer(cfg):
    from h_transformer_1d.h_transformer_1d import HAttention1D
    from rotary_embedding_torch import RotaryEmbedding

    m = HAttention1D(
        cfg["dim"], heads=cfg["heads"], dim_head=cfg["dim_head"], block_size=cfg["block_size"],
        pos_emb=RotaryEmbedding(cfg["dim_head"]) if cfg["rotary"] else None,
    )
    return m, lambda m, x, mask, *_: m(x, mask=mask)


def agent(cfg):
    from agent_attention_pytorch import AgentSelfAttention

    m = AgentSelfAttention(
        cfg["dim"], num_agent_tokens=cfg["num_agent_tokens"], dim_head=cfg["dim_head"],
        heads=cfg["heads"], talking_heads=cfg["talking_heads"], gate=cfg["gate"],
    )
    perturb_extras(m, std=1.0)  # agent tokens start at N(0, 0.02)
    return m, lambda m, x, mask, *_: m(x, mask=mask, return_agent_tokens=True)


def taylor(cfg):
    from taylor_series_linear_attention import TaylorSeriesLinearAttn

    m = TaylorSeriesLinearAttn(
        cfg["dim"], dim_head=cfg["dim_head"], heads=cfg["heads"], one_headed_kv=cfg["one_headed_kv"],
        rotary_emb=cfg["rotary_emb"], gate_value_heads=cfg["gate_value_heads"], prenorm=cfg["prenorm"],
        shift_tokens=cfg["shift_tokens"], remove_even_power_dups=cfg["remove_even_power_dups"],
    )
    if cfg["prenorm"]:
        perturb_extras(m)
    return m, lambda m, x, mask, *_: m(x, mask=mask)


def infini(cfg):
    from infini_transformer_pytorch.infini_transformer import CausalAttention

    m = CausalAttention(
        cfg["dim"], dim_head=cfg["dim_head"], heads=cfg["heads"],
        use_mem_delta_rule=cfg["use_mem_delta_rule"], learned_delta_update=cfg["learned_delta_update"],
    )
    perturb_extras(m)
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


def perceiver(cfg):
    from perceiver_pytorch.perceiver_pytorch import Attention, PreNorm

    attn = Attention(
        cfg["dim"], cfg.get("dim_context"), heads=cfg["heads"], dim_head=cfg["dim_head"],
        queries_contribute_kv=cfg["queries_contribute_kv"],
    )
    m = PreNorm(cfg["dim"], attn, context_dim=cfg.get("dim_context")) if cfg["prenorm"] else attn
    perturb_extras(m, only=("norm",))  # LayerNorms start at identity

    def fwd(m, x, mask, context, context_mask):
        if context is not None:
            return m(x, context=context, mask=context_mask, inverted_attention=cfg["inverted"])
        return m(x, mask=mask, inverted_attention=cfg["inverted"])

    return m, fwd


def perceiver_ar(cfg):
    from perceiver_ar_pytorch.perceiver_ar_pytorch import CausalPrefixAttention, RotaryEmbedding

    m = CausalPrefixAttention(dim=cfg["dim"], dim_head=cfg["dim_head"], heads=cfg["heads"])
    perturb_extras(m, only=("norm",))
    # PerceiverAR's rotary: max(32, dim_head // 2) dims over the full (prefix + query) length.
    rotary = RotaryEmbedding(max(32, cfg["dim_head"] // 2))

    def fwd(m, x, mask, context, context_mask):
        pos = rotary(context.shape[1] + x.shape[1], device=x.device)
        return m(x, context, context_mask=context_mask, rotary_pos_emb=pos)

    return m, fwd


def sinkhorn(cfg):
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


def routing(cfg):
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

    def fwd(m, x, mask, *_):
        out, _loss = m(x, input_mask=mask, pos_emb=pos(x) if pos is not None else None)
        return out

    return m, fwd


def reformer(cfg):
    import reformer_pytorch.reformer_pytorch as rp

    m = rp.LSHSelfAttention(
        cfg["dim"], heads=cfg["heads"], dim_head=cfg["dim_head"], bucket_size=cfg["bucket_size"],
        n_hashes=cfg["n_hashes"], causal=cfg["causal"], random_rotations_per_head=cfg["rotations_per_head"],
        attend_across_buckets=cfg["attend_across_buckets"], num_mem_kv=cfg["num_mem_kv"],
        one_value_head=cfg["one_value_head"], use_full_attn=cfg["use_full_attn"],
    )
    pos = rp.FixedPositionalEmbedding(cfg["dim_head"]) if cfg["rotary"] else None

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


def nsa(cfg):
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
    perturb_extras(m, std=0.5, only=("compress_mem_kv", "intrablock_positions", "to_strategy_combine", "norm"))
    return m, lambda m, x, *_: m(x)


def block_recurrent(cfg):
    import block_recurrent_transformer_pytorch.block_recurrent_transformer_pytorch as brt

    w = cfg["block_width"]
    m = brt.AttentionBlock(
        cfg["dim"], block_width=w, dim_head=cfg["dim_head"], heads=cfg["heads"],
        qk_rmsnorm=cfg["qk_rmsnorm"], num_state_vectors=cfg["num_state_vectors"],
    )
    perturb_extras(m)  # LayerNorm gammas and QK-norm scales start at one
    rotary = brt.RotaryEmbedding(cfg["dim_head"], width=2 * w, scale_base=cfg["xpos_scale_base"])
    mem_manager = brt.MemoryManager(cfg["dim_head"], layers=1, mem_lengths=w)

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


def af2_axial(cfg):
    af = alphafold2_classes()
    m = af["AxialAttention"](
        dim=cfg["dim"], heads=cfg["heads"], dim_head=cfg["dim_head"], row_attn=cfg["row_attn"],
        col_attn=not cfg["row_attn"], accept_edges=cfg["accept_edges"], global_query_attn=cfg["global_query_attn"],
    )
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


def af2_triangle_mult(cfg):
    af = alphafold2_classes()
    m = af["TriangleMultiplicativeModule"](dim=cfg["dim"], hidden_dim=cfg["hidden_dim"], mix=cfg["mix"])
    perturb_extras(m)  # gates start at weight 0 / bias 1

    def fwd(m, x, *_):
        mask = random_mask(*x.shape[:3]) if cfg["mask"] else None
        out = m(x, mask=mask)
        return {"outputs": (out,), "inputs": {"mask": mask.to(torch.uint8)} if mask is not None else {}}

    return m, fwd


def ipa(cfg):
    from invariant_point_attention import InvariantPointAttention

    m = InvariantPointAttention(
        dim=cfg["dim"], heads=cfg["heads"], scalar_key_dim=cfg["scalar_key_dim"],
        scalar_value_dim=cfg["scalar_value_dim"], point_key_dim=cfg["point_key_dim"],
        point_value_dim=cfg["point_value_dim"], pairwise_repr_dim=cfg.get("pairwise_repr_dim"),
        require_pairwise_repr=cfg["pairwise"],
    )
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


def af2_outer_mean(cfg):
    af = alphafold2_classes()
    m = af["OuterMean"](cfg["dim"], hidden_dim=cfg["hidden_dim"])
    perturb_extras(m)

    def fwd(m, x, *_):
        mask = random_mask(*x.shape[:3]) if cfg["mask"] else None
        out = m(x, mask=mask)
        return {"outputs": (out,), "inputs": {"mask": mask.to(torch.uint8)} if mask is not None else {}}

    return m, fwd


def af2_evoformer(cfg):
    af = alphafold2_classes()
    m = af["EvoformerBlock"](
        dim=cfg["dim"], seq_len=cfg["shape"][1], heads=cfg["heads"], dim_head=cfg["dim_head"],
        attn_dropout=0.0, ff_dropout=0.0, global_column_attn=cfg["global_column_attn"],
    )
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


def ipa_block(cfg):
    from invariant_point_attention import IPABlock

    m = IPABlock(
        dim=cfg["dim"], heads=cfg["heads"], post_norm=cfg["post_norm"], scalar_key_dim=8, scalar_value_dim=8,
        point_key_dim=4, point_value_dim=4, pairwise_repr_dim=cfg["pairwise_repr_dim"],
    )
    perturb_extras(m)

    def fwd(m, x, mask, *_):
        b, n, _ = x.shape
        rot, trans = random_frames(b, n)
        pair = torch.randn(b, n, n, cfg["pairwise_repr_dim"])
        out = m(x, pairwise_repr=pair, rotations=rot, translations=trans, mask=mask)
        return {"outputs": (out,), "inputs": {"rotations": rot, "translations": trans, "pairwise": pair}}

    return m, fwd


def ipa_transformer(cfg):
    install_pytorch3d_stand_in()
    from invariant_point_attention import IPATransformer

    m = IPATransformer(
        dim=cfg["dim"], depth=cfg["depth"], predict_points=cfg["predict_points"], heads=cfg["heads"],
        scalar_key_dim=8, scalar_value_dim=8, point_key_dim=4, point_value_dim=4,
        pairwise_repr_dim=cfg["pairwise_repr_dim"],
    )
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

# ---------------------------------------------------------------------------- cases
# `n` = sequence length, `masked_tail` = masked positions at the end of batch item 1 (0 = no mask).
# `masked_range = [start, end]` also masks a middle range of batch item 1.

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
    "mha_t5_bias": dict(module="mha", n=24, masked_tail=5, causal=False, rel_pos=dict(kind="t5", num_buckets=8, max_distance=16), **H),
    "mha_t5_bias_causal_mem": dict(module="mha", n=40, masked_tail=0, causal=True, rel_pos=dict(kind="t5", num_buckets=12, max_distance=20), xt=dict(num_mem_kv=2), **H),
    "mha_dynamic_bias": dict(module="mha", n=24, masked_tail=5, causal=True, rel_pos=dict(kind="dynamic", dim=8, depth=2, log_distance=False, norm=False), **H),
    "mha_dynamic_bias_log_norm": dict(module="mha", n=24, masked_tail=0, causal=False, kv_heads=2, perturb=True, rel_pos=dict(kind="dynamic", dim=8, depth=3, log_distance=True, norm=True), **H),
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
    # fast-transformer-pytorch (Fastformer)
    "fastformer": dict(module="fastformer", n=30, masked_tail=6, rotary=False, **H),
    "fastformer_rotary": dict(module="fastformer", n=30, masked_tail=0, rotary=True, **H),
    # memory-compressed-attention (masks are not compared: the upstream key mask is inverted)
    "memory_compressed": dict(module="memory_compressed", n=31, masked_tail=0, causal=False, compression_factor=3, dim=DIM, heads=4),
    "memory_compressed_causal": dict(module="memory_compressed", n=31, masked_tail=0, causal=True, compression_factor=4, dim=DIM, heads=4),
    # rela-transformer
    "rela": dict(module="rela", n=24, masked_tail=5, causal=False, num_memory_kv=0, relu_squared=False, **H),
    "rela_causal_mem_squared": dict(module="rela", n=24, masked_tail=0, causal=True, num_memory_kv=3, relu_squared=True, **H),
    # axial-attention (`shape` = full input shape)
    "axial_2d": dict(module="axial", shape=[2, 5, 6, DIM], masked_tail=0, num_dimensions=2, dim_index=-1, sum_axial_out=True, dim=DIM, heads=4),
    "axial_2d_channels_first": dict(module="axial", shape=[2, DIM, 5, 6], masked_tail=0, num_dimensions=2, dim_index=1, sum_axial_out=True, dim=DIM, heads=4),
    "axial_3d_sequential": dict(module="axial", shape=[2, 3, 4, 5, DIM], masked_tail=0, num_dimensions=3, dim_index=-1, sum_axial_out=False, dim=DIM, heads=4),
    # isab-pytorch (ISAB's inner attentions always use dim_head = 64)
    "isab": dict(module="isab", n=20, masked_tail=4, num_latents=5, latent_self_attend=False, inverted_attention=False, dim=DIM, heads=4),
    "isab_self_attend_inverted": dict(module="isab", n=20, masked_tail=4, num_latents=6, latent_self_attend=True, inverted_attention=True, dim=DIM, heads=4),
    "isab_external_latents": dict(module="isab", n=20, masked_tail=0, latents_len=7, latent_self_attend=False, inverted_attention=True, dim=DIM, heads=4),
    # bidirectional-cross-attention
    "bidirectional": dict(module="bidirectional", n=12, masked_tail=3, context_len=17, context_masked_tail=4, talking_heads=False, prenorm=False, **H),
    "bidirectional_talking_prenorm": dict(module="bidirectional", n=12, masked_tail=0, context_len=9, context_dim=24, dim_context=24, talking_heads=True, prenorm=True, **H),
    # segformer-pytorch (`shape` is (b, c, h, w))
    "segformer": dict(module="segformer", shape=[2, DIM, 6, 8], masked_tail=0, reduction_ratio=2, dim=DIM, heads=4),
    "segformer_uneven": dict(module="segformer", shape=[2, DIM, 7, 8], masked_tail=0, reduction_ratio=3, dim=DIM, heads=2),
    # TimeSformer-pytorch divided attention: n = 1 (cls) + frames * patches
    "timesformer_time": dict(module="timesformer", n=1 + 3 * 5, masked_tail=0, frames=3, axis="time", **H),
    "timesformer_space": dict(module="timesformer", n=1 + 3 * 5, masked_tail=0, frames=3, axis="space", **H),
    # FLASH-pytorch. `subtract_input`: compare out - x, since both layers add their input back.
    "gau": dict(module="gau", n=20, masked_tail=5, query_key_dim=16, add_residual=True, causal=False, laplace=False, norm="layer", subtract_input=True, dim=DIM, heads=1),
    "gau_causal_laplace_scalenorm": dict(module="gau", n=20, masked_tail=0, query_key_dim=16, add_residual=False, causal=True, laplace=True, norm="scale", dim=DIM, heads=1),
    "flash": dict(module="flash", n=30, masked_tail=5, group_size=8, query_key_dim=16, causal=False, norm="layer", shift_tokens=False, laplace=False, reduce_group=True, subtract_input=True, dim=DIM, heads=1),
    "flash_causal_rotary_shift": dict(module="flash", n=30, masked_tail=0, group_size=8, query_key_dim=16, rotary_dim=16, causal=True, norm="layer", shift_tokens=True, laplace=False, reduce_group=True, subtract_input=True, dim=DIM, heads=1),
    "flash_per_group_laplace_scalenorm": dict(module="flash", n=24, masked_tail=3, group_size=8, query_key_dim=16, causal=False, norm="scale", shift_tokens=False, laplace=True, reduce_group=False, subtract_input=True, dim=DIM, heads=1),
    # long-short-transformer
    # Non-causal masks only work upstream with one head (the mask isn't repeated across heads).
    "long_short": dict(module="long_short", n=28, masked_tail=5, causal=False, window_size=8, segment_size=4, r=2, dim=DIM, heads=1, dim_head=16),
    "long_short_heads": dict(module="long_short", n=32, masked_tail=0, causal=False, window_size=8, segment_size=4, r=3, **H),
    # Causal only works upstream with r = 1 (its segment mask has one column per segment).
    "long_short_causal": dict(module="long_short", n=30, masked_tail=3, causal=True, window_size=8, segment_size=4, r=1, **H),
    # h-transformer-1d (non-causal HAttention1D)
    "h_transformer": dict(module="h_transformer", n=30, masked_tail=5, block_size=4, rotary=False, **H),
    "h_transformer_levels_rotary": dict(module="h_transformer", n=60, masked_tail=7, block_size=4, rotary=True, **H),
    # agent-attention-pytorch (second output: the gathered agent tokens)
    "agent": dict(module="agent", n=20, masked_tail=5, num_agent_tokens=6, talking_heads=True, gate=True, **H),
    "agent_plain": dict(module="agent", n=20, masked_tail=0, num_agent_tokens=3, talking_heads=False, gate=False, **H),
    # taylor-series-linear-attention (non-causal: the causal path needs the CUDA fast-transformers kernel)
    "taylor": dict(module="taylor", n=20, masked_tail=5, one_headed_kv=False, rotary_emb=False, gate_value_heads=False, prenorm=False, shift_tokens=False, remove_even_power_dups=False, dim=DIM, heads=4, dim_head=4),
    "taylor_all_options": dict(module="taylor", n=20, masked_tail=5, one_headed_kv=True, rotary_emb=True, gate_value_heads=True, prenorm=True, shift_tokens=True, remove_even_power_dups=True, dim=DIM, heads=4, dim_head=4),
    # x-transformers multi-latent attention (DeepSeek MLA)
    "mha_mla": dict(module="mha", n=24, masked_tail=5, causal=True, rotary_dim=4, perturb=True, xt=dict(use_latent_q=True, dim_latent_q=16, use_latent_kv=True, dim_latent_kv=12, latent_rope_subheads=1), **H),
    "mha_mla_kv_qk_norm_mem": dict(module="mha", n=24, masked_tail=0, causal=False, perturb=True, xt=dict(use_latent_kv=True, dim_latent_kv=16, qk_norm=True, num_mem_kv=2), **H),
    "mha_mla_two_rope_heads": dict(module="mha", n=24, masked_tail=4, causal=False, rotary_dim=8, perturb=True, xt=dict(use_latent_kv=True, dim_latent_kv=10, latent_rope_subheads=2), **H),
    # infini-transformer-pytorch (segments of `segment_len`; outputs: segment outputs, memory kv, memory norm)
    "infini": dict(module="infini", n=24, masked_tail=0, segment_len=8, use_mem_delta_rule=False, learned_delta_update=False, **H),
    "infini_delta_rule": dict(module="infini", n=24, masked_tail=0, segment_len=8, use_mem_delta_rule=True, learned_delta_update=False, **H),
    "infini_learned_update": dict(module="infini", n=20, masked_tail=0, segment_len=8, use_mem_delta_rule=False, learned_delta_update=True, **H),
    "infini_delta_learned": dict(module="infini", n=24, masked_tail=0, segment_len=6, use_mem_delta_rule=True, learned_delta_update=True, **H),
    # perceiver-pytorch PreNorm(Attention): `n` latents cross-attending to a `context_len` input
    "perceiver_cross": dict(module="perceiver", n=6, masked_tail=0, context_len=20, dim_context=24, context_masked_tail=5, queries_contribute_kv=False, inverted=False, prenorm=True, dim=DIM, heads=2, dim_head=16),
    "perceiver_cross_inverted_qkv": dict(module="perceiver", n=6, masked_tail=0, context_len=20, dim_context=DIM, context_masked_tail=5, queries_contribute_kv=True, inverted=True, prenorm=True, dim=DIM, heads=2, dim_head=16),
    "perceiver_self": dict(module="perceiver", n=20, masked_tail=4, queries_contribute_kv=False, inverted=False, prenorm=False, **H),
    # perceiver-ar-pytorch CausalPrefixAttention: `n` queries after a `context_len` prefix
    "perceiver_ar": dict(module="perceiver_ar", n=12, masked_tail=0, context_len=20, context_masked_tail=6, dim=DIM, heads=4, dim_head=32),
    "perceiver_ar_partial_rotary": dict(module="perceiver_ar", n=10, masked_tail=0, context_len=16, dim=DIM, heads=2, dim_head=64),
    # sinkhorn-transformer (non-permutative / differentiable top-k mode; inputs of length max_seq_len)
    "sinkhorn": dict(module="sinkhorn", causal=False, n=32, masked_tail=5, bucket_size=8, n_top_buckets=1, n_sortcut=0, simple_sort_net=False, n_local_attn_heads=0, **H),
    "sinkhorn_top2_local_heads": dict(module="sinkhorn", causal=False, n=32, masked_tail=3, bucket_size=4, n_top_buckets=2, n_sortcut=0, simple_sort_net=False, n_local_attn_heads=2, **H),
    "sinkhorn_sortcut_kv_bucket": dict(module="sinkhorn", causal=False, n=32, masked_tail=5, bucket_size=8, n_top_buckets=1, n_sortcut=2, simple_sort_net=False, n_local_attn_heads=0, kv_bucket_size=4, **H),
    # The simple sort net's ReLU makes exact-zero ties likely after the first pick, and torch.topk breaks
    # ties at an unspecified index, so this case picks one bucket.
    "sinkhorn_simple_sort": dict(module="sinkhorn", causal=False, n=32, masked_tail=0, bucket_size=4, n_top_buckets=1, n_sortcut=0, simple_sort_net=True, n_local_attn_heads=0, **H),
    # Causal masks only line up upstream with n_top_buckets = 2 (it always pads two null buckets).
    # Masks a middle range: with causal attention, masked tail buckets are never anyone's past.
    "sinkhorn_causal": dict(module="sinkhorn", causal=True, n=32, masked_tail=0, masked_range=[9, 15], bucket_size=4, n_top_buckets=2, n_sortcut=0, simple_sort_net=False, n_local_attn_heads=0, **H),
    "sinkhorn_causal_simple_local": dict(module="sinkhorn", causal=True, n=32, masked_tail=0, bucket_size=4, n_top_buckets=1, n_sortcut=0, simple_sort_net=True, n_local_attn_heads=1, **H),
    # routing-transformer SelfAttention (k-means centroids fixed; clusters = n / window_size)
    "routing": dict(module="routing", n=32, masked_tail=5, causal=False, window_size=8, local_attn_heads=0, shared_qk=False, rotary=False, **H),
    "routing_causal_local_rotary_mem": dict(module="routing", n=32, masked_tail=0, masked_range=[6, 11], causal=True, window_size=8, local_attn_heads=2, local_attn_window_size=8, num_mem_kv=2, shared_qk=False, rotary=True, **H),
    "routing_shared_qk": dict(module="routing", n=32, masked_tail=4, causal=False, window_size=4, local_attn_heads=0, shared_qk=True, rotary=True, **H),
    "routing_causal_shared_qk_local": dict(module="routing", n=32, masked_tail=0, causal=True, window_size=8, local_attn_heads=1, local_attn_window_size=4, local_attn_radius_blocks=2, shared_qk=True, rotary=False, **H),
    # reformer-pytorch LSHSelfAttention (the hash rotations torch draws are saved as an input)
    "reformer": dict(module="reformer", n=32, masked_tail=5, causal=False, bucket_size=4, n_hashes=2, rotations_per_head=False, attend_across_buckets=True, num_mem_kv=0, one_value_head=False, use_full_attn=False, rotary=False, **H),
    "reformer_causal_rotary_per_head": dict(module="reformer", n=32, masked_tail=0, causal=True, bucket_size=4, n_hashes=3, rotations_per_head=True, attend_across_buckets=True, num_mem_kv=0, one_value_head=False, use_full_attn=False, rotary=True, masked_range=[6, 11], **H),
    "reformer_mem_one_value_no_cross": dict(module="reformer", n=28, masked_tail=4, causal=False, bucket_size=4, n_hashes=2, rotations_per_head=False, attend_across_buckets=False, num_mem_kv=4, one_value_head=True, use_full_attn=False, rotary=False, **H),
    "reformer_causal_mem": dict(module="reformer", n=30, masked_tail=0, causal=True, bucket_size=4, n_hashes=2, rotations_per_head=False, attend_across_buckets=True, num_mem_kv=2, one_value_head=False, use_full_attn=False, rotary=True, **H),
    "reformer_full_attn": dict(module="reformer", n=12, masked_tail=3, causal=True, bucket_size=4, n_hashes=2, rotations_per_head=False, attend_across_buckets=True, num_mem_kv=2, one_value_head=False, use_full_attn=True, rotary=False, **H),
    # native-sparse-attention-pytorch SparseAttention (pure-PyTorch path)
    "nsa": dict(module="nsa", n=32, masked_tail=0, causal=False, sliding_window_size=8, compress_block_size=4, compress_block_sliding_stride=4, selection_block_size=4, num_selected_blocks=2, **H),
    "nsa_causal_gqa_overlap_diff_topk": dict(module="nsa", n=32, masked_tail=0, causal=True, kv_heads=2, sliding_window_size=8, compress_block_size=8, compress_block_sliding_stride=4, selection_block_size=8, num_selected_blocks=2, use_diff_topk=True, num_compressed_mem_kv=2, **H),
    "nsa_per_head_padded": dict(module="nsa", n=30, masked_tail=0, causal=False, kv_heads=2, sliding_window_size=10, compress_block_size=4, compress_block_sliding_stride=2, selection_block_size=8, num_selected_blocks=3, share_selected_kv=False, **H),
    "nsa_causal_per_head_padded": dict(module="nsa", n=30, masked_tail=0, causal=True, kv_heads=2, sliding_window_size=10, compress_block_size=4, compress_block_sliding_stride=4, selection_block_size=8, num_selected_blocks=2, share_selected_kv=False, **H),
    "nsa_causal_no_selection": dict(module="nsa", n=24, masked_tail=0, causal=True, sliding_window_size=8, compress_block_size=4, compress_block_sliding_stride=4, selection_block_size=8, num_selected_blocks=0, **H),
    # block-recurrent-transformer-pytorch AttentionBlock, driven block by block like BlockRecurrentTransformer
    # (outputs: block outputs, final XL memories, final states)
    "block_recurrent": dict(module="block_recurrent", n=20, masked_tail=0, block_width=8, num_state_vectors=4, qk_rmsnorm=True, xpos_scale_base=512, **H),
    "block_recurrent_xpos_no_qk_norm": dict(module="block_recurrent", n=16, masked_tail=0, block_width=4, num_state_vectors=3, qk_rmsnorm=False, xpos_scale_base=8, **H),
    "block_recurrent_plain_xl": dict(module="block_recurrent", n=24, masked_tail=0, block_width=8, num_state_vectors=0, qk_rmsnorm=False, xpos_scale_base=16, **H),
    # alphafold2-pytorch AxialAttention (triangle / MSA attention) and TriangleMultiplicativeModule;
    # `shape` = (b, h, w, dim), edges and masks are generated inputs
    "af2_triangle_attn_row": dict(module="af2_axial", shape=[2, 6, 6, DIM], masked_tail=0, row_attn=True, accept_edges=True, global_query_attn=False, mask=True, **H),
    "af2_triangle_attn_col": dict(module="af2_axial", shape=[2, 6, 6, DIM], masked_tail=0, row_attn=False, accept_edges=True, global_query_attn=False, mask=True, **H),
    "af2_msa_row_attn": dict(module="af2_axial", shape=[2, 3, 7, DIM], masked_tail=0, row_attn=True, accept_edges=True, global_query_attn=False, mask=False, **H),
    "af2_msa_col_global_attn": dict(module="af2_axial", shape=[2, 5, 4, DIM], masked_tail=0, row_attn=False, accept_edges=False, global_query_attn=True, mask=True, **H),
    "af2_triangle_mult_outgoing": dict(module="af2_triangle_mult", shape=[2, 6, 6, DIM], masked_tail=0, hidden_dim=24, mix="outgoing", mask=True, dim=DIM, heads=1),
    "af2_triangle_mult_ingoing": dict(module="af2_triangle_mult", shape=[2, 6, 6, DIM], masked_tail=0, hidden_dim=DIM, mix="ingoing", mask=False, dim=DIM, heads=1),
    # invariant-point-attention (random rigid frames are generated inputs)
    "ipa": dict(module="ipa", n=10, masked_tail=3, pairwise=True, pairwise_repr_dim=12, scalar_key_dim=8, scalar_value_dim=8, point_key_dim=4, point_value_dim=3, dim=DIM, heads=4),
    "ipa_no_pairwise": dict(module="ipa", n=10, masked_tail=0, pairwise=False, scalar_key_dim=16, scalar_value_dim=16, point_key_dim=4, point_value_dim=4, dim=DIM, heads=2),
    # alphafold2-pytorch OuterMean (`shape` = MSA) and EvoformerBlock (`shape` = pair; MSA generated);
    # outputs: updated pair (and MSA)
    "af2_outer_mean": dict(module="af2_outer_mean", shape=[2, 3, 5, DIM], masked_tail=0, hidden_dim=16, mask=False, dim=DIM, heads=1),
    "af2_outer_mean_masked": dict(module="af2_outer_mean", shape=[2, 4, 5, DIM], masked_tail=0, hidden_dim=DIM, mask=True, dim=DIM, heads=1),
    "af2_evoformer": dict(module="af2_evoformer", shape=[2, 5, 5, DIM], masked_tail=0, msa_rows=3, global_column_attn=False, mask=True, **H),
    "af2_evoformer_global_column": dict(module="af2_evoformer", shape=[1, 4, 4, DIM], masked_tail=0, msa_rows=2, global_column_attn=True, mask=False, **H),
    # invariant-point-attention IPABlock and IPATransformer (pytorch3d stand-in, see install_pytorch3d_stand_in)
    "ipa_block_post_norm": dict(module="ipa_block", n=8, masked_tail=2, post_norm=True, pairwise_repr_dim=12, dim=DIM, heads=4),
    "ipa_block_pre_norm": dict(module="ipa_block", n=8, masked_tail=0, post_norm=False, pairwise_repr_dim=8, dim=DIM, heads=2),
    "ipa_transformer": dict(module="ipa_transformer", n=7, masked_tail=0, depth=3, predict_points=False, pairwise_repr_dim=8, dim=DIM, heads=2),
    "ipa_transformer_points": dict(module="ipa_transformer", n=7, masked_tail=0, depth=2, predict_points=True, pairwise_repr_dim=8, dim=DIM, heads=2),
}


def generate(name, cfg, seed):
    torch.manual_seed(seed)
    module, fwd = BUILDERS[cfg["module"]](cfg)
    module.eval()

    if "shape" in cfg:
        x = torch.randn(*cfg["shape"])
        mask = None
    else:
        n = cfg["n"]
        x = torch.randn(BATCH, n, cfg["dim"])
        mask = make_mask(n, cfg["masked_tail"]) if cfg["masked_tail"] else None
        if cfg.get("masked_range"):
            # Masked positions in the middle of batch item 1 (`[start, end)`).
            start, end = cfg["masked_range"]
            mask = make_mask(n, 0) if mask is None else mask
            mask[1, start:end] = False
    context = context_mask = None
    if cfg.get("context_len"):
        context = torch.randn(BATCH, cfg["context_len"], cfg.get("dim_context") or cfg["dim"])
        context_mask = make_mask(cfg["context_len"], cfg.get("context_masked_tail", 0))
    latents = None
    if cfg.get("latents_len"):
        latents = torch.randn(cfg["latents_len"], cfg["dim"])
        context = latents

    with torch.no_grad():
        out = fwd(module, x, mask, context, context_mask)
    extra_inputs = {}
    if isinstance(out, dict):  # builders may also return extra inputs (e.g. Reformer's rotations)
        out, extra_inputs = out["outputs"], out["inputs"]
    outs = out if isinstance(out, tuple) else (out,)
    if cfg.get("subtract_input"):
        outs = (outs[0] - x, *outs[1:])

    # candle can't read bool safetensors (e.g. routing-transformer's `initted` buffer).
    tensors = {
        f"model.{k}": (v.to(torch.uint8) if v.dtype == torch.bool else v).contiguous()
        for k, v in module.state_dict().items()
    }
    tensors["x"] = x
    for k, v in extra_inputs.items():
        tensors[k] = v.contiguous()
    for idx, o in enumerate(outs):
        tensors["output" if idx == 0 else f"output{idx + 1}"] = o.contiguous()
    out = outs[0]
    if mask is not None:
        tensors["mask"] = mask.to(torch.uint8)
    if latents is not None:
        tensors["latents"] = latents
    elif context is not None:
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
