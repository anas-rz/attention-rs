"""Generate parity fixtures from lucidrains' PyTorch implementations.

Each case writes `fixtures/<name>.safetensors` with:
  * `model.<param>`  - the module's state_dict (lucidrains parameter names)
  * `x`, `mask`, `context`, `context_mask` - inputs (masks as uint8, 1 = keep)
  * `output`         - the PyTorch module's output
  * metadata `config` - JSON describing which Rust module to build and how

Run:  parity/.venv/bin/python parity/generate.py
"""

import json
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


# The builders live in the bridge package (python/attention_rs_bridge), shared with the Python side of
# the bundle format and the benchmarks. `parity=True` turns on the test-only perturbations.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from attention_rs_bridge.builders import BUILDERS  # noqa: E402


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
    module, fwd = BUILDERS[cfg["module"]](cfg, parity=True)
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


# ---------------------------------------------------------------------------- bridge bundles
# The user path end to end: `attention_rs_bridge.SelfAttention(config)` (not the parity builders'
# forward functions), saved with `save_bundle` and loaded in Rust with `Bundle::load` (tests/bridge.rs).
# One case per sequence module, plus the ones whose positional helpers are attached submodules.
BRIDGE_CASES = [
    "mha", "mha_causal_rotary_gqa", "mha_t5_bias", "memory_efficient", "linear", "performer_causal",
    "linformer", "nystrom", "local_mha_causal", "fastformer", "memory_compressed", "rela", "gau", "flash",
    "long_short", "h_transformer", "agent", "taylor", "infini", "perceiver_self", "sinkhorn",
    "routing_causal_local_rotary_mem", "reformer_full_attn", "nsa", "block_recurrent",
]


def generate_bridge(name, seed):
    from attention_rs_bridge import NO_MASK_MODULES, SelfAttention, load_bundle, save_bundle
    from attention_rs_bridge.builders import perturb_extras

    cfg = dict(CASES[name])
    torch.manual_seed(seed)
    layer = SelfAttention(cfg)
    perturb_extras(layer, std=0.1)  # move zero- or identity-initialised parameters off their start
    layer.eval()
    x = torch.randn(BATCH, cfg["n"], cfg["dim"])
    mask = None
    if cfg["masked_tail"] and cfg["module"] not in NO_MASK_MODULES:
        mask = make_mask(cfg["n"], cfg["masked_tail"])
    with torch.no_grad():
        out = layer(x, mask)
    tensors = {"x": x, "output": out}
    if mask is not None:
        tensors["mask"] = mask.to(torch.uint8)
    path = FIXTURES / f"bridge_{name}.safetensors"
    save_bundle(path, layer, cfg, tensors=tensors)

    # Round trip on the Python side: a fresh layer loads the bundle (strictly) and gives the same output.
    state, cfg_back, _ = load_bundle(path)
    fresh = SelfAttention(cfg_back)
    fresh.load_state_dict(state)
    fresh.eval()
    with torch.no_grad():
        again = fresh(x, mask)
    assert torch.equal(again, out), f"{name}: load_bundle round trip changed the output"
    print(f"bridge_{name:22s} out={tuple(out.shape)} |out|max={out.abs().max():.3f}")


def main():
    FIXTURES.mkdir(exist_ok=True)
    only = set(sys.argv[1:])
    for seed, (name, cfg) in enumerate(CASES.items()):
        if not only or name in only:
            generate(name, cfg, seed)
    for seed, name in enumerate(BRIDGE_CASES):
        if not only or f"bridge_{name}" in only:
            generate_bridge(name, 1000 + seed)


if __name__ == "__main__":
    main()
