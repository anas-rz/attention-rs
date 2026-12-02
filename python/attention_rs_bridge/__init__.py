"""Train attention layers in PyTorch, serve them from Rust with attention-rs.

The two sides share one config format: a dict such as

    {"module": "mha", "dim": 512, "heads": 8, "dim_head": 64, "causal": True, "rotary_dim": 32}

* `SelfAttention(config)` builds the lucidrains PyTorch module for that config, with a
  `forward(x, mask=None)` that computes exactly what Rust's `SelfAttention::forward` computes for
  the same config. Its `state_dict` has the lucidrains parameter names, so it can be nested in any
  model: Rust loads it from the same prefix.
* `save_bundle(path, model, config)` writes a model's weights and its config to one safetensors
  file. On the Rust side, `attention_rs::bundle::Bundle::load` reads it, and
  `Bundle::self_attention()` (or `bundle::build_self_attention`) builds the layer.

The supported modules and their config keys are documented in docs/bridge.md.
"""

import json
import types

import torch
from safetensors.torch import load_file, safe_open, save_file

from .builders import BUILDERS

__all__ = [
    "BUILDERS",
    "SEQUENCE_MODULES",
    "SelfAttention",
    "build_module",
    "load_bundle",
    "save_bundle",
]

FORMAT = "attention-rs-bundle"
VERSION = "1"

# Modules that Rust's `bundle::build_self_attention` builds as a `SelfAttention` (x: (b, n, dim),
# optional (b, n) keep-mask). Keep in sync with `SELF_ATTENTION_MODULES` in src/bundle.rs.
SEQUENCE_MODULES = (
    "mha", "memory_efficient", "linear", "performer", "linformer", "nystrom", "local_mha",
    "fastformer", "memory_compressed", "rela", "gau", "flash", "long_short", "h_transformer",
    "agent", "taylor", "infini", "perceiver", "sinkhorn", "routing", "reformer", "nsa",
    "block_recurrent",
)
# Of those, the ones that take no mask (Rust returns an error when given one).
NO_MASK_MODULES = ("linformer", "nsa", "infini", "block_recurrent")


def build_module(config):
    """The lucidrains PyTorch module for `config` (any module in `BUILDERS`), with its own forward."""
    module, _ = _build(config)
    return module


def _build(config):
    name = config.get("module")
    if name not in BUILDERS:
        raise ValueError(f"unknown module {name!r}; expected one of {sorted(BUILDERS)}")
    return BUILDERS[name](dict(config))


class _Original:
    """Calls the module's own forward; attribute access goes to the module (builders read e.g.
    `m.rel_pos`)."""

    def __init__(self, module, forward):
        object.__setattr__(self, "_module", module)
        object.__setattr__(self, "_forward", forward)

    def __call__(self, *args, **kwargs):
        return self._forward(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._module, name)


def SelfAttention(config):  # noqa: N802 (a factory that reads like a class, as on the Rust side)
    """The lucidrains module for a sequence `config`, with `forward(x, mask=None) -> Tensor` matching
    Rust's `SelfAttention::forward`.

    `x` is `(batch, seq, dim)`; `mask` is an optional `(batch, seq)` keep-mask (bool or 0/1). The
    returned object *is* the lucidrains module (only its forward is replaced), so `state_dict()`
    keys are the ones the Rust port loads, and it can be trained and moved like any module.
    """
    name = config.get("module")
    if name not in SEQUENCE_MODULES:
        raise ValueError(
            f"{name!r} is not a sequence module; use build_module() and the typed Rust API. "
            f"Sequence modules: {', '.join(SEQUENCE_MODULES)}"
        )
    if name == "mha" and config.get("dim_context"):
        raise ValueError("cross-attention (dim_context) is not a self-attention layer; use build_module()")
    module, fwd = _build(config)
    original = _Original(module, type(module).forward.__get__(module))

    def forward(self, x, mask=None):
        if mask is not None:
            if name in NO_MASK_MODULES:
                raise ValueError(f"{name} does not support masks")
            mask = mask.bool()
        out = fwd(original, x, mask, None, None)
        if isinstance(out, dict):
            out = out["outputs"]
        return out[0] if isinstance(out, tuple) else out

    module.forward = types.MethodType(forward, module)
    module.bridge_config = dict(config)
    return module


def save_bundle(path, model, config, tensors=None):
    """Write `model`'s weights (as `model.<name>`), any extra `tensors` (e.g. reference inputs and
    outputs) and the JSON `config` to one safetensors file that `attention_rs::bundle` reads.

    `model` may be an `nn.Module` or a `state_dict`. Bool tensors are stored as uint8 (candle has
    no bool dtype); every tensor is copied, so shared storage is fine.
    """
    state = model.state_dict() if isinstance(model, torch.nn.Module) else model
    out = {}
    for key, value in state.items():
        out[f"model.{key}"] = _plain(value)
    for key, value in (tensors or {}).items():
        if key.startswith("model."):
            raise ValueError(f"extra tensor {key!r} uses the reserved `model.` prefix")
        out[key] = _plain(value)
    metadata = {"format": FORMAT, "version": VERSION, "config": json.dumps(config)}
    save_file(out, str(path), metadata=metadata)


def load_bundle(path):
    """`(state_dict, config, tensors)` from a bundle written by `save_bundle`."""
    with safe_open(str(path), framework="pt") as f:
        config = json.loads(f.metadata()["config"])
    everything = load_file(str(path))
    state = {k[len("model."):]: v for k, v in everything.items() if k.startswith("model.")}
    tensors = {k: v for k, v in everything.items() if not k.startswith("model.")}
    return state, config, tensors


def _plain(t):
    t = t.detach().to("cpu")
    if t.dtype == torch.bool:
        t = t.to(torch.uint8)
    return t.contiguous().clone()
