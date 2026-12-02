# attention-rs-bridge

The PyTorch side of [attention-rs](https://github.com/anas-rz/attention-rs). It builds lucidrains
attention layers with the same `forward(x, mask)` contract as the Rust ports, and exports trained
models as bundles: safetensors files with the weights and the config, which
`attention_rs::bundle::Bundle::load` reads.

```python
import attention_rs_bridge as bridge

cfg = dict(module="mha", dim=256, heads=8, dim_head=32, causal=True, rotary_dim=16)
layer = bridge.SelfAttention(cfg)
bridge.save_bundle("attn.safetensors", layer, cfg)
```

See [the guide](https://anas-rz.github.io/attention-rs/bridge/) for the supported modules and their
config keys.
