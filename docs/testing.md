# Testing

`cargo test` runs three suites:

- **parity tests** against the PyTorch packages (`tests/parity.rs`);
- **bridge tests** (`tests/bridge.rs`): layers built with `attention_rs_bridge.SelfAttention`, saved
  with `save_bundle` and loaded with `Bundle::load`, one per supported module (see
  [From PyTorch to Rust](bridge.md#what-is-checked));
- **property tests** that need no reference (`tests/attention.rs`).

## Parity with PyTorch

```mermaid
flowchart LR
    A["parity/generate.py<br/>(lucidrains package)"] -->|state_dict, inputs, outputs| B[("parity/fixtures/*.safetensors")]
    B --> C["tests/parity.rs<br/>(load weights into the Rust module)"]
    C --> D{"max |rust − torch|<br/>≤ 1e-5 + 1e-4 · max |torch|"}
```

For each case, the generator does four things:

1. builds the PyTorch module from a configuration;
2. randomises its parameters, including the ones PyTorch starts at zero or the identity, so a
   feature can't pass just by doing nothing;
3. runs it on random inputs and masks;
4. saves the `state_dict`, inputs and outputs.

The Rust test then loads the same weights, runs the same inputs and compares the outputs.

The cases cover masks, causal mode, GQA/MQA, rotary, ALiBi, cross-attention, shared key/values,
padding, each x-transformers option, and the module-specific modes listed on each module page.
The latest results are in the [parity log](parity-log.md).

### Running the parity tests

The fixtures are generated locally and are git-ignored. Without them, the parity tests are
skipped, so plain `cargo test` needs no Python.

```sh
python -m venv parity/.venv
parity/.venv/bin/pip install -r parity/requirements.txt
parity/.venv/bin/python parity/generate.py            # all cases
parity/.venv/bin/python parity/generate.py mha_cross  # or selected ones
PARITY_REQUIRED=1 cargo test --test parity -- --nocapture --test-threads 1
```

`PARITY_REQUIRED=1` turns missing fixtures into failures instead of skips; use it in CI. A guard
test fails if a fixture on disk has no matching test.

`parity/requirements.txt` pins the version of every reference package. Two references can't be
installed from pip as-is:

- The AlphaFold2 cases execute just the class definitions from `alphafold2_pytorch/alphafold2.py`,
  because importing the package needs sidechainnet and pytorch3d.
- The `IPATransformer` cases replace pytorch3d's two quaternion helpers with the standard
  formulas.

## Property tests

These check properties that hold for any weights:

--8<-- "README.md:property-tests"

### Mutation checks

When a module is ported, its parity cases and property tests are also checked against deliberate
bugs. Examples are flipping a mask comparison, dropping a scale, or shifting a causal mask by one.
Every change that alters the result has to make some test fail. Changes that don't alter the
result (equivalent mutants) are noted and skipped.
