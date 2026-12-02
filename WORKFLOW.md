# Workflow: adding a new attention type

<!-- --8<-- [start:steps] -->
## Setup (once)

```sh
python -m venv --system-site-packages parity/.venv
parity/.venv/bin/pip install -r parity/requirements.txt
parity/.venv/bin/python parity/generate.py
```

## Steps

1. **Pick and pin.** Install the lucidrains package in the venv and pin its version in
   `parity/requirements.txt`.

2. **Read the source.** Check:
   - parameter names, shapes and biases (`print(m.state_dict().keys())`)
   - how masks, padding and causal masking are handled
   - rotary layout and head ordering
   - where `eps` and scaling are applied

3. **Implement** `src/<variant>.rs`:
   - use the same parameter names as PyTorch (`vb.pp("to_q")`, ...)
   - implement `SelfAttention`
   - reuse helpers from `utils.rs` and `positional.rs`

4. **Register** it in `src/lib.rs` (module and prelude).

5. **Property tests** in `tests/attention.rs`: add it to the shape test, and to the causal test if
   it's causal.

6. **Parity test:**
   - `parity/generate.py`: add a builder to `BUILDERS` and cases to `CASES`
   - `tests/parity.rs`: add a `match` arm in `run()` and the case names to `parity_tests!`
   - generate the fixtures and run:

     ```sh
     parity/.venv/bin/python parity/generate.py
     PARITY_REQUIRED=1 cargo test --test parity -- --nocapture --test-threads 1
     ```

   - if it fails, go back to step 2
   - for a sequence layer (`SelfAttention`): also map its config in `src/bundle.rs`, add it to
     `SEQUENCE_MODULES` in `python/attention_rs_bridge/__init__.py`, and add a case to
     `BRIDGE_CASES` in `parity/generate.py`

7. **Update the docs:** in README.md, the Implemented table, any deviations, and the parity test
   log (the docs site includes these sections). Add the module to its page in `docs/modules/`.

8. **Check and commit:**

   ```sh
   cargo fmt && cargo clippy --all-targets && PARITY_REQUIRED=1 cargo test
   ```

   Don't commit `parity/fixtures/`, `parity/.venv/` or `parity/*.log` (they are git-ignored).
<!-- --8<-- [end:steps] -->
