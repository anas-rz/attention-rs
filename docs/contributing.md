# Contributing

## Adding a new attention type

Each port follows the same loop: read the reference, implement, then test against PyTorch until
the outputs match.

--8<-- "WORKFLOW.md:steps"

## Documentation

This site is built with [MkDocs](https://www.mkdocs.org/) and
[Material for MkDocs](https://squidfunk.github.io/mkdocs-material/):

- the configuration is `mkdocs.yml`;
- the pages are in `docs/`;
- the [API reference](api.md) is rustdoc output, copied into `docs/api/`.

Some sections are included from `README.md` (between `--8<-- [start:…]` / `[end:…]` comment
markers) and `WORKFLOW.md`, so they are written once. These are the Implemented table, the
conventions, the differences from PyTorch, the property tests and the parity log. Edit them there.

To preview the site locally:

```sh
python -m venv .venv-docs
.venv-docs/bin/pip install -r docs/requirements.txt
cargo doc --no-deps && rm -rf docs/api && cp -r target/doc docs/api
.venv-docs/bin/mkdocs serve          # http://127.0.0.1:8000, rebuilds on save
.venv-docs/bin/mkdocs build --strict # what CI runs: warnings fail the build
```

`--strict` fails on broken links, missing anchors, missing snippet files and pages missing from
the navigation. `docs/api/` and `site/` are git-ignored.

The `docs` GitHub Actions workflow builds the site on pull requests. On pushes to `main`, it also
deploys the site to the `gh-pages` branch, which GitHub Pages serves.
