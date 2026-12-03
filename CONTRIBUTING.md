# Contributing

This is experimental research with no maintenance commitment (see the README's research contract), so responses may be slow and APIs will change. It is research code; contributions that sharpen, correct or reproduce results
are as welcome as new features. Please open an issue first for anything large.

## Setup

- Rust (stable). Metal paths build on macOS only; set
  `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer` to run them.
- Python experiments use [uv](https://docs.astral.sh/uv/), not pip:
  `uv venv .venv && source .venv/bin/activate && uv pip install transformers torch numpy`.

## Before sending a change

```bash
cargo test
cargo clippy
rustfmt --edition 2021 path/to/files_you_touched.rs   # not bare `cargo fmt`
```

The tree is not rustfmt-clean repo-wide, so format only the files you change to
keep diffs reviewable. Tests that need downloaded weights are `#[ignore]`d or
skip when the model directory is absent.

## Results and claims

- Report what was measured, with the command, seed and data needed to rerun it.
- Withdrawn claims stay documented (see `results/alpha-rerun-20260711.md`);
  correct by adding, not by silently rewriting history.

## License

By contributing you agree your work is dual licensed under MIT OR Apache-2.0,
as described in the README.
