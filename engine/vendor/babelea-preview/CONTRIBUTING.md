# Contributing to Babelea

Thank you for your interest in contributing to **Babelea**!

## Design Principles

Babelea is intentionally lightweight and deterministic:

- **Zero neural weights, zero LLM calls** inside the core engine.
- **Minimal dependencies**: keep `Cargo.toml` lean (`tiktoken-rs` is currently the only runtime crate dependency) and keep the Hermes Python integration 100% stdlib-only.
- **Exact token-budget invariants**: packing and serialization routines must never silently exceed `budget_tokens`.
- **Safe binary parsing & atomic persistence**: untrusted `.bpack` / `.bmem` / `.btomb` / `.bwal` inputs and JSON-RPC messages must return clean errors rather than panicking or invoking UB, and file writes should be atomic (`temp -> fsync -> rename`).

## Development Workflow

### Prerequisites

- Rust 1.85+ (Edition 2021)
- Python 3.10+ (for `integrations/hermes` verification)

### Local Verification

Before opening a pull request, please verify all checks pass locally:

```bash
# 1. Full Rust test suite (lib, bin, integration tests)
cargo test --all-targets

# 2. Clippy with warnings denied
cargo clippy --all-targets -- -D warnings

# 3. Rustdoc with warnings denied
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps

# 4. Hermes Python integration checks
cargo build --bin babelea
BABELEA_BIN=./target/debug/babelea python3 -m unittest discover -s tests -p "test_*.py" -v
```

### Pull Requests

1. Branch off `main` with a descriptive branch name (e.g., `fix/...` or `feat/...`).
2. Add targeted regression tests for bug fixes and new behaviors.
3. Keep commits focused and update `README.md` / `docs/SPEC.md` when user-facing CLI flags, MCP tools, or format details change.
