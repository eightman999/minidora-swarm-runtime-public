#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/remote.sh
source "$PROJECT_DIR/../scripts/remote.sh"
configure_remote "${WIDX_SSH_HOST:?Set WIDX_SSH_HOST}" "${WIDX_REMOTE_ROOT:?Set WIDX_REMOTE_ROOT}"

echo "Syncing weight-index sources to $SSH_HOST..."
COPYFILE_DISABLE=1 tar -C "$PROJECT_DIR" --exclude='.git' --exclude='target' --exclude='__pycache__' \
  -czf - Cargo.toml Cargo.lock src tests |
  remote "set -eu; umask 077; mkdir -p '$REMOTE_ROOT'; tar -xzf - -C '$REMOTE_ROOT'"

echo "Building widx and running the Rust and Python tests..."
remote "bash -seu -- '$REMOTE_ROOT'" <<'REMOTE'
umask 077
cd "$1"
export WIDX_ROOT="$PWD"
export PATH="$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR="$WIDX_ROOT/build/target"
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_RUSTFLAGS='-C linker=rust-lld'
target=x86_64-unknown-linux-musl
mkdir -p bin index benchmarks
cargo build --locked --offline --release --target "$target"
cargo test --locked --offline --release --target "$target" -- --test-threads=2
install -m 755 "$CARGO_TARGET_DIR/$target/release/widx" bin/widx
./bin/widx --version
"${WIDX_PYTHON:-$WIDX_ROOT/.venv/bin/python}" -m unittest discover -s tests -p 'test_*.py' -v
REMOTE
