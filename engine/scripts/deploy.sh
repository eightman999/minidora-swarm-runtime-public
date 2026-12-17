#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/remote.sh
source "$PROJECT_DIR/../scripts/remote.sh"
configure_remote "${MINIDORA_SSH_HOST:?Set MINIDORA_SSH_HOST}" "${MINIDORA_REMOTE_ROOT:?Set MINIDORA_REMOTE_ROOT}"

echo "Syncing engine sources to $SSH_HOST..."
COPYFILE_DISABLE=1 tar -C "$PROJECT_DIR" --exclude='.git' --exclude='target' --exclude='__pycache__' \
  -czf - Cargo.toml Cargo.lock src vendor/babelea-preview |
  remote "set -eu; umask 077; mkdir -p '$REMOTE_ROOT/build/engine'; tar -xzf - -C '$REMOTE_ROOT/build/engine'"

echo "Building and testing minidora-engine and installing the Babelea CLI..."
remote "bash -seu -- '$REMOTE_ROOT'" <<'REMOTE'
umask 077
root="$1"
export PATH="$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR="$root/build/target"
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_RUSTFLAGS='-C linker=rust-lld'
target=x86_64-unknown-linux-musl
cd "$root/build/engine"
cargo build --locked --release --target "$target"
cargo build --locked --release --target "$target" --manifest-path vendor/babelea-preview/Cargo.toml --bin babelea
cargo test --locked --release --target "$target" -- --test-threads=2
mkdir -p "$root/bin"
for binary in minidora-engine babelea; do
  install -m 755 "$CARGO_TARGET_DIR/$target/release/$binary" "$root/bin/$binary"
  "$root/bin/$binary" --version
done
"$root/bin/minidora-engine" --root "$root" status
REMOTE
