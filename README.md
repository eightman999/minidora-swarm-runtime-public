# Minidora Swarm Runtime

Two independent Rust CLI and stdio MCP tools packaged in one repository.

| Component | Purpose | MCP Tools | Requirements |
| --- | --- | --- | --- |
| [`engine/`](engine/README.md) (`minidora-engine`) | Search, source collection, evidence checks, and persistent memory with Babelea | 10 | Rust. Web search, fetching, and package inspection invoke separate executables. |
| [`weight-index/`](weight-index/README.md) (`widx`) | Index frozen weights, read selected rows, and evaluate expert caching and prefetching | 5 | Pure-`std` Rust tests need no weights. Full experiments require Linux, PyTorch, CUDA, and local model files. |

Shared SSH host/path validation lives in [`scripts/remote.sh`](scripts/remote.sh) and is sourced by both deployment scripts and SSH bridges.

---

## Run Locally

Requires a current stable Rust toolchain on macOS or Linux. Cargo may need network access on the first `engine` build to populate its dependency cache.

```sh
# Test
cargo test --locked --manifest-path engine/Cargo.toml
cargo test --locked --offline --manifest-path weight-index/Cargo.toml

# List MCP tools
cargo run --locked --manifest-path engine/Cargo.toml -- tools
cargo run --locked --offline --manifest-path weight-index/Cargo.toml -- tools
```

To launch an MCP server locally, replace `tools` with `--root "$PWD/engine" mcp` or `--root "$PWD/weight-index" mcp`. For `engine`, point `--root` at a separate writable directory so research artifacts and conversation memory stay outside your checkout.

---

## Optional Remote Deployment

Deploy each tool into its own absolute directory on a Linux x86-64 host. Both scripts copy sources, build and test for `x86_64-unknown-linux-musl`, and install binaries under `<root>/bin/`.

- **Prerequisites:** Bash, `tar`, Rust toolchain with the `x86_64-unknown-linux-musl` target, and noninteractive SSH access.
- For full weight-index runs, prepare the [Python environment and model files](weight-index/README.md#worker-setup) beforehand.

```sh
export MINIDORA_SSH_HOST=worker.example.org
export MINIDORA_REMOTE_ROOT=/srv/minidora/engine
export WIDX_SSH_HOST=worker.example.org
export WIDX_REMOTE_ROOT=/srv/minidora/weight-index

./engine/scripts/deploy.sh
./weight-index/scripts/deploy.sh

./engine/minidora-engine-ssh status
./weight-index/weight-index-ssh status
```

Adapt [`engine/mcp-config.example.json`](engine/mcp-config.example.json) or [`weight-index/mcp-config.example.json`](weight-index/mcp-config.example.json) for your MCP client (both use placeholder paths and hostnames). Keep credentials in your SSH config or agent.

---

## Reference Benchmarks & Data Policy

Published benchmarks in [`weight-index/README.md`](weight-index/README.md) cover partial execution of DeepSeek-V4.1-Flash-1214 layers 0–7 and routing with a frozen 8.17M-parameter Minidora GLA:

- Native pre-gating achieved the highest prediction precision across all three test domains.
- Governed swarm routing reduced wasted prefetches on unfamiliar inputs at a cost in recall.

Supporting materials:
- [Design and literature notes](weight-index/docs/LITERATURE_AND_DESIGN.md)
- [Benchmark JSON and CSV tables](weight-index/benchmarks/)
- [Verification notes and limitations](weight-index/VERIFICATION.md)

Supply your own model files. Weights, generated indexes (which store paths to local shards), runtime memory, and credentials are intentionally excluded from version control.

## License Note

The vendored [Babelea-preview source](https://github.com/deshihito/Babelea-preview/tree/deeeac672bb2a6673df8a310a117f8ebf833fc34) retains its [MIT license](engine/vendor/babelea-preview/LICENSE).
