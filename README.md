# Minidora Swarm Runtime

This repository contains two Rust command-line tools that also serve MCP over standard input and output. Each runs independently.

| Component | Purpose | Requirements |
| --- | --- | --- |
| [minidora-engine](engine/README.md) | Search, source collection, evidence checks and persistent memory with Babelea. Exposes 10 MCP tools. | Rust. Web search, fetching and package inspection use separate executables. |
| [widx](weight-index/README.md) | Index frozen weights, read selected rows and evaluate expert caching and prefetching. Exposes 5 MCP tools. | The Rust tests need no weights. The full experiments use Linux, PyTorch, CUDA and local model files. |

## Run locally

From the repository root on macOS or Linux, use a current stable Rust toolchain. Cargo may need network access on the first engine build to populate its dependency cache.

```sh
cargo test --locked --manifest-path engine/Cargo.toml
cargo test --locked --offline --manifest-path weight-index/Cargo.toml
cargo run --locked --manifest-path engine/Cargo.toml -- tools
cargo run --locked --offline --manifest-path weight-index/Cargo.toml -- tools
```

To run an MCP server locally, replace `tools` with `--root "$PWD/engine" mcp` or `--root "$PWD/weight-index" mcp` in the corresponding command. Use a separate writable engine root to keep research material and conversation memory outside your checkout.

## Optional remote setup

Use a dedicated directory for each application on a Linux x86-64 host. The deployment scripts copy sources, build and test for `x86_64-unknown-linux-musl` and install binaries under each directory's `bin/`. They require Bash, tar, a Rust toolchain with the musl target installed, and noninteractive SSH access. Prepare the [Python environment and models](weight-index/README.md#worker-setup) before deploying the weight index.

Replace these example settings on the client. Use an SSH alias or hostname and absolute paths without spaces.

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

For MCP, adapt the [engine configuration](engine/mcp-config.example.json) or [combined configuration](weight-index/mcp-config.example.json) in your client's settings. Both examples use placeholder paths and hostnames. Keep credentials in your SSH configuration or agent.

## Experiments and data

The [reference benchmarks](weight-index/README.md) cover partial execution through layers 0–7 of DeepSeek-V4.1-Flash-1214 and routing with a frozen 8.17M-parameter Minidora GLA. Native pre-gating had the highest prediction precision on all three test domains. The governed swarm reduced wasted prefetches on unfamiliar inputs at a cost in recall.

- [Design and literature](weight-index/docs/LITERATURE_AND_DESIGN.md)
- [Reference JSON and CSV tables](weight-index/benchmarks/)
- [Verification notes and limits](weight-index/VERIFICATION.md)

Supply your own model files. The checkout excludes weights, generated indexes, runtime memory and local credentials. Generated indexes contain paths to the original shards. Keep indexes, user data and local SSH settings out of version control.

The vendored [Babelea-preview source](https://github.com/deshihito/Babelea-preview/tree/deeeac672bb2a6673df8a310a117f8ebf833fc34) retains its [MIT license](engine/vendor/babelea-preview/LICENSE).
