<p align="center">
  <img src="assets/babelea-icon.svg" alt="Babelea" width="128" height="128" />
</p>

<h1 align="center">Babelea Preview</h1>

<p align="center">
  <strong>Next-generation RAG for LLM agents (Preview)</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
  <a href="https://github.com/deshihito/Babelea-preview/actions/workflows/ci.yml"><img src="https://github.com/deshihito/Babelea-preview/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
</p>

<p align="center"><strong>English</strong> | <a href="README.ja.md">日本語</a></p>

---

Babelea Preview is the preview fork of [Babelea](https://github.com/Babelea/Babelea), a next-generation RAG system and a revolutionary architecture in itself. It carries the phase 5–9 additions ahead of the mainline.

## Why this product?

- **No embedding models at all**
- **Overwhelming accuracy** More than 2x the performance of BM25 at 1/300 the tokens
- **Overwhelming architecture** Scales to roughly 412 trillion characters, RAG search under 1ms, overwhelming cost performance
- **Preview additions (phase 5–9)** 32 modules not yet in the mainline, implemented ahead of it: verbatim search over the original text, trust grading of knowledge, contradiction detection, knowledge diff and merge, small-certificate authenticity proofs, and a seven-dimension benchmark

## Where this product?

- Native integration with harnesses: CLI, MCP, Rust library, Hermes Agent, Claude Code, Codex, T3 code, and more
- Data storage that lives on a local SSD/HDD, ideal for local LLMs and secure environments
- Boosts coding agent performance, overwhelmingly easier to implement than conventional RAG, and improves LLM speed and cache-hit accuracy

## How do we install it?

```bash
cargo install --git https://github.com/deshihito/Babelea-preview   # CLI / MCP server
cargo add babelea --git https://github.com/deshihito/Babelea-preview   # Rust library
```

Rust 1.85 or later. Installation builds from source.
For the stable release, use the mainline: `cargo install babelea`

## How to use it

### Try it from the CLI

```bash
echo "Prod moved to Tokyo region in December." > notes.txt
echo "The staging environment runs in Osaka." >> notes.txt

# Compile notes into a memory file
babelea export notes.txt knowledge.bpack --pack notes

# Ask.
babelea query-pack knowledge.bpack "What region is prod in?" --budget 256 --show-pack
# -> Prod moved to Tokyo region in December.
```

### As an MCP server

Point any MCP client at the same file.

```json
{
  "mcpServers": {
    "babelea": {
      "command": "babelea",
      "args": ["serve", "~/.babelea/memory.bpack",
               "--wal", "~/.babelea/memory.bwal",
               "--auto-compact", "2048"]
    }
  }
}
```

Ready-made setups for Hermes Agent and Claude Code (hooks included) are in [`integrations/`](integrations/README.md).

### As project knowledge

```bash
babelea sync ./src project_code.bpack
babelea query-pack project_code.bpack "Which worker handles batch jobs?" --budget 256 --show-pack
```

### As a Rust library

```rust
use babelea::memory::{MemoryConfig, MemoryIndex};
use babelea::tokenizer::O200kTokenizer;

let tok = O200kTokenizer::new();
let mut mem = MemoryIndex::new();
mem.add_turn(&tok, "s1", "t1", 19800, "Alice: I started learning pottery last week.");
mem.add_turn(&tok, "s2", "t2", 19807, "Bob: How is the ceramic mug coming along?");

let pack = mem.retrieve_and_pack(&tok, "What hobby did Alice pick up?", &MemoryConfig::default());
assert!(pack.total_tokens <= 500);
```

## Benchmarks

| Benchmark | TURN | MEAN | SESSION |
|---|---:|---:|---:|
| LoCoMo (1,978 questions) | 88.1% | 91.6% | 96.4% |
| LongMemEval-S (479 questions) | 96.9% | 97.9% | 98.2% |

## Status

Babelea v0.2.0 base + Preview (phase 5–9 / Sigma). This is a preview implementation ahead of mainline adoption, and its specification may change.

## Docs

- [Specification](docs/SPEC.md) — formats, pipeline, and contracts in detail
- [Integrations](integrations/README.md) — Hermes Agent, Claude Code, and MCP setup
- [Mainline Babelea](https://github.com/Babelea/Babelea)
- [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## License

[MIT](LICENSE)
