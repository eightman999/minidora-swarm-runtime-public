<p align="center">
  <img src="assets/babelea-icon.svg" alt="Babelea" width="128" height="128" />
</p>

<h1 align="center">Babelea Preview</h1>

<p align="center">
  <strong>LLMエージェントのための次世代RAG（Preview）</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
  <a href="https://github.com/deshihito/Babelea-preview/actions/workflows/ci.yml"><img src="https://github.com/deshihito/Babelea-preview/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
</p>

<p align="center"><a href="README.md">English</a> | <strong>日本語</strong></p>

---

Babelea Previewは、[Babelea](https://github.com/Babelea/Babelea)のPreviewフォークであり、次世代のRAGシステムであり、革新的なアーキテクチャそのものです。本家に先行してphase5〜9の追加要素を実装した版です。

## Why this product?

- **embeddingモデルを一切使用しない**
- **圧倒的な精度** BM25よりも300分の1軽いトークンで2倍以上の性能
- **圧倒的なアーキテクチャ** 約412兆文字まで対応でき、RAGのサーチは1msを切る、圧倒的なコストパフォーマンス
- **Preview追加（phase5〜9）** 原文のまま探せる検索、知識の信頼格付け、矛盾の検出、知識の差分・統合、小さな証明での真正性確認、7つの観点のベンチマークまで、本家未収録の32モジュールを先行実装

## Where this product?

- CLI,MCP,Rustライブラリ,Hermes Agent,Claude Code,Codex,T3 codeなどのハーネスのネイティブな連携
- ローカルのSSD,HDDで保存可能なデータストレージであり、ローカルLLMやセキュアな環境に最適
- コーディングエージェントの性能向上、従来のRAGより圧倒的に実装しやすく、LLMの速度やキャッシュヒットの精度向上

## How do we install it?

```bash
cargo install --git https://github.com/deshihito/Babelea-preview   # CLI / MCPサーバー
cargo add babelea --git https://github.com/deshihito/Babelea-preview   # Rustライブラリ
```

Rust1.85以降。インストールはソースビルドです。
安定版は本家の`cargo install babelea`。

## 使い方

### CLIで試す

```bash
echo "Prod moved to Tokyo region in December." > notes.txt
echo "The staging environment runs in Osaka." >> notes.txt

# ノートをメモリファイルへコンパイルする
babelea export notes.txt knowledge.bpack --pack notes

# 質問する。
babelea query-pack knowledge.bpack "What region is prod in?" --budget 256 --show-pack
# -> Prod moved to Tokyo region in December.
```

### MCPサーバーとして

任意のMCPクライアントを同じファイルへ向ける。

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

Hermes AgentとClaude Code向けの既製セットアップ（フック込み）は [`integrations/`](integrations/README.md) 。

### プロジェクト知識として

```bash
babelea sync ./src project_code.bpack
babelea query-pack project_code.bpack "Which worker handles batch jobs?" --budget 256 --show-pack
```

### Rustライブラリとして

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

## ベンチマーク

| ベンチマーク | TURN | MEAN | SESSION |
|---|---:|---:|---:|
| LoCoMo（1,978問） | 88.1% | 91.6% | 96.4% |
| LongMemEval-S（479問） | 96.9% | 97.9% | 98.2% |

## 状態

Babelea v0.2.0ベース＋Preview（phase5〜9 / Sigma）。本家への取り込み前の先行実装であり、仕様は変わることがあります。

## ドキュメント

- [仕様](docs/SPEC.md) — フォーマット、パイプライン、契約の詳細
- [連携](integrations/README.md) — Hermes Agent、Claude Code、MCPのセットアップ
- [本家Babelea](https://github.com/Babelea/Babelea)
- [変更履歴](CHANGELOG.md) · [貢献](CONTRIBUTING.md) · [セキュリティ](SECURITY.md)

## ライセンス

[MIT](LICENSE)
