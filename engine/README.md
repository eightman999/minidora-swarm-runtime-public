# minidora-engine

ローカルまたはSSH経由で使えるRust製の研究・検索・メモリ用ランタイムです。MCPの標準入出力とCLIの両方に対応しています。

- **Babelea-preview (`deshihito/Babelea-preview`, `deeeac672bb2`)**: Rustクレートとして直接組み込み。トピック別 `.bpack` + `.bwal` + `.btomb` とフェデレーション検索、WAL永続化セッションメモリ（`MemoryIndex` + `auto_supersede` + `hybrid_pack`）、`EvidenceFrame`（Biba信頼階層）＋`SubClaimRepair`（500µs未満の数値・識別子・否定極性・`L0`根拠修復）、厳格な10進文字列 `fact_id`、生ファイルSHA-256照合。
- **RustXNG (`v0.41.0`)**: 自己ホスト型メタ検索（`search_web`）。`topic` 指定時は Imozuru 互換の `queries.jsonl` へ自動記録。
- **RustScrapling (`v0.3.0`)**: 段階的取得・構造化抽出（`fetch_source`）。**`stealth` / CAPTCHA回避はコードレベルで拒否**し、SSRF（プライベートIP/ループバック拒否）・壁/ログイン検出・最小文字数検査を通して `sources/` へ未要約の原文を原子保存。
- **Mekiki (`v2026.12.7`)**: 読み取り専用のOSS発見・比較・検査・anti-slopsquatting検証・マニフェスト監査（`inspect_oss`）。
- **Imozuru ワークフロー**: `map.md` / `log.md` / 未要約 `sources/` / 証拠ベースの停止判定（`stop_check`） / `file:line±2` 機械引用照合（`verify_quotes`）。

## MCPツール一覧（全10種・責務非重複）

1. `engine_status` — 5サブシステム稼働確認・Babelea統計・Imozuruトピック一覧
2. `search_web` — RustXNG メタ検索（ページ取得はしない）
3. `fetch_source` — RustScrapling（`http` / サンドボックス `browser` 限定）＋安全ゲート＋原文保存＋任意Babelea取込
4. `inspect_oss` — Mekiki（`discover` / `inspect` / `verify` / `alternatives` / `compare` / `audit` / `doctor`）
5. `topic_manage` — Imozuru `list` / `init` / `log` / `stop_check`
6. `babelea_ingest` — 原文の行境界チャンク取込（`source_file`）または `upsert` / `tombstone`
7. `babelea_query` — トピック単独または全トピック横断（`FederatedMount`）＋固定トークン予算パック＋生ファイルSHA-256検証
8. `memory_turn` — WAL付き会話メモリ（`append` + `auto_supersede` / `recall` via `hybrid_pack`）
9. `verify_quotes` — Imozuru 機械引用照合（`line ± 2`、空白正規化）
10. `verify_claims` — Babelea-preview `EvidenceFrame` + `SubClaimRepair` による主張・数値・識別子・否定・L0出典の高速検証＆修復

## ローカル実行

リポジトリのルートで実行します。初回のみCargoの依存パッケージの取得が必要になる場合があります。

```sh
cargo test --locked --manifest-path engine/Cargo.toml
cargo build --locked --manifest-path engine/Cargo.toml
./engine/target/debug/minidora-engine tools
./engine/target/debug/minidora-engine --root "$PWD/engine" mcp
```

`--root` 直下の `data/` に収集した資料や会話履歴を保存します。共有する作業ディレクトリでは専用の保存先を指定してください。外部ツールは `--root` 直下の `bin/` または `PATH` から探します。検索には `rustxng`、ページ取得には `rustscrapling`、OSS調査には `mekiki` が別途必要です。

## SSH経由で使う場合

[共通の準備手順](../README.md#optional-remote-setup)に従い、クライアント側に `MINIDORA_SSH_HOST` と `MINIDORA_REMOTE_ROOT` を設定します。接続先にはBashとRustのmuslターゲットが必要です。

```sh
./engine/scripts/deploy.sh
./engine/minidora-engine-ssh status
./engine/minidora-engine-ssh call inspect_oss '{"action":"verify","target":"serde","ecosystem":"crates"}'
./engine/minidora-engine-ssh call search_web '{"query":"Babelea deterministic RAG","limit":5}'
```

MCPクライアントには[設定例](mcp-config.example.json)の実行ファイルのパス、接続先、保存先を置き換えて登録します。
