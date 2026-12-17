# Babelea Memory Provider for Hermes Agent

Native `MemoryProvider` plugin connecting **Babelea** (`0` neural weights, `0` helper-LLM or embedding calls, sub-millisecond `mmap` `.bpack` + `.bwal` + 3-layer `Neveremem`) to [Hermes Agent](https://github.com/NousResearch/hermes-agent).

## Features

- **Automatic Pre-Turn Recall (`prefetch` + `queue_prefetch`)**: Injects unlabeled pre-existing world-state memories via `babelea_session_turn` (preserving 100% LLM KV-cache prefix stability) or multi-shard `babelea_stigmergy` when peer `.bpack` shards are mounted.
- **Zero-Noise Passthrough (`passthrough: true`)**: Babelea returns `""` (`0` tokens, `RecallStatus = None`) whenever Babelea includes no grounded match so coding, writing, and general prompts run with 100% normal LLM behavior.
- **Zero-LLM Background Turn Capture (`sync_turn`)**: Captures episodic turns and distills dated single-proposition facts with bi-temporal auto-supersession on a context-bound background thread (`spawn_context_thread`).
- **Fail-Closed Pre-Compress Checkpoint API v2 (`on_pre_compress`)**: Supports Hermes's `compression.checkpoint_required: true` contract and deduplicates transcripts via SHA-256 digests.
- **Zero Python Dependencies**: Uses 100% Python stdlib over `babelea serve` stdio JSON-RPC, surviving Hermes venv rebuilds and `hermes update` untouched.

## Quick Setup

1. **Install `babelea`** (single static Rust executable):

```bash
cargo install --git https://github.com/Babelea/Babelea
```

2. **Install & activate the Hermes Memory Provider plugin**:

```bash
hermes plugins install Babelea/Babelea#integrations/hermes --enable
hermes config set memory.provider babelea
```

3. **Verify**:

```bash
hermes babelea status
hermes babelea remember "Production API runs in ap-northeast-1 on port 9443."
hermes babelea query "本番APIのポートとリージョンは？"
```

## Optional Configuration (`$HERMES_HOME/babelea.json`)

By default, storage is strictly isolated per Hermes profile at `$HERMES_HOME/babelea/`, while setting `store_dir` shares one storage path across **Hermes Agent, Claude Code, Codex CLI, and Cursor** (alongside read-only code/knowledge `.bpack` mounts):

```json
{
  "budget_tokens": 256,
  "store_dir": "~/.babelea",
  "auto_compact": 2048,
  "mounts": [
    "code:project=~/.babelea/project_code.bpack"
  ]
}
```

### Safe Upgrade & Feature Toggles (`babelea.json`)

You can tune or safely fall back multi-wave / mount routing without downgrading the `babelea` binary:

```json
{
  "prefetch_mode": "auto",
  "stigmergy_max_waves": 3,
  "recall_mounts": true
}
```

- `prefetch_mode`: `"auto"` (default; uses `babelea_stigmergy` when `mounts` are configured, otherwise `babelea_session_turn`), `"session_turn"` (always stay on single-store `babelea_session_turn` during `prefetch`), or `"stigmergy"`.
- `stigmergy_max_waves`: `1..5` (default `3`; set `1` to disable Wave 2+ blackboard relay).
- `recall_mounts`: `true` (default) or `false` to restrict `babelea_recall` strictly to the primary store.
