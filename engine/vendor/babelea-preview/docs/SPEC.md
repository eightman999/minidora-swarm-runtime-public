# Babelea Architecture & Specification

**Babelea** is a deterministic token-space knowledge and cognitive memory layer written in Rust 2021 (`0` neural weights, `0` LLM calls inside the engine, sole crate dependency `tiktoken-rs`).

Babelea shifts fact atomization, calendar date resolution, entity typing, contradiction supersession, and relational closure from query time to **write time**, then serves exact-budget, KV-cache-preserving unlabeled memory state at sub-millisecond latency.

## 1. Design Principles

1. **Write-Time Resolution**: Ambiguity, relative dates (`yesterday`, `昨日`, `last week`), numeric grouping, bi-temporal validity intervals, and contradiction supersession are resolved deterministically during ingestion.
2. **Token-Space Exactness**: Facts are stored directly as pre-encoded BPE `TokenBlock` instances (`o200k_base` or `PluggableBpeTokenizer` `.tiktoken` / `cl100k_base`), so every packed context strictly satisfies `total_tokens <= budget_tokens` without character-ratio heuristics.
3. **Intrinsic Pre-Existing Memory (`L1 + L2 + L3`)**: Matched knowledge is rendered as unlabeled declarative world-state prose (`EpistemicMode::Intrinsic`) rather than quoted RAG snippets, while unmatched queries cleanly pass through (`passthrough: true`, `0` injected tokens, `abstain: false`) so the language model behaves 100% normally.
4. **Replaceable Reader Models**: Because multi-hop entity chaining, cross-script phonological bridging, date/sum arithmetic, and `U4` missing-attribute detection execute deterministically before generation, off-the-shelf reader models operate reliably without retrieval RL.

## 2. Write-Time Pipeline (`atomize` -> `normalize` -> `entities` -> `resolve` -> `derive`)

- **Atomization (`src/atomize.rs`, `src/code.rs`)**: Splits prose (English & Japanese) into self-contained statements, or extracts symbol signatures, docstrings, imports, and caller-to-callee graph edges from **Rust, Python, TypeScript/JavaScript, and Go** files.
- **Normalization & Calendar Resolution (`src/normalize.rs`, `src/resolve.rs`)**: Folds full-width forms, normalizes numbers, and resolves absolute and relative EN/JA date expressions against a reference `Day` into canonical dates and `[valid_from, valid_to]` intervals.
- **Entity Typing & Auto-Supersession (`src/entities.rs`, `src/ingest.rs`)**: Extracts typed entities (`Person`, `Organization`, `Place`, `Date`, `Number`, `Other` — including qualified `module::symbol` code paths) and predicate signatures, linking older facts via `superseded_by` and excluding them from active packs whenever a newer statement updates an active single-valued `(subject, predicate_frame)` with overlapping validity.
- **Write-Time Relational Derivation (`src/derive.rs`)**: Computes bounded transitive `located-in` / `subclass-of` / `part-of` / `depends-on` closures and retracts derived conclusions automatically via well-founded reachability when any premise is superseded or removed.

## 3. Binary `.bpack` Format (`v1` / `v2`) & 3-Tier Multi-Shard LSM `OverlayEngine`

- **`.bpack` (`src/bpack.rs`)**: Little-endian, 64-byte-header, `mmap`-backed (`MADV_RANDOM`) immutable container supporting `.bpack` v2 generation alongside full `.bpack` v1 read compatibility:
  - Tokenizer verification hash, $O(1)$ header-and-directory FNV-1a verification on `mmap` open, and 64-bit payload integrity verification (`Bpack::verify_integrity`).
  - 64-byte cache-line-aligned `FactMetaV2` records (`48-bit` token offsets, `32-bit` `source_pack_id`, `64-bit` `.bsrc` byte offsets, and `40-bit` zero-false-negative content-feature Bloom masks), packed `u24` (3-byte) `TokenArena` storage for vocabularies up to `16,777,216` tokens, 64-bit facet bitmasks, and CSR bidirectional relation edges.
  - 128-doc blocked postings lists with contiguous `BlockSkipEntry` tables queried via $O(\log B)$ galloping/binary **Block-Max WAND** exact top-$K$ pruning.
  - Write-time precompiled cross-script Katakana ↔ ASCII phonetic skeleton CSR postings (`TAG_PHONETIC_INDEX`), per-shard 64-Kbit 2-hash token-and-phonetic Bloom filters (`TAG_SHARD_BLOOM`), and optional `.bsrc` verbatim span sidecar for sub-span promotion.
- **3-Tier LSM `OverlayEngine` (`src/overlay.rs`), `.bmanifest` & Shared-Theta Multi-Shard WAND**: Coordinates an in-memory `L0` delta, minor `L1` `mmap` shards, and size-tiered/partitioned `L2+` `mmap` base shards:
  - `.bmanifest` CRC-verified, path-confined shard directory tracking `L1`/`L2+` `.bpack` shards and per-shard `.btomb` tombstone bitsets across live multi-process `sync_external_changes`.
  - `.bwal` CRC-verified write-ahead log replaying uncompacted `upsert_fact`, `tombstone_fact`, and `append_memory_turn` mutations on startup.
  - Fast $O(|\Delta|)$ `L0 -> L1` shard flushes (`flush_delta_shard`, `--auto-compact`) and cascading logarithmic Size-Tiered Merges (`LsmConfig`) leaving multi-GB `L2` base shards untouched, plus size-capped partitioned `L2` consolidation (`merge_bpacks_partitioned_with_tokenizer`, `compact_to_path`, and $O(S)$-snapshot `start_async_compaction`) merging `.bpack` v2 sections directly in token space without BPE decoding.
  - `search_multi_shard_block_max_wand` combining $O(|Q|)$ `TAG_SHARD_BLOOM` shard pruning, exact Unified Global IDF across shards, and newest-to-oldest Shared-Theta upper-bound shard and block pruning.

## 4. Pre-Existing Cognitive State & Clean No-Match Passthrough

- **Content-Grounded Noise Elimination (`QueryContentMatcher`)**: Eliminates raw BPE particle/stopword/punctuation-only WAND matches (e.g., Japanese `の`, `は`, `。` or partial Katakana bigram collisions such as `ログイン` vs `ログ`) at the search root.
- **L1 Epistemic Premise & `U4` `KnownUnknownBoundary` (`render_intrinsic_premise`)**:
  - `EpistemicMode::Silent` (`passthrough: true`): Babelea returns `""` (`0` tokens, `abstain: false`) whenever Babelea includes no grounded match, guaranteeing normal default LLM behavior (`attach_memory_or_passthrough`).
  - `EpistemicMode::Intrinsic`: Strips structural/bi-temporal markers (`[CURRENT ...]`, `(supersedes ...)`, `<|endoftext|>`) into unlabeled declarative sentences.
  - `EpistemicMode::KnownUnknownBoundary`: On entity-matched missing-attribute traps (e.g., intermediate entity exists in memory, terminal possessed attribute does not), emits verified intermediate facts alongside an explicit natural memory-boundary sentence.
- **L2 Monotonic Append-Only Resident KV (`SessionPacker`, `OverlayEngine::session_turn`)**: Splits the token budget into an append-only `resident_prefix` (retaining promoted anchors byte-identically across topic switches for 100% LLM KV-cache reuse until superseded/tombstoned) and a recency-decayed `fleeting_tail`, while preserving `resident_prefix` internally and setting `premise_text` to `""` (`passthrough: true`) on unmatched turns.
- **L3 Sub-Conscious Stream Delta Repack (`OverlayEngine::preconscious_delta_repack`)**: Monitors streaming partial input or `<think>` / code tokens, triggering recall strictly on newly surfaced session identifiers and returning only unseen 2–3 hop delta facts.

## 5. Cross-Script Phonetic, Multi-Hop & Stigmergic Reasoning

- **Zero-Dictionary Katakana ↔ ASCII Metaphone Matching (`src/reasoning.rs`)**: Projects Katakana loanwords and English tokens into consonant skeletons (`キャッシュ ↔ cache`, `データベース ↔ database`, `レートリミット ↔ rate limit`, `ログイン ↔ login`) indexed in $O(1)$ via `PhoneticBpackIndex`.
- **2–3 Hop Directional Entity Chasing & Symbolic Micro-Operators**: Expands `RHS(S_1) -> LHS(S_2) [-> LHS(S_3)]` chains across `.bpack` / `OverlayEngine`. It evaluates chronological `latest`/`earliest`, exact day-span deltas, comma-aware unit-aligned sums, distinct counts, coordinated `AとB` / `A and B` pairing, and dimension-generic All-but-the-Top (`k = 2`) Whitened `SpanMaxSim`.
- **Multi-Wave Stigmergic Blackboard (`src/federated.rs`)**: `FederatedMount::pack_stigmergic` and `OverlayEngine::stigmergic_pack` post Wave-1 recalled callees, structured identifiers, and RHS entities onto a shared blackboard to wake dormant peer `.bpack` shards (`Memory -> Code -> Knowledge`) across up to 5 waves.

## 6. Pure-IR `MemoryIndex`, `.bmem` v3 `mmap` LSM Shards & Evaluation Summary

`MemoryIndex` (`src/memory.rs`) stores and indexes conversational turns using a 4-pass morphological stemmer, `CamelCase` splitter, CJK script-boundary bigrams, cross-script phonetic postings, lightweight common abbreviation normalization, BM25 + Per-Facet RRF, role-aware RM3 pseudo-relevance feedback, 1-hop/2-hop rare-stem expansion, and submodular saturation packing:
- **`.bmem` v3 `mmap` Shards (`MappedMemoryPack`, with `.bmem` v2 read compatibility)**: Provides $O(1)$ header-and-directory FNV-1a verification on `mmap` open, fixed-width 48-byte `TurnMetaV3` random access, pre-encoded 3-byte `u24` BPE `TokenArena` excerpts (`0` candidate-turn BPE re-encodings at query time), 64-Kbit 2-hash stem-and-phonetic Shard Bloom pruning, and zero-re-stem K-way binary merge (`merge_bmem_shards`).
- **Zero-WAL-Bloat LSM Integration (`OverlayEngine`)**: `flush_memory_shard`, `set_auto_flush_memory`, `flush_delta_shard`, `compact_to_path`, and `start_async_compaction` flush live `L0` turns into `L1`/`L2+` `.bmem` v3 `mmap` shards tracked by `.bmanifest` (`BMAN v2`), shrinking `.bwal` back to its 8-byte header after flush while querying shards sparsely via `retrieve_and_pack_multi_shard`.

Evaluated under `o200k_base` at an exact **500-token budget** (`max_excerpt_tokens = 8`, `0` neural weights, `0` hardcoded domain thesaurus):

| Benchmark | Questions | TURN | MEAN | SESSION |
|---|---:|---:|---:|---:|
| **LoCoMo** | `1,978` | **88.1%** | **91.6%** | **96.4%** |
| **LongMemEval-S** | `479` | **96.9%** | **97.9%** | **98.2%** |

## 7. MCP / JSON-RPC 2.0 Server (`babelea serve`)

`babelea serve` runs a zero-dependency newline-delimited JSON-RPC 2.0 / MCP (`protocolVersion: "2024-11-05"`) server on stdio. `babelea serve` provides 16 tools:
`babelea_query`, `babelea_reason`, `babelea_session_turn`, `babelea_preconscious`, `babelea_stigmergy`, `babelea_repack`, `babelea_upsert`, `babelea_tombstone`, `babelea_compact`, `babelea_memory_append`, `babelea_memory_pack`, `babelea_hybrid_pack`, `babelea_neveremem_ingest`, `babelea_neveremem_inject`, `babelea_neveremem_decay`, and `babelea_stats`.

Since `v0.1.1`, all 64-bit `fact_id` values in MCP tool responses (including `fact_id`, `fact_ids`, and `superseded_ids`) are serialized as decimal strings to avoid IEEE-754 53-bit precision loss in JavaScript/V8 clients, while request parameters accept either unsigned 64-bit JSON integers or decimal strings.
