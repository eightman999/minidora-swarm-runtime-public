# Security Policy

## Supported Versions

Security fixes are applied to the latest `main` branch and released in the next minor or patch version.

| Version | Supported |
| --- | --- |
| `0.1.x` / `main` | Yes |

## Security Boundaries & Threat Model

Babelea operates on local binary artifacts (`.bpack`, `.bsrc`, `.btomb`, `.bwal`, `.bmem`), local Markdown memory repositories (`neveremem`), and newline-delimited JSON-RPC 2.0 / MCP stdio streams (`babelea serve`).

Key invariants we treat as security boundaries:

- **MCP path confinement**: `babelea serve` only writes `.bpack` compaction targets matching its bound `.bpack` path and only accesses Neveremem repositories matching its bound `--mem-repo` directory. Symlinked targets and path traversals are rejected.
- **Untrusted input safety**: Corrupted `.bpack` / `.bmem` / `.bwal` files, malformed JSON-RPC frames, oversized stdio lines, and deeply nested JSON payloads must return bounded errors without panicking, exhausting memory, or invoking undefined behavior.
- **No external telemetry or network calls** during retrieval, indexing, or MCP serving.

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, use GitHub's **Private Vulnerability Reporting** ("Security" tab -> "Report a vulnerability" on `Babelea/Babelea`) with:

- A description of the vulnerability and its impact.
- Minimal reproduction steps or proof-of-concept input.
- Affected version/commit hash and OS/architecture.

We aim to acknowledge reports within 72 hours and coordinate a fix and disclosure timeline with the reporter.
