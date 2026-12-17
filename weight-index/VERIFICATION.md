# Verification notes for the reference run

These notes describe the original Linux GPU run behind [the archived measurements](benchmarks/bench_full.json). The public configuration uses portable paths. The reference measurements predate those changes and the replacement of a host label in one synthetic input. Expect different timings, index checksums and potentially different predictions on a new run.

## Scope

- The original run indexed 12 DeepSeek shards, 3,072 experts and 95 static tensors. The sidecar occupied 215,724,064 bytes. The model and index files are external inputs.
- The Rust checks covered index integrity, integer and section bounds, the rotation and scan routines, and cache eviction. The Python suite exercised the controller, quantization, Engram gates and data partitions.
- The original CLI and MCP checks included index status, verification, scan, Engram retrieval, and routing with `exact_oracle`, `pregate` and `swarm`. Invalid policies and out-of-range row IDs were rejected.

## Checks that affect interpretation

| Check | Implementation and evidence |
| --- | --- |
| Engram storage latency | The comparison uses the same 384 rows for both HDD read orders. The L2 slab is synced before page-cache eviction. The L2 run reported 106,496 physical read bytes. |
| RaBitQ score | The asymmetric query sum uses the 4-bit quantized query. See [the scanner](src/rust/rabitq.rs) and workload 1. |
| Cache wraparound | Each reused slot evicts its previous key. The reader checks the key in the slot header. Both implementations have a wraparound test. |
| Asynchronous prefetch | The cache synchronizes the stream before reusing pinned buffers and counts successful admissions. Workload 4 measures offline predictions. It cannot establish end-to-end latency savings. |
| Cold and warm reads | The cold run evicts expert, embedding, head and Engram pages. Physical reads fell from 4.47 GB to zero on the warm repeat. The kernel can still serve repeated reads within the longer cache replay. |
| Governor recovery | An empty prediction gradually lowers the confidence threshold. On unfamiliar code and synthetic inputs the governor reduced unused prefetches while sharply reducing recall. |

See the [benchmark tables](README.md) for the exact budgets, control results, and limits. The [worker setup](README.md#worker-setup) lists the inputs needed for reproduction.
