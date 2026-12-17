# Design review notes

Three design decisions shaped the experiments.

- **Index size.** Store offsets into immutable shards in a sidecar index. The Rust reader can check integrity and read selected rows without maintaining a second copy of the weights. PyTorch handles tensor dequantization.
- **Cache admission.** Use segmented LRU and a frequency sketch to protect hot experts during scans. Admit speculative reads to probation first and track how frequently subsequent requests use them.
- **Controls.** Compare the swarm with popularity, first-order Markov and native pre-gating. Compare identical, distinct and perturbed peers. Record both logical reads and physical I/O, and evaluate the effect of routing on output fidelity.

The [measurements](../README.md) include cases where simpler predictors outperform the swarm.
