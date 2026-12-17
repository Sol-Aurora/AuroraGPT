# Proposed work

1. **Reproducibility.** Completed for the CPU demo. See [experiment design](ARCHITECTURE.md).
2. **Resume training.** Save optimizer, step and RNG state. Compare a split run with uninterrupted training. Keep old checkpoints readable.
3. **Evaluation.** Split by document before fitting vocabulary, handle unknown tokens and compare against a character frequency baseline.
4. **Scale selectively.** Benchmark tokens per second and peak memory before adding optional GPU support. Preserve a CPU smoke test and keep the sample small.
