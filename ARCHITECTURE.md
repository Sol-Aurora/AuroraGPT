# Experiment design

## Training

Read UTF-8 with universal newlines. Fit a sorted alphabet on training text only and reserve one extra ID for unseen characters. In single-file mode split before fitting. For explicit validation use the entire training file. Identical documents are rejected. Check near duplicates and licensing yourself before using another corpus.

Sample 16 starts uniformly with replacement from all 33-character windows. Inputs are positions 0–31 and targets are 1–32. The attention mask allows each position to see itself and its past. A width-64 embedding plus learned positions feeds two pre-LayerNorm blocks with four 16-dimensional heads, residual connections and a 256-unit GELU hidden layer. Final normalization and projection give logits. Minimize mean cross-entropy with AdamW (learning rate 0.003, PyTorch defaults otherwise), clipping the global gradient norm to 1.

## Measurement

Training and validation scores are post-update document passes, independent of sampled batch losses. For each document skip the first character as a target. Predict positions 1–32, then 33–64 and so on, including the short final block. Start each block with the previous character and reset learned positions. Weight each block mean by its number of targets. This trades some available context for simple accounting. The final character of one block is the first input of the next.

Unigram counts all training characters. Bigram counts adjacent pairs within training text and normalizes each row by the number of outgoing pairs. Both add one per vocabulary entry. All models score the same encoded targets, including unknowns. Perplexity is exp(mean negative log likelihood in nats). Unknown symbols collapse to one class, so report their count. The bundled held-out file has zero unknowns and no complete line in common with training. Both texts are original synthetic project examples.

## State and timing

The CPU torch RNG drives initialization and batch indices. There is no shuffled iterator or batch cursor. Comparison uses a separate saved generator and a sliding 32-character context. Probes consume no random draws. Each checkpoint is written to a temporary file then renamed. The signature covers normalized text hashes, prompt, seed, format, dimensions, optimization settings, torch version and thread count. The target step is excluded so a run can be extended. Archive checks and configuration hashes do not establish provenance. Use trusted files and matching code. Exact agreement across builds is unverified.

The study compares common probes, final parameters, AdamW tensors, RNG states and unrounded softmax probabilities. Probe dictionaries store only five rounded probabilities. Runtime measures the update loop including evaluation and checkpoint writes. Throughput counts 512 training targets per update. Windows peak working set includes the interpreter and PyTorch through the final checkpoint. Parent timings include child startup and shutdown, excluding the later verification pass. The split run performs additional probes and starts Python twice.
