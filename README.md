# AuroraGPT

[Windows setup and project handoff](HANDOFF.md) · [Architecture](ARCHITECTURE.md) · [Roadmap](ROADMAP.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

How does a Transformer learn to complete a sentence? Follow a fixed prompt through six checkpoints, then sample from the last one.

![Validation loss over 200 updates](loss.svg)

## Run on CPU

From the repository root in a Python 3.12 virtual environment, run

```sh
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
python aurora.py train
python aurora.py compare --prompt "The sky "
python -m unittest
```

Training creates a fresh `run/` directory with model weights, vocabulary, a loss chart and the five most probable next characters at each probe. Compare reloads those weights and samples 120 characters from the final model. Only load trusted local checkpoints.

## Reading the experiment

In the [sample run](metrics.json), the most probable continuation after `The sky ` (including the trailing space) moved from **k** at 9.3% to **i** at 93.9%. Every line of the [toy corpus](sky.txt) begins with “The sky is”. This measures pattern learning on repetitive text. It says little about general language ability.

Two pre-normalized residual blocks use four causal attention heads, learned positions and a 32-character context. AdamW trains on random windows drawn from the first 90% of the text. The chart reports mean cross-entropy over up to 64 fixed windows from the remaining suffix. The vocabulary covers the whole file.

## Try another corpus

```sh
python aurora.py train --corpus story.txt --prompt "Once" --steps 500 --out story-run
python aurora.py compare --out story-run --prompt "Once"
```

Use UTF-8 text with at least 340 characters and a prompt drawn from its alphabet. Choose a new output directory for each run. Seed 42 fixes sampling within the same environment. Results may vary across PyTorch builds.
