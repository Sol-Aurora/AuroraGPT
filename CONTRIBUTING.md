# Contributing

Follow [the CPU setup](HANDOFF.md). Run `python -m unittest` with the project interpreter. test_model.py covers causality, invalid prompts, training and checkpoint loading. Add a regression test for any changed invariant. For model changes, run both train and compare with a fresh output directory and report corpus, prompt, steps, seed and PyTorch version.

Keep experimental files under run/. Review staged files before committing. Publish only redistributable text. Explain changes to the checked-in metrics and chart together.

## Study checks

Run `python experiment.py run/check` on CPU, then compare the final checkpoint with the README command using run/check/full. Use the pinned README environment for the reference. requirements.txt describes the broader dependency range, which has not been exhaustively tested.

When updating study.json and study.svg together, use results.json and results.svg from the same verified run. Review prompt, corpus licensing, hashes, unknown counts, timing and README numbers. Keep historical root metrics.json and loss.svg together. Never commit local checkpoints, virtual environments, private documents, credentials or machine-specific paths.
