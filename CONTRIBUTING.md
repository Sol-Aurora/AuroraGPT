# Contributing

Follow [the CPU setup](HANDOFF.md). Run `python -m unittest` with the project interpreter. test_model.py covers causality, invalid prompts, training and checkpoint loading. Add a regression test for any changed invariant. For model changes, run both train and compare with a fresh output directory and report corpus, prompt, steps, seed and PyTorch version.

Keep experimental files under run/. Review staged files before committing. Publish only redistributable text. Explain changes to the checked-in metrics and chart together.
