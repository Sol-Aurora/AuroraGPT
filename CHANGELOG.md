# Development history

- [df23c5d](https://github.com/Sol-Aurora/AuroraGPT/commit/df23c5d) updated GitHub Actions. [CI](https://github.com/Sol-Aurora/AuroraGPT/actions/runs/50098783528) passed the three model tests.
- [a3126a2](https://github.com/Sol-Aurora/AuroraGPT/commit/a3126a2) introduced the causal character model, toy corpus, checkpoint comparison and [reference metrics](metrics.json).

These entries describe development commits. No release number is implied.

## Unreleased

- Add version 2 restart state, training-only vocabulary and separate-document scoring.
- Score every target once and compare with smoothed unigram and bigram counts.
- Add a two-process restart comparison, seed sweep, replay control and measured CPU report.
- Keep old checkpoints readable for inference. Historical loss values use a different protocol.
