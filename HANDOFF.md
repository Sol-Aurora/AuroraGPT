# CPU command guide

Use the [README setup](README.md#reproduce-on-cpu) from a local checkout. If activation is unavailable, replace python with .\.venv\Scripts\python.exe. No model downloads or credentials are required.

## Manual restart

```sh
python aurora.py train --validation held.txt --steps 100 --out run/first
python aurora.py train --validation held.txt --steps 200 --resume run/first/000100.pt --out run/continued
python aurora.py compare --out run/continued --prompt "The sky "
```

Steps is the total. Reuse the seed, prompt, documents, code and environment. Each output directory must be new. Metrics and loss.svg inherit prior probes. Compare reads only checkpoints physically present in its folder. Keep the first folder for early weights. Only load trusted local files. Pre-v2 checkpoints support inference only.

## Single-file demo

```sh
python aurora.py train --out run/demo
python aurora.py compare --out run/demo --prompt "The sky "
```

This uses the first 90% of sky.txt for training. The suffix shares the same templates. Use --corpus and --validation with distinct UTF-8 documents for a more informative comparison. Prompts must contain only training characters. Supply --seed during training to change initialization and sampling.

## Reference artifacts

The original [metrics](metrics.json) and [chart](loss.svg) preserve the historical whole-file vocabulary and overlapping-window evaluation. The earlier local step-80 restart agreed exactly under that protocol. Do not compare those losses directly with v2. The new [study](study.json) and [figure](study.svg) use separate documents. To redraw a study run `python chart.py run/study/results.json`.

See [methods](ARCHITECTURE.md) and [contributor checks](CONTRIBUTING.md).
