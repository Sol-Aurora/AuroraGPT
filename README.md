# AuroraGPT

Can a tiny Transformer resume training exactly? How much of what it learns survives a change of text?

On a two-thread CPU run, stopping at update 100 and restarting produced **identical final weights** to 200 uninterrupted updates. The model scored **0.205 nats** on a passage it had seen and **1.486** on a separate document with familiar words in new combinations.

![Training loss keeps falling while validation loss rises after step 160. Circles show the uninterrupted run.](study.svg)

Lines follow the split run. Circles mark the six uninterrupted probes. Both runs agree at every shared probe. The dashed horizontal lines are character-count baselines on the held-out document.

## What did the model learn?

We trained on [12 synthetic lines](sky.txt) and scored [four separately written lines](held.txt). The replay control uses the first 240 training characters. Each column below scores 239 next-character targets, once each. Lower is better.

| Model | Replay nats | Held-out nats | Held-out perplexity |
| --- | ---: | ---: | ---: |
| Unigram | 2.8754 | 2.9235 | 18.61 |
| Bigram | 1.8034 | 2.0002 | 7.39 |
| Transformer | 0.2054 | 1.4859 | 4.42 |

The unigram counts characters. The bigram conditions on the preceding character. Both use add-one smoothing. The Transformer can use up to 32 characters of context. It beats both counts here, but shares words and phrases with the training set. Four lines cannot establish general language ability. Replay measures fit to known text. The gap also reflects differences between passages.

For the prompt `The sky ` (keep the space), the probability of **i** rose from 9.05% at initialization to 32.14% at step 40, 91.45% at step 80 and 99.42% at step 200. Every training line starts with the same phrase. A sample still produced the malformed word `labove`.

### More updates can hurt

| Seed | Train at 200 | Held out at 160 | Held out at 200 |
| ---: | ---: | ---: | ---: |
| 7 | 0.2059 | 1.4547 | 1.4808 |
| 19 | 0.2058 | 1.3617 | 1.4392 |
| 42 | 0.2075 | 1.3652 | 1.4859 |

All three runs improved on training text from 160 to 200 while validation worsened. This is consistent with overfitting. We report the fixed 200-step endpoint throughout. The validation document was inspected during training. There is no blind test set.

## Reproduce on CPU

From the repository root with Python 3.12, create a virtual environment and activate it. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m unittest
python experiment.py run/study
python aurora.py compare --out run/study/full --prompt "The sky "
```

The study launches five sequential training processes and checks the restart. Open `run/study/results.svg` and `results.json`. Choose a fresh folder each time. Only load trusted checkpoints. For a single run or manual restart see the [command guide](HANDOFF.md).

### Restart audit

| Path | Train nats | Held-out nats | Wall time |
| --- | ---: | ---: | ---: |
| 200 updates | 0.2075 | 1.4859 | 9.32 s |
| 100 + 100 | 0.2075 | 1.4859 | 7.32 + 7.48 s |

Maximum absolute differences were **0** for every final parameter and **0** across all 28 next-token probabilities for the fixed prompt. AdamW state and both RNG states matched exactly. The split run contains extra probes before step 100.

Windows 11, Python 3.12.7, PyTorch 2.6.0+cpu, two threads, seed 42. The continuous loop processed 40,932 training tokens/s over 2.50 s including probes and saves. Peak process working set through the loop was 250.9 MiB. Wall time includes Python startup and imports. These are single observations on one machine.

## Inside the model

Character and learned position embeddings feed two pre-normalized residual blocks. Each has four causal heads, width 64 and a GELU feed-forward layer. A final LayerNorm and linear head predict the next character. AdamW updates random batches of 16 windows with gradient clipping.

[Study data](study.json) · [Methods](ARCHITECTURE.md) · [Commands](HANDOFF.md) · [Contributing](CONTRIBUTING.md) · [Changes](CHANGELOG.md) · [Maintenance](ROADMAP.md)

The synthetic texts and code are distributed under the [MIT license](LICENSE).
