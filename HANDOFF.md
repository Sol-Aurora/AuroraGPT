# AuroraGPT · Windows 11 handoff

Use Git for Windows, Python 3.12 x64 with the Python launcher and PowerShell. The included experiment runs on CPU with two PyTorch threads. No GPU, external dataset, Docker or API key is needed. CI covers Linux. Training and comparison were verified on Windows with Python 3.12.7 and PyTorch 2.6.0+cpu.

## Reproduce the example

Start in a writable parent directory. Skip cloning if already checked out.

```powershell
git clone https://github.com/Sol-Aurora/AuroraGPT.git
Set-Location AuroraGPT
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m unittest
.\.venv\Scripts\python.exe aurora.py train
.\.venv\Scripts\python.exe aurora.py compare --prompt "The sky "
Invoke-Item .\run\loss.svg
```

Keep the trailing space in the prompt. Expect six checkpoints from step 0 to 200, metrics.json and loss.svg under run. Compare prints probabilities and a sample from the final model. The tracked root chart and metrics are reference artifacts. See [experiment design](ARCHITECTURE.md) for interpretation.

## Resume work on another computer

Clone the code and recreate the environment. To inspect a previous experiment, privately copy its entire run directory and run compare with `--out` pointing at that directory. Only open trusted checkpoints. Training cannot resume optimizer state. To start a second experiment, choose a fresh output path for both commands.

```powershell
.\.venv\Scripts\python.exe aurora.py train --steps 40 --out run/smoke
.\.venv\Scripts\python.exe aurora.py compare --out run/smoke --prompt "The sky "
```

A missing directory is created automatically. Existing output directories are protected. If encoding fails, use a nonempty prompt made entirely of corpus characters.

See [priorities](ROADMAP.md), [history](CHANGELOG.md), [developer setup](CONTRIBUTING.md) and [agent instructions](AGENTS.md).
