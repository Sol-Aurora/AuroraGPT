"""A CPU-sized character language model with checkpoint probes."""

import argparse
import hashlib
import json
import math
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

WINDOW = 32
WIDTH = 64
HEADS = 4
SEED = 42
LAYERS = 2
BATCH = 16
RATE = 0.003


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 3 * WIDTH))
        self.proj = nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, 4 * WIDTH),
            nn.GELU(),
            nn.Linear(4 * WIDTH, WIDTH),
        )

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = (
            self.qkv(x).view(b, t, 3, HEADS, c // HEADS).permute(2, 0, 3, 1, 4).unbind()
        )
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(h.transpose(1, 2).reshape(b, t, c))
        return x + self.ff(x)


class GPT(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.tokens = nn.Embedding(size, WIDTH)
        self.pos = nn.Embedding(WINDOW, WIDTH)
        self.blocks = nn.Sequential(
            *(Block() for _ in range(LAYERS)), nn.LayerNorm(WIDTH), nn.Linear(WIDTH, size)
        )

    def forward(self, ids):
        return self.blocks(
            self.tokens(ids) + self.pos(torch.arange(ids.size(1), device=ids.device))
        )


def encode(chars, text):
    lookup = {c: i for i, c in enumerate(chars)}
    if not text or set(text) - set(chars):
        raise ValueError("Use a nonempty prompt with characters from the corpus")
    return torch.tensor([lookup[c] for c in text])


@torch.no_grad()
def probe(model, chars, prompt):
    probs = model(encode(chars, prompt)[None, -WINDOW:])[0, -1].softmax(-1)
    return {
        chars[i]: round(probs[i].item(), 5) for i in probs.argsort(descending=True)[:5]
    }


def loss(model, batch):
    return F.cross_entropy(model(batch[:, :-1]).transpose(1, 2), batch[:, 1:])


def prepare(text, validation):
    if validation is None:
        if len(text) < 340:
            raise ValueError("Need 340+ characters for the demo split")
        split = int(0.9 * len(text))
        text, validation = text[:split], text[split:]
    elif text.strip() == validation.strip():
        raise ValueError("Supply a separate validation document")
    if len(text) <= WINDOW or len(validation) < 2 or len(set(text)) < 2:
        raise ValueError("Need 33+ training characters, two symbols and 2+ validation characters")
    chars = sorted(set(text)) + ["<unk>"]
    data = encode(chars, text)
    lookup = {c: i for i, c in enumerate(chars)}
    valid = torch.tensor([lookup.get(c, len(chars) - 1) for c in validation])
    return chars, data, valid


def baselines(data, valid, size):
    tokens = data.tolist()
    counts = Counter(tokens)
    pairs = Counter(zip(tokens, tokens[1:]))
    contexts = Counter(tokens[:-1])
    uni = bi = 0.0
    ids = valid.tolist()
    for x, y in zip(ids, ids[1:]):
        uni += math.log((len(tokens) + size) / (counts[y] + 1))
        bi += math.log((contexts[x] + size) / (pairs[x, y] + 1))
    return dict(unigram=uni / (len(ids) - 1), bigram=bi / (len(ids) - 1))


@torch.no_grad()
def evaluate(model, ids):
    # Adjacent blocks share one boundary input. Every target occurs once.
    total = 0.0
    for start in range(0, len(ids) - 1, WINDOW):
        block = ids[start:start + WINDOW + 1][None]
        total += loss(model, block).item() * (block.size(1) - 1)
    return total / (len(ids) - 1)


def load_checkpoint(path):
    try:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                if archive.testzip():
                    raise ValueError("Checksum mismatch")
        ck = torch.load(path, weights_only=True, map_location="cpu")
        if not isinstance(ck, dict) or not {"chars", "state"} <= ck.keys():
            raise ValueError("Missing model")
        return ck
    except Exception as error:
        raise ValueError(f"Unreadable checkpoint: {path}") from error


def train(text, prompt, steps, out, resume=None, validation=None, seed=SEED):
    chars, data, valid = prepare(text, validation)
    train_windows = data.unfold(0, WINDOW + 1, 1)
    scores = baselines(data, valid, len(chars))
    baseline = scores["unigram"]
    encode(chars, prompt)
    if steps < 1:
        raise ValueError("Need positive steps")
    config = dict(
        corpus_sha256=hashlib.sha256(text.encode("utf8")).hexdigest(),
        validation_sha256=None if validation is None else hashlib.sha256(validation.encode()).hexdigest(),
        prompt=prompt, format_version=2, clip=1.0,
        torch_version=str(torch.__version__), threads=torch.get_num_threads(),
        seed=seed, steps=steps, batch_size=BATCH, learning_rate=RATE,
        window=WINDOW, width=WIDTH, heads=HEADS, layers=LAYERS, vocab_size=len(chars),
    )
    signature = {k: v for k, v in config.items() if k != "steps"}
    fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    start = 0
    torch.manual_seed(seed)
    model = GPT(len(chars))
    opt = torch.optim.AdamW(model.parameters(), lr=RATE)
    history = []
    sampler = torch.Generator().manual_seed(seed)
    if resume:
        ck = load_checkpoint(resume)
        if ck.get("fingerprint") != fingerprint or ck["chars"] != chars:
            raise ValueError("Legacy checkpoint or incompatible corpus, prompt or configuration")
        try:
            start = ck["step"]
            history = ck["history"]
            if type(start) is not int or start < 0 or history[-1]["step"] != start:
                raise ValueError("Inconsistent step")
            model.load_state_dict(ck["state"])
            if ck["optimizer"]["param_groups"] != opt.state_dict()["param_groups"]:
                raise ValueError("Incompatible optimizer settings")
            opt.load_state_dict(ck["optimizer"])
            if start:
                for param in model.parameters():
                    state = opt.state[param]
                    if state["step"].item() != start or any(
                        state[key].shape != param.shape for key in ("exp_avg", "exp_avg_sq")
                    ):
                        raise ValueError("Inconsistent optimizer")
            sampler.set_state(ck["sampling_rng"])
            torch.set_rng_state(ck["training_rng"])
        except (KeyError, IndexError, RuntimeError, TypeError, ValueError, AttributeError) as error:
            raise ValueError("Invalid training state") from error
        if steps <= start:
            raise ValueError("--steps must exceed the saved global step")
    config.update(fingerprint=fingerprint, resumed_from=start if resume else None)
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    begin = time.perf_counter()
    for step in range(start, steps + 1):
        if not (resume and step == start) and (step % max(1, steps // 5) == 0 or step == steps):
            with torch.no_grad():
                row = dict(
                    step=step,
                    training=evaluate(model, data),
                    validation=evaluate(model, valid),
                    predictions=probe(model, chars, prompt),
                )
            print(row)
            history.append(row)
            checkpoint = dict(
                chars=chars, state=model.state_dict(), optimizer=opt.state_dict(),
                step=step, history=history, fingerprint=fingerprint,
                training_rng=torch.get_rng_state(), sampling_rng=sampler.get_state(),
            )
            temporary = out / "checkpoint.tmp"
            torch.save(checkpoint, temporary)
            temporary.replace(out / f"{step:06}.pt")
        if step == steps:
            break
        batch = train_windows[torch.randint(len(train_windows), (BATCH,))]
        opt.zero_grad()
        loss(model, batch).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    seconds = time.perf_counter() - begin
    runtime = dict(seconds=seconds, tokens_per_second=(steps - start) * WINDOW * BATCH / seconds)
    if sys.platform == "win32":
        import ctypes
        # PROCESS_MEMORY_COUNTERS starts with two DWORDs and PeakWorkingSetSize.
        counters = (ctypes.c_size_t * 12)()
        if ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(-1), counters, ctypes.sizeof(counters)
        ):
            runtime["peak_working_set_bytes"] = counters[8 // ctypes.sizeof(ctypes.c_size_t)]
    (out / "runtime.json").write_text(json.dumps(runtime, indent=2))
    scores["transformer"] = history[-1]["validation"]
    metrics = dict(prompt=prompt, history=history, unigram_nats=baseline,
                   unknown_targets=int((valid[1:] == len(chars) - 1).sum()),
                   targets=len(valid) - 1, nats=scores,
                   perplexity={k: math.exp(v) for k, v in scores.items()})
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot(history, out / "loss.svg", baseline, start if resume else None)


def plot(rows, path, baseline, restart):
    ceiling = max(baseline, max(r["validation"] for r in rows))
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 290"><rect width="780" height="290" rx="16" fill="#10152e"/><g font-family="monospace" fill="#defaff"><text x="36" y="36" font-size="18">AuroraGPT  /  Validation loss (nats) by step</text>'
    ]
    y = 230 - 150 * baseline / ceiling
    svg.append(f'<path d="M60 {y}h660" stroke="#ffca70" stroke-dasharray="6 5"/>'
               f'<text x="36" y="57" fill="#ffca70">Unigram {baseline:.4f}</text>')
    if restart is not None:
        x = 60 + 660 * restart / rows[-1]["step"]
        svg.append(f'<path d="M{x} 65V240" stroke="#eb96ff" stroke-dasharray="4 4"/>'
                   f'<text x="480" y="57" fill="#eb96ff">Resume at {restart}</text>')
    points = []
    for r in rows:
        x = 60 + 660 * r["step"] / rows[-1]["step"]
        y = 230 - 150 * r["validation"] / ceiling
        points.append(f"{x},{y}")
        svg.append(
            f'<circle cx="{x}" cy="{y}" r="5" fill="#72ebdb"/><text x="{x}" y="{y-14}" text-anchor="middle">{r["validation"]:.3f}</text><text x="{x}" y="266" text-anchor="middle">{r["step"]}</text>'
        )
    path.write_text(
        "".join(svg)
        + '<polyline points="'
        + " ".join(points)
        + '" fill="none" stroke="#72ebdb" stroke-width="3"/></g></svg>'
    )


@torch.no_grad()
def compare(out, prompt):
    paths = sorted(out.glob("*.pt"), key=lambda p: int(p.stem))
    if not paths:
        raise ValueError("No checkpoints found")
    for file in paths:
        ck = load_checkpoint(file)
        chars = ck["chars"]
        model = GPT(len(chars))
        model.load_state_dict(ck["state"])
        print(file.name, probe(model, chars, prompt))
    sampler = torch.Generator().manual_seed(SEED)
    if "sampling_rng" in ck:
        sampler.set_state(ck["sampling_rng"])
    ids = encode(chars, prompt)[None, :]
    for _ in range(120):
        probs = model(ids[:, -WINDOW:])[0, -1].softmax(-1)
        ids = torch.cat((ids, torch.multinomial(probs, 1, generator=sampler)[None, :]), dim=1)
    print("".join(chars[i] for i in ids[0]))


if __name__ == "__main__":
    torch.set_num_threads(2)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["train", "compare"])
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--corpus", type=Path, default=Path("sky.txt"))
    p.add_argument("--out", type=Path, default=Path("run"))
    p.add_argument("--prompt", default="The sky ")
    p.add_argument("--resume", type=Path, help="Trusted training checkpoint, steps is the total")
    p.add_argument("--validation", type=Path, help="Separate UTF-8 validation document")
    a = p.parse_args()
    if a.command == "compare" and (a.resume or a.validation):
        p.error("--resume and --validation require train")
    if a.command == "train":
        train(a.corpus.read_text(encoding="utf8"), a.prompt, a.steps, a.out, a.resume,
              a.validation.read_text(encoding="utf8") if a.validation else None, a.seed)
    else:
        compare(a.out, a.prompt)
