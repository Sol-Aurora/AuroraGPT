"""A CPU-sized character language model with checkpoint probes."""

import argparse, hashlib, json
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


def train(text, prompt, steps, out):
    chars = "".join(sorted(set(text)))
    encode(chars, prompt)
    if len(text) < 340 or steps < 1 or len(chars) < 2:
        raise ValueError("Need 340+ characters, 2+ symbols and positive steps")
    data = encode(chars, text)
    split = int(0.9 * len(data))
    train_windows = data[:split].unfold(0, WINDOW + 1, 1)
    valid = data[split:].unfold(0, WINDOW + 1, 1)
    valid = valid[:: max(1, len(valid) // 64)][:64]
    out.mkdir(parents=True, exist_ok=False)
    config = dict(
        corpus_sha256=hashlib.sha256(text.encode("utf8")).hexdigest(),
        torch_version=torch.__version__, threads=torch.get_num_threads(),
        seed=SEED, steps=steps, batch_size=BATCH, learning_rate=RATE,
        window=WINDOW, width=WIDTH, heads=HEADS, layers=LAYERS, vocab_size=len(chars),
    )
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    torch.manual_seed(SEED)
    model = GPT(len(chars))
    opt = torch.optim.AdamW(model.parameters(), lr=RATE)
    history = []
    for step in range(steps + 1):
        if step % max(1, steps // 5) == 0 or step == steps:
            with torch.no_grad():
                row = dict(
                    step=step,
                    validation=round(loss(model, valid).item(), 4),
                    predictions=probe(model, chars, prompt),
                )
            print(row)
            history.append(row)
            torch.save(
                dict(chars=chars, state=model.state_dict()), out / f"{step:06}.pt"
            )
        if step == steps:
            break
        batch = train_windows[torch.randint(len(train_windows), (BATCH,))]
        opt.zero_grad()
        loss(model, batch).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    (out / "metrics.json").write_text(
        json.dumps(dict(prompt=prompt, history=history), indent=2)
    )
    plot(history, out / "loss.svg")


def plot(rows, path):
    ceiling = max(r["validation"] for r in rows) or 1
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 290"><rect width="780" height="290" rx="16" fill="#10152e"/><g font-family="monospace" fill="#defaff"><text x="36" y="36" font-size="18">AuroraGPT  /  Validation loss (nats) by step</text>'
    ]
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
        ck = torch.load(file, weights_only=True, map_location="cpu")
        chars = ck["chars"]
        model = GPT(len(chars))
        model.load_state_dict(ck["state"])
        print(file.name, probe(model, chars, prompt))
    torch.manual_seed(SEED)
    ids = encode(chars, prompt)[None, :]
    for _ in range(120):
        probs = model(ids[:, -WINDOW:])[0, -1].softmax(-1)
        ids = torch.cat((ids, torch.multinomial(probs, 1)[None, :]), dim=1)
    print("".join(chars[i] for i in ids[0]))


if __name__ == "__main__":
    torch.set_num_threads(2)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["train", "compare"])
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--corpus", type=Path, default=Path("sky.txt"))
    p.add_argument("--out", type=Path, default=Path("run"))
    p.add_argument("--prompt", default="The sky ")
    a = p.parse_args()
    if a.command == "train":
        train(a.corpus.read_text(encoding="utf8"), a.prompt, a.steps, a.out)
    else:
        compare(a.out, a.prompt)
