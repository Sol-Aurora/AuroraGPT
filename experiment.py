"""Run the CPU study in isolated processes, keeping all weights local."""
import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path


def study(root):
    root.mkdir(parents=True, exist_ok=False)
    report = dict(os=platform.platform(), python=platform.python_version(), runs={})
    for name, steps, seed in [
        ("full", 200, 42), ("first", 100, 42), ("restart", 200, 42),
        ("seed7", 200, 7), ("seed19", 200, 19)
    ]:
        folder = root / name
        args = [sys.executable, "aurora.py", "train", "--validation", "held.txt",
                "--steps", str(steps), "--seed", str(seed), "--out", str(folder)]
        if name == "restart":
            args.extend(["--resume", str(root / "first/000100.pt")])
        start = time.perf_counter()
        subprocess.run(args, check=True)
        wall = time.perf_counter() - start
        run = {key: json.loads((folder / (key + ".json")).read_text())
               for key in ("config", "metrics", "runtime")}
        run["wall_seconds"] = wall
        report["runs"][name] = run
    return report


def verify(root, report):
    import torch
    from aurora import GPT, encode, evaluate, baselines, load_checkpoint, WINDOW

    torch.set_num_threads(2)
    runs = report["runs"]
    a, b = runs["full"]["metrics"], runs["restart"]["metrics"]
    common = {r["step"]: r for r in a["history"]}
    for row in b["history"]:
        if row["step"] in common and row != common[row["step"]]:
            raise AssertionError("Different probe at step " + str(row["step"]))
    left, right = [load_checkpoint(root / name / "000200.pt") for name in ("full", "restart")]
    for key in ("optimizer", "training_rng", "sampling_rng"):
        torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)

    # Replay as many characters as in the held-out document, from the training prefix.
    chars = left["chars"]
    data = encode(chars, Path("sky.txt").read_text(encoding="utf8"))
    replay = data[:a["targets"] + 1]
    model = GPT(len(chars))
    model.load_state_dict(left["state"])
    report["replay_nats"] = baselines(data, replay, len(chars))
    report["replay_nats"]["transformer"] = evaluate(model, replay)

    @torch.no_grad()
    def distribution(ck):
        model = GPT(len(ck["chars"]))
        model.load_state_dict(ck["state"])
        context = encode(ck["chars"], a["prompt"])[None, -WINDOW:]
        return model(context)[0, -1].softmax(-1)

    report["max_parameter_delta"] = max(
        (v - right["state"][key]).abs().max().item() for key, v in left["state"].items()
    )
    report["max_probability_delta"] = (distribution(left) - distribution(right)).abs().max().item()
    if report["max_parameter_delta"] or report["max_probability_delta"]:
        raise AssertionError("Final states differ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    root = parser.parse_args().out
    from chart import render
    results = study(root)
    verify(root, results)
    (root / "results.json").write_text(json.dumps(results, indent=2))
    (root / "results.svg").write_text(render(results), encoding="utf8")
