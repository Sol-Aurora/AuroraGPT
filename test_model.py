import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from aurora import GPT, baselines, compare, encode, evaluate, load_checkpoint, prepare, train


class Tests(unittest.TestCase):
    def test_causal(self):
        model = GPT(4)
        x = model(torch.tensor([[1, 2, 3], [1, 2, 0]]))
        torch.testing.assert_close(x[0, :2], x[1, :2])

    def test_prompt(self):
        with self.assertRaises(ValueError):
            encode("abc", "x")

    def test_training(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "test"
            train("abcd" * 100, "a", 2, out)
            compare(out, "a")
            self.assertEqual(len(list(out.glob("*.pt"))), 3)
            self.assertTrue((out / "loss.svg").exists())
            config = json.loads((out / "config.json").read_text())
            self.assertEqual(config["corpus_sha256"], hashlib.sha256(b"abcd" * 100).hexdigest())
            self.assertEqual(config["torch_version"], torch.__version__)
            self.assertEqual(config["steps"], 2)
            repeat = Path(d) / "repeat"
            train("abcd" * 100, "a", 2, repeat)
            self.assertEqual((out / "metrics.json").read_bytes(), (repeat / "metrics.json").read_bytes())

    def test_resume(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as d:
            full, resumed = Path(d) / "full", Path(d) / "resumed"
            text = "abcd" * 100
            train(text, "a", 4, full)
            source = full / "000002.pt"
            with self.assertRaises(ValueError):
                train(text[::-1], "a", 4, resumed, source)
            with self.assertRaises(ValueError):
                train(text, "a", 2, resumed, source)
            train(text, "a", 4, resumed, source)
            self.assertEqual((full / "metrics.json").read_bytes(),
                             (resumed / "metrics.json").read_bytes())
            for step in (3, 4):
                a, b = [torch.load(root / f"{step:06}.pt", weights_only=True)
                        for root in (full, resumed)]
                for key in ("state", "optimizer", "training_rng", "sampling_rng"):
                    torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)

    def test_document(self):
        chars, data, valid = prepare("ab" * 20, "a" * 32 + "z")
        self.assertEqual(chars, ["a", "b", "<unk>"])
        self.assertEqual(valid[-1].item(), 2)
        baseline = baselines(data, valid, len(chars))["unigram"]
        self.assertAlmostEqual(baseline, (31 * math.log(43 / 21) + math.log(43)) / 32)

    def test_legacy(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "000001.pt"
            torch.save(dict(chars="ab", state=GPT(2).state_dict()), path)
            compare(Path(d), "a")
            with self.assertRaises(ValueError):
                train("ab" * 200, "a", 2, Path(d) / "new", path)

    def test_target_weighting(self):
        ids = torch.arange(36) % 2
        model = GPT(2)
        with torch.no_grad():
            logits = torch.cat([model(ids[None, :32]), model(ids[None, 32:-1])], 1)
            expected = F.cross_entropy(logits[0], ids[1:]).item()
        self.assertAlmostEqual(evaluate(model, ids), expected, places=6)

    def test_bigram(self):
        scores = baselines(torch.tensor([0, 1, 0]), torch.tensor([0, 1, 2, 1]), 3)
        self.assertAlmostEqual(scores["bigram"], math.log(2 * 4 * 3) / 3)

    def test_leakage(self):
        chars, _, ids = prepare("ab" * 180 + "z" * 40, None)
        self.assertNotIn("z", chars)
        self.assertTrue(torch.all(ids == 2))
        with self.assertRaises(ValueError):
            prepare("ab" * 30, "ab" * 30)

    def test_corrupt(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "source"
            text = "ab" * 200
            train(text, "a", 1, out)
            src = out / "000001.pt"
            dest = Path(d) / "restart"
            with self.assertRaises(ValueError):
                train(text, "a", 2, dest, src, seed=7)
            ck = load_checkpoint(src)
            del ck["optimizer"]
            torch.save(ck, src)
            with self.assertRaisesRegex(ValueError, "Invalid training"):
                train(text, "a", 2, dest, src)
            src.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Unreadable"):
                train(text, "a", 2, dest, src)
            self.assertFalse(dest.exists())
            with self.assertRaises(FileExistsError):
                train(text, "a", 2, out)

    def test_reference(self):
        import xml.etree.ElementTree as ET
        from chart import render
        report = json.loads(Path("study.json").read_text())
        svg = Path("study.svg").read_text(encoding="utf8")
        ET.fromstring(svg)
        self.assertEqual(render(report), svg)
        full = report["runs"]["full"]
        for filename, field in (("sky.txt", "corpus_sha256"), ("held.txt", "validation_sha256")):
            text = Path(filename).read_text(encoding="utf8")
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), full["config"][field])
        self.assertEqual(full["metrics"]["targets"], len(text) - 1)
        self.assertEqual(full["metrics"]["nats"], report["runs"]["restart"]["metrics"]["nats"])
        for key, score in full["metrics"]["nats"].items():
            self.assertAlmostEqual(math.exp(score), full["metrics"]["perplexity"][key])
