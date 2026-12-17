from aurora import *
import unittest, tempfile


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
