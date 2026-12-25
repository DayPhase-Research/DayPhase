"""CPU regression checks on asymmetric synthetic inputs. No external data required."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from compare import compare, holm, sign_p
from dayphase import PROBES, DayPhase
from prepare import CONFIG, DATASETS, decimal_values, scale
from replay import positive_scale, rates
from run import (
    VARIANTS,
    configure,
    fit,
    learning_rate,
    load_model,
    metric_sums,
    reuse,
    windows,
)


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        configure(593641931)

    def test_models(self):
        expected = {144: [45113, 43817, 42097], 288: [86729, 85433, 83713]}
        for h, counts in expected.items():
            x = torch.randn(2, 5 * h, 3)
            for model, n in zip(VARIANTS, counts, strict=True):
                net = DayPhase(h, model).eval()
                self.assertEqual(sum(p.numel() for p in net.parameters()), n)
                y, w, v = net(x, return_weights=True)
                self.assertEqual(y.shape, (2, h, 3))
                self.assertEqual(w.shape, (2, 3, 5, h))
                torch.testing.assert_close(w, v)
                initial = torch.tensor([0.16, 0.18, 0.20, 0.22, 0.24])[None, :, None, None]
                torch.testing.assert_close(y, (x.reshape(2, 5, h, 3) * initial).sum(1))

    def test_window_and_channel_axes(self):
        net = DayPhase().eval()
        with torch.no_grad():
            for param in net.parameters():
                param.add_(torch.randn_like(param) * 0.02)
        x = torch.randn(2, 720, 5)
        y = net(x)
        perm = [2, 4, 1, 3, 0]
        torch.testing.assert_close(net(x[:, :, perm]), y[:, :, perm])
        shift = torch.arange(5).float()[None, None]
        torch.testing.assert_close(net(x + shift), y + shift)
        self.assertTrue(torch.isfinite(net(torch.zeros_like(x))).all())
        with self.assertRaises(ValueError):
            net(x[:, :-1])

    def test_frozen_changes(self):
        net = DayPhase().eval()
        x = torch.randn(2, 720, 3)
        with torch.no_grad():
            for param in net.parameters():
                param.add_(torch.randn_like(param) * 0.02)
            y = net(x)
            for probe in PROBES:
                z = net(x, probe=probe)
                self.assertTrue(torch.isfinite(z).all())
                self.assertFalse(torch.equal(y, z), probe)
            _, w, v = net(x, return_weights=True, probe="tied")
            torch.testing.assert_close(w, v)
            torch.testing.assert_close(y, net(x), rtol=0, atol=0)
        with self.assertRaises(ValueError):
            net.train()(x, probe="no_global")

    def test_initial_gradient_and_update(self):
        net = DayPhase()
        opt = torch.optim.Adam(net.parameters(), lr=0.001)
        x, target = torch.randn(2, 720, 3), torch.randn(2, 144, 3)
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            torch.nn.functional.mse_loss(net(x), target).backward()
            for param in net.parameters():
                self.assertIsNotNone(param.grad)
                self.assertTrue(torch.isfinite(param.grad).all())
            # The zero output matrices block upstream gradients only at initialization.
            for layer in (net.U0, net.gate.l1.weight, net.gate.l2.weight):
                self.assertEqual(bool(layer.grad.abs().sum() > 0), step > 0)
            opt.step()

    def test_synthetic_selection_and_reload(self):
        h = 24
        net = DayPhase(h)
        w = torch.randn(5, 6 * h, 3)
        mu, sd = torch.zeros(3).double(), torch.ones(3).double()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            state, epoch = fit(net, w[:3], w[3:], mu, sd, 42)
        self.assertTrue(1 <= epoch <= 20)
        self.assertEqual(len(out.getvalue().splitlines()), 20)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            torch.save(state, path)
            restored = load_model(path, h, "dayphase", "cpu")
            x = w[:, : 5 * h]
            torch.testing.assert_close(net.eval()(x), restored(x), rtol=0, atol=0)


class ProtocolTests(unittest.TestCase):
    def test_boundaries(self):
        for spec in DATASETS.values():
            t, h = spec["length"], spec["H"]
            tr, dev = spec["train_end"], spec["dev_end"]
            self.assertEqual((dev, tr), (4 * t // 5, 7 * dev // 8))
            a = torch.arange(t).view(-1, 1)
            for key, start, end in (("train", 5 * h, tr), ("dev", tr, dev), ("test", dev, t)):
                chunk = windows(a, h, start, end)
                self.assertEqual(len(chunk), spec[key + "_windows"])
                self.assertEqual(chunk[0, 5 * h, 0].item(), start)
                self.assertEqual(chunk[-1, -1, 0].item(), end - 1)

    def test_preprocess(self):
        arr = np.array([[0.0, 2.0], [4.0, 2.0], [999.0, 20.0]])
        mu, sd = scale(arr, 2)
        np.testing.assert_equal(mu, [2, 2])
        np.testing.assert_equal(sd, [2, 1])
        np.testing.assert_equal(decimal_values(["3.5", "-2.25", "0"]), [3.5, -2.25, 0])
        with self.assertRaises(ValueError):
            decimal_values(["1", "nan"])
        np.testing.assert_allclose(
            [learning_rate(e) for e in (1, 4, 5, 6)], [0.001, 0.001, 0.0009, 0.00081]
        )

    def test_controls_and_metrics(self):
        x = torch.tensor([1.0, 8.0, 3.0, 2.0, 6.0]).view(1, 5, 1)
        for rule, expected in (("yesterday", 6), ("median5", 3), ("mean5", 4)):
            self.assertEqual(reuse(x, rule).item(), expected)
        p = torch.tensor([[[0.0, 2.0, -1.0]]])
        y = torch.tensor([[[0.0, 1.0, 1.0]]])
        sums = metric_sums(p, y, torch.tensor([0.0, 1.0, 0.0]), torch.tensor([1.0, 2.0, 1.0]))
        torch.testing.assert_close(sums, torch.tensor([5.0, 3.0, 250.0], dtype=torch.float64))
        with self.assertRaises(ValueError):
            metric_sums(p, y[:, :, :1], 0.0, 1.0)

    def test_rates(self):
        q = positive_scale(np.array([[0, 0], [2, 0], [2, 0]]))
        np.testing.assert_equal(q, [2, 1])
        np.testing.assert_equal(rates(np.array([[-1.0, 2.01], [3.99, 0.0]]), q), [[0, 40], [39, 0]])

    def test_pairing(self):
        self.assertEqual(sign_p(0, 0), 1.0)
        self.assertEqual(sign_p(32, 0), 2.0**-31)
        np.testing.assert_allclose(holm([0.08, 0.01, 0.02]), [0.08, 0.03, 0.04])
        rows = [
            {
                "dataset": name,
                "model": model,
                "seed": seed,
                "windows": spec["test_windows"],
                "split": "test",
                "mse": value,
                "mae": value,
                "smape": 12.0,
            }
            for name, spec in DATASETS.items()
            for seed in CONFIG["seeds"]
            for model, value in (("dayphase", 1.0), ("fremer", 2.0))
        ]
        report = compare(rows[::-1])
        self.assertEqual(len(report), 21)
        for entry in report:
            count = 12 if entry["group"] == "bytedance" else 9
            expected = 1.0 if entry["metric"] == "smape" else count * 2.0**-31
            self.assertEqual(entry["holm"], expected)
        with self.assertRaises(ValueError):
            compare(rows[:-1])
        with self.assertRaises(ValueError):
            compare(rows + [rows[0]])


if __name__ == "__main__":
    unittest.main()
