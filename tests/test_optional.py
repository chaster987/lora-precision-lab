import importlib.util
import unittest

TORCH = importlib.util.find_spec("torch") is not None
PIXELS = all(importlib.util.find_spec(module) for module in ("PIL", "cv2", "numpy"))


@unittest.skipUnless(TORCH, "optional PyTorch reference")
class TensorTests(unittest.TestCase):
    def test_cross_terms_and_cancellation(self):
        import torch

        from lora_precision.reference import energy, gram

        base = torch.zeros(2, 2)
        diff = torch.ones_like(base)
        # Two updates cancel exactly. Independent per-adapter scores would add to four.
        b = torch.tensor([[1.0, -1.0]])
        self.assertEqual(energy(base, diff, gram(b)).item(), 0)
        self.assertEqual(energy(base, diff, gram(b.abs())).item(), 8)

    def test_gate_and_direct_readout(self):
        import torch

        from lora_precision.reference import energy, gram

        rng = torch.Generator().manual_seed(1)
        b = torch.randn(9, 4, generator=rng)
        h = torch.randn(5, 4, generator=rng).bfloat16()
        candidate = torch.randn(5, 4, generator=rng).bfloat16()
        gate = torch.arange(9).reshape(-1, 1)
        correct = ((candidate.float() - h.float()) @ (b * gate).T).square().sum()
        torch.testing.assert_close(energy(h, candidate, gram(b * gate)), correct)
        self.assertGreater(correct.item(), 0)
        self.assertEqual(energy(h, h, gram(b)).item(), 0)

    def test_zero_rows_and_shapes(self):
        import torch

        from lora_precision.reference import energy, project_cpu

        x = torch.tensor([[0.0, 0.0], [2.0, 0.0]])
        a = torch.tensor([[0.0, 0.0], [3.0, -3.0]])
        self.assertEqual(project_cpu(x, a).tolist(), [[0.0, 0.0], [0.0, 6.0]])
        for wrong in (a[:1], a.reshape(-1), a.int()):
            with self.assertRaises(ValueError):
                energy(x, wrong, a)
        with self.assertRaises(ValueError):
            energy(x, x, a[:1])

    def test_second_pass(self):
        from lora_precision.reference import demo

        groups, delta = demo()
        self.assertEqual(len(groups), 8)
        self.assertGreater(delta, 0)
        self.assertLess(delta, 1)


@unittest.skipUnless(PIXELS, "optional CPU pixel check")
class PixelTests(unittest.TestCase):
    def test_black_and_constant(self):
        import numpy as np

        from lora_precision.pixels import metrics

        image = np.zeros((12, 15, 3), dtype=np.uint8)
        self.assertEqual(metrics(image, image), {"mae": 0.0, "ssim": 1.0})
        self.assertEqual(metrics(image, image + 10)["mae"], 10)
        self.assertAlmostEqual(metrics(image, image + 10)["ssim"], 6.5025 / 106.5025, places=6)
        with self.assertRaises(ValueError):
            metrics(image[:9], image[:9])

    def test_all_published_pairs(self):
        from lora_precision.pixels import audit_pixels

        results = audit_pixels()
        self.assertEqual(len(results), 6)
        self.assertAlmostEqual(results["alpine_9103"]["mae"], 6.974828, places=5)
