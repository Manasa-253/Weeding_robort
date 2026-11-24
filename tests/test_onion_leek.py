import unittest

try:
    import torch

    from scripts.train_crop_weed import loss_fn
    from scripts.train_onion_leek import IGNORE, masked_loss
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "AI dependencies are not installed")
class MaskedLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.logits = torch.randn(2, 3, 16, 16)
        self.target = torch.randint(0, 3, (2, 16, 16))
        self.weights = torch.tensor([0.4, 2.0, 1.5])

    def test_matches_plain_loss_without_ignored_pixels(self):
        a = masked_loss(self.logits, self.target, self.weights)
        self.assertAlmostEqual(a.item(), loss_fn(self.logits, self.target, self.weights).item(), places=5)

    def test_ignored_pixels_do_not_change_loss(self):
        self.target[:, :8] = IGNORE
        a = masked_loss(self.logits, self.target, self.weights).item()
        changed = self.logits.clone()
        changed[:, :, :8] += 5 * torch.randn(2, 3, 8, 16)
        self.assertAlmostEqual(a, masked_loss(changed, self.target, self.weights).item(), places=5)


if __name__ == "__main__":
    unittest.main()
