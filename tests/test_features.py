"""Opt in to a single cached-backbone pass. No downloads during testing."""
import os
import unittest

import torch


@unittest.skipUnless(os.getenv("HF_HUB_OFFLINE") == "1", "requires offline pretrained cache")
class FeatureTests(unittest.TestCase):
    def test_frozen_features(self):
        from scripts.features import extract, load_backbone
        from src.dataset import ManifestDataset

        model = load_backbone()
        self.assertFalse(any(m.training for m in model.modules()))
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        image = ManifestDataset("bottle", "fit")[0].image
        features, grid, flat, _ = extract(model, image.unsqueeze(0))
        self.assertEqual(features["layer2"].shape, (1, 512, 28, 28))
        self.assertEqual(features["layer3"].shape, (1, 1024, 14, 14))
        self.assertEqual(grid.shape, (1, 1536, 28, 28))
        self.assertEqual(flat.shape, (784, 1536))
        for value in [*features.values(), grid, flat]:
            self.assertFalse(value.requires_grad)
            self.assertEqual(value.dtype, torch.float32)
            self.assertTrue(torch.isfinite(value).all())
        self.assertEqual(model.memory_bank.numel(), 0)
