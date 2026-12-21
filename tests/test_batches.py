"""Exercise the shared loader without any final test inputs."""
import unittest

import torch
from anomalib.data import ImageBatch
from PIL import Image
from torch.utils.data import DataLoader, Subset

from src.dataset import ManifestDataset, REFERENCE, preprocess


class BatchTests(unittest.TestCase):
    def test_normalization(self):
        image = preprocess(Image.new("L", (17, 19), 128))
        self.assertEqual(image.dtype, torch.float32)
        mean = torch.tensor([.485, .456, .406])
        std = torch.tensor([.229, .224, .225])
        expected = ((128 / 255 - mean) / std)[:, None, None]
        torch.testing.assert_close(image, expected.expand(3, 224, 224))

    def test_filter(self):
        fit = ManifestDataset("bottle", "fit")
        val = ManifestDataset("bottle", "validation")
        self.assertEqual((len(fit), len(val)), (209, 21))
        self.assertTrue(all(r["image_path"].startswith("bottle/train/good/") for r in fit.rows))
        self.assertTrue(all(r["split"] == "validation" for r in val.rows))
        with self.assertRaises(ValueError):
            ManifestDataset("bottle", "test")

    def test_collate(self):
        for category in REFERENCE:
            for split in ("fit", "validation"):
                dataset = ManifestDataset(category, split)
                selected = Subset(dataset, [0, 1]) if split == "fit" else dataset
                loader = DataLoader(selected, batch_size=8, collate_fn=dataset.collate_fn)
                for batch in loader:
                    self.assertIsInstance(batch, ImageBatch)
                    n = len(batch.image)
                    self.assertEqual(batch.image.shape, (n, 3, 224, 224))
                    self.assertEqual(batch.gt_label.shape, (n,))
                    self.assertEqual(batch.gt_mask.shape, (n, 224, 224))
                    self.assertTrue(torch.equal(batch.gt_mask.flatten(1).any(1),
                                                batch.gt_label.bool()))
