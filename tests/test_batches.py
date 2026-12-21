"""Exercise installed Anomalib collation with no model or final test inputs."""
import csv
import unittest

import torch
from anomalib.data import ImageBatch, ImageItem
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms.functional import pil_to_tensor

from scripts.splits import OUT, REFERENCE, ROOT


def sample(row):
    if row["split"] not in {"fit", "validation"}:
        raise ValueError("Restricted to fit and validation")
    path = ROOT / row["image_path"]
    with Image.open(path) as im:
        image = pil_to_tensor(im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR))
    mask = torch.zeros((224, 224), dtype=torch.bool)
    if row["mask_path"]:
        with Image.open(ROOT / row["mask_path"]) as im:
            mask = pil_to_tensor(im.resize((224, 224), Image.Resampling.NEAREST))[0] > 0
    return ImageItem(image=image.float() / 255, gt_label=int(row["label"]),
                     gt_mask=mask, image_path=str(path), mask_path=row["mask_path"])


class BatchTests(unittest.TestCase):
    def test_collate(self):
        for category in REFERENCE:
            with (OUT / f"{category}.csv").open() as f:
                rows = list(csv.DictReader(f))
            for split in ("fit", "validation"):
                selected = [r for r in rows if r["split"] == split]
                if split == "fit":
                    selected = selected[:2]
                loader = DataLoader([sample(r) for r in selected], batch_size=8,
                                    collate_fn=ImageBatch.collate)
                for batch in loader:
                    self.assertIsInstance(batch, ImageBatch)
                    n = len(batch.image)
                    self.assertEqual(batch.image.shape, (n, 3, 224, 224))
                    self.assertEqual(batch.gt_label.shape, (n,))
                    self.assertEqual(batch.gt_mask.shape, (n, 224, 224))
                    self.assertTrue(torch.equal(batch.gt_mask.flatten(1).any(1),
                                                batch.gt_label.bool()))
