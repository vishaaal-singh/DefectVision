"""Shared model inputs. Disable Anomalib's pre_processor with this loader."""
import csv
from pathlib import Path

import torch
from anomalib.data import ImageBatch, ImageItem
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import normalize, pil_to_tensor

from scripts.splits import OUT, ROOT, REFERENCE, record

SIZE = (224, 224)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def preprocess(image: Image.Image) -> torch.Tensor:
    rgb = image.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR)
    return normalize(pil_to_tensor(rgb).float() / 255, MEAN, STD)


class ManifestDataset(Dataset):
    collate_fn = staticmethod(ImageBatch.collate)

    def __init__(self, category, split, root=ROOT, manifests=OUT, *, allow_test=False):
        if category not in REFERENCE or split not in {"fit", "validation", "test"}:
            raise ValueError("Unknown category or split")
        if split == "test" and not allow_test:
            raise ValueError("Held-out access requires explicit opt-in")
        self.root = Path(root)
        with (Path(manifests) / f"{category}.csv").open(newline="") as stream:
            self.rows = [row for row in csv.DictReader(stream) if row["split"] == split]
        if not self.rows:
            raise ValueError("Empty split")
        for row in self.rows:
            path = Path(row["image_path"])
            expected = "train" if split == "fit" else "test"
            if (path.parts[:2] != (category, expected) or ".." in path.parts
                    or row != record(path, split) or (split == "fit" and row["label"] != "0")):
                raise ValueError(f"Invalid manifest entry {path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = self.root / row["image_path"]
        with Image.open(path) as image:
            tensor = preprocess(image)
        mask = torch.zeros(SIZE, dtype=torch.bool)
        mask_path = row["mask_path"]
        if mask_path:
            mask_path = str(self.root / mask_path)
            with Image.open(mask_path) as image:
                mask = pil_to_tensor(image.resize(SIZE, Image.Resampling.NEAREST))[0] > 0
        return ImageItem(image=tensor, gt_label=int(row["label"]), gt_mask=mask,
                         image_path=str(path), mask_path=mask_path)
