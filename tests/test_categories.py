"""Verify the category identities, split isolation and legacy compatibility."""
import json
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

from scripts.evaluate import load_model_inputs
from scripts.predict import single
from src.calibration import Calibration
from src.categories import SPECS, frozen_rows, probe_row
from src.patchcore import config, fitting_indices, partition
from src.categories import digest


class CategoryTests(unittest.TestCase):
    def test_frozen_inventory(self):
        for name, spec in SPECS.items():
            cfg = config(category=name)
            fit, val = frozen_rows(name)
            data, _ = partition(cfg, "fit")
            self.assertEqual(len(fit), len(data))
            self.assertEqual(fitting_indices(data.rows, cfg), list(range(spec["fit"])))
            self.assertEqual(len(val), sum(spec["validation"].values()))
            row = probe_row(name, val)
            self.assertEqual(row["sample_id"], spec["probe"])
            with self.assertRaises(ValueError):
                fitting_indices(data.rows[:-1], cfg)
            with self.assertRaises(ValueError):
                partition(cfg, "test")
            with self.assertRaises(ValueError):
                single(Path("data/mvtec_ad/bottle/test/unknown.png"), data)

    def test_screw_masks_and_channels(self):
        torch.set_num_threads(4)
        data, _ = partition(config(category="screw"), "validation")
        for i, row in enumerate(data.rows):
            item = data[i]
            self.assertEqual(tuple(item.image.shape), (3, 224, 224))
            self.assertEqual(bool(item.gt_mask.any()), row["label"] == "1")
            # Replication precedes normalization; invert normalization to test.
            with Image.open(data.root / row["image_path"]) as image:
                if image.mode == "L":
                    rgb = item.image * torch.tensor([.229, .224, .225])[:, None, None] + torch.tensor([.485, .456, .406])[:, None, None]
                    torch.testing.assert_close(rgb[0], rgb[1], atol=1e-6, rtol=0)
                    torch.testing.assert_close(rgb[0], rgb[2], atol=1e-6, rtol=0)

    def test_artifact_category_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "model.pt"
            artifact.with_name("metadata.json").write_text(json.dumps({
                "smoke": False, "algorithm": "PatchCore", "config": config(category="metal_nut")
            }))
            args = SimpleNamespace(split="validation", algorithm="patchcore", artifact=artifact,
                                   category="screw", experiment_id="SCR-PC-BASE-001")
            with self.assertRaisesRegex(ValueError, "category"):
                load_model_inputs(args)
            args.category = "metal_nut"
            with self.assertRaisesRegex(ValueError, "Experiment ID/category"):
                load_model_inputs(args)

    def test_calibration_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "calibration.json"
            cal = Calibration(algorithm="PatchCore", category="metal_nut", experiment_id="MNT-PC-BASE-001",
                              model_sha256="a"*64, manifest_sha256=SPECS["metal_nut"]["manifest"],
                              config_sha256="b"*64, sample_count=30, image_threshold=1., pixel_threshold=2.,
                              versions={"torch": "test"})
            cal.save(path)
            known = dict(model_sha256=cal.model_sha256, manifest_sha256=cal.manifest_sha256)
            self.assertEqual(cal, Calibration.load(path, **known, category="metal_nut", config_sha256="b"*64))
            with self.assertRaisesRegex(ValueError, "category"):
                Calibration.load(path, **known, category="screw")
            with self.assertRaisesRegex(ValueError, "configuration"):
                Calibration.load(path, **known, config_sha256="c"*64)

    def test_subset_input_hashes(self):
        from hpc import verify_inputs
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            category = "metal_nut"
            fit = {"image_path": "metal_nut/train/good/000.png"}
            probe = {"image_path": "metal_nut/test/bent/006.png"}
            files = {}
            for row in (fit, probe):
                path = Path("data/mvtec_ad") / row["image_path"]
                path.parent.mkdir(parents=True)
                path.write_bytes(b"fixture")
                files[row["image_path"]] = digest(path)
            manifest = Path("manifests/metal_nut.csv")
            manifest.parent.mkdir()
            manifest.write_bytes(b"manifest")
            subset = Path("data/raw/metal_nut-fit-probe.tar")
            subset.parent.mkdir()
            subset.write_bytes(b"subset")
            index = subset.with_suffix(".json")
            spec = dict(archive="a"*64, manifest=digest(manifest))
            index.write_text(json.dumps(dict(category=category, original_sha256=spec["archive"],
                                             manifest_sha256=spec["manifest"], subset_sha256=digest(subset), files=files)))
            weights = Path(verify_inputs.REVISION) / "model.safetensors"
            weights.parent.mkdir()
            weights.write_bytes(b"weights")
            with patch.object(verify_inputs, "SPECS", {category: spec}), \
                 patch.object(verify_inputs, "frozen_rows", return_value=([fit], [probe])), \
                 patch.object(verify_inputs, "probe_row", return_value=probe), \
                 patch.object(verify_inputs, "hf_hub_download", return_value=weights), \
                 patch.object(verify_inputs, "WEIGHT_HASH", digest(weights)):
                verify_inputs.verify(category)
                (Path("data/mvtec_ad") / fit["image_path"]).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Selected image hash mismatch"):
                    verify_inputs.verify(category)
