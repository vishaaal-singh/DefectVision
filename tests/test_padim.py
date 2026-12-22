"""PaDiM smoke artifact verification and shared pipeline guards."""
import json
import random
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from scripts.evaluate import load_model_inputs
from scripts.predict import examples
from src import padim
from src.model_io import reload_model
from src.patchcore import fitting_indices, infer, partition

RUN = Path("artifacts/padim/bottle/smoke")


class PadimTests(unittest.TestCase):
    def test_config(self):
        self.assertEqual(padim.config()["batch_size"], 8)
        cfg = padim.config(smoke=True)
        self.assertEqual((cfg["count"], cfg["n_features"], cfg["device"], cfg["batch_size"]), (8, 100, "cpu", 1))
        self.assertEqual(padim.config(smoke=True, device="cuda", threads=2)["threads"], 2)
        self.assertEqual(padim.config()["threads"], 2)
        for invalid in (dict(device="cpu"), dict(n_features=99), dict(category="unknown")):
            with self.assertRaises(ValueError):
                padim.config(**invalid)
        for category, count, experiment in (("metal_nut", 220, "MNT-PD-BASE-001"), ("screw", 320, "SCR-PD-BASE-001")):
            full = padim.config(category=category)
            self.assertEqual(full["experiment_id"], experiment)
            data, _ = partition(full, "fit")
            self.assertEqual(len(fitting_indices(data.rows, full)), count)
            with self.assertRaises(ValueError):
                padim.config(smoke=True, category=category)

    def test_inventory_and_isolation(self):
        cfg = padim.config(smoke=True)
        data, _ = partition(cfg, "fit")
        ids = [data.rows[i]["sample_id"] for i in fitting_indices(data.rows, cfg)]
        self.assertEqual(ids, [f"bottle/train/good/{n}" for n in
                              ("163", "028", "006", "189", "070", "062", "057", "035")])
        with self.assertRaises(ValueError):
            fitting_indices([data.rows[0] | {"label": "1"}], cfg)
        with self.assertRaises(ValueError):
            partition(cfg, "test")
        with self.assertRaises(ValueError):
            load_model_inputs(SimpleNamespace(split="test", algorithm="padim"))

    def test_deterministic_features(self):
        torch.set_num_threads(4)
        cfg = padim.config(smoke=True)
        model = padim.build(cfg, pretrained=False)
        expected = random.Random(42).sample(range(448), 100)
        self.assertEqual(model.idx.tolist(), expected)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        with torch.no_grad():
            features = model.feature_extractor(torch.zeros(1, 3, 224, 224))
            self.assertEqual([list(v.shape) for v in features.values()],
                             [[1, 64, 56, 56], [1, 128, 28, 28], [1, 256, 14, 14]])
            self.assertEqual(model.generate_embedding(features).shape, (1, 100, 56, 56))

    def test_regularized_covariance(self):
        # Eight observations, 100 channels, one spatial position, deliberately rank deficient.
        from anomalib.models.components import MultiVariateGaussian
        embedding = torch.ones(8, 100, 1, 1)
        mean, inverse = MultiVariateGaussian().fit(embedding)
        self.assertEqual(mean.shape, (100, 1))
        self.assertEqual(inverse.shape, (1, 100, 100))
        torch.testing.assert_close(inverse[0], torch.eye(100) / 0.01001)

    @unittest.skipUnless((RUN / "model.pt").is_file(), "requires verified PaDiM smoke artifact")
    def test_artifact(self):
        torch.set_num_threads(4)
        model, cfg = reload_model(RUN / "model.pt", "cpu", "padim")
        padim.check_statistics(model, cfg)
        meta = json.loads((RUN / "metadata.json").read_text())
        self.assertEqual(meta["embeddings"], [8, 100, 56, 56])
        self.assertEqual(model.idx.tolist(), meta["selected_indices"])
        self.assertEqual(len(meta["reload"]), 5)
        for row in meta["reload"]:
            self.assertEqual((row["atol"], row["rtol"]), (1e-5, 1e-6))
            self.assertTrue(np.isfinite(row["max_map_delta"]) and np.isfinite(row["score_delta"]))
            self.assertLessEqual(row["max_tolerance_fraction"], 1.)
        data, _ = partition(cfg, "validation")
        row = examples(data)[0]
        with Image.open(data.root / row["image_path"]) as image:
            score, raw, _ = infer(model, image)
        self.assertTrue(np.isfinite(score) and np.isfinite(raw).all())
        self.assertEqual(raw.shape, (1, 1, 224, 224))
        self.assertAlmostEqual(score, float(raw.max()), places=5)
        del model
        with self.assertRaisesRegex(ValueError, "Expected a full PaDiM"):
            load_model_inputs(SimpleNamespace(split="validation", algorithm="padim", artifact=RUN / "model.pt"))
        with self.assertRaisesRegex(ValueError, "requested algorithm"):
            reload_model(RUN / "model.pt", "cpu", "patchcore")
