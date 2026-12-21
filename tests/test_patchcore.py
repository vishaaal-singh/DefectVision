"""Use the saved smoke run for the integration check, never fit in tests."""
import json
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from scripts.predict import examples, single
from src.patchcore import check_bank, config, fitting_indices, infer, partition, reload_model

RUN = Path("artifacts/patchcore/bottle/smoke")


class PipelineTests(unittest.TestCase):
    def test_configuration(self):
        cpu = config(allow_full_cpu=True)
        self.assertEqual((cpu["device"], cpu["batch_size"], cpu["threads"], cpu["workers"]),
                         ("cpu", 1, 4, 0))
        self.assertEqual(config()["device"], "cuda")
        for override in (dict(smoke=True), dict(category="screw"), dict(ratio=.2)):
            with self.assertRaises(ValueError):
                config(allow_full_cpu=True, **override)
        self.assertEqual(config()["batch_size"], 8)
        self.assertNotIn("count", config())
        self.assertEqual(config(smoke=True)["count"], 8)
        for bad in (dict(device="cpu"), dict(ratio=0), dict(neighbors=0), dict(resolution=256)):
            with self.assertRaises(ValueError):
                config(**bad)

    def test_normal_only(self):
        cfg = config(smoke=True)
        data, _ = partition(cfg, "fit")
        ids = fitting_indices(data.rows, cfg)
        self.assertEqual(ids, fitting_indices(data.rows, cfg))
        self.assertEqual(len(set(ids)), 8)
        with self.assertRaises(ValueError):
            fitting_indices([data.rows[0] | {"label": "1"}], cfg)
        with self.assertRaises(ValueError):
            partition(cfg, "test")
        validation, _ = partition(cfg, "validation")
        with self.assertRaises(ValueError):
            fitting_indices(validation.rows, cfg)
        with self.assertRaises(ValueError):
            single(data.root / "bottle/test/good/unlisted.png", validation)
        self.assertEqual(len(examples(validation)), 5)

    def test_bad_banks(self):
        for bank in (torch.empty(0), torch.full((2, 3), float("nan"))):
            with self.assertRaises(ValueError):
                check_bank(bank, (2, 3))

    @unittest.skipUnless((RUN / "model.pt").exists(), "generate the smoke artifact first")
    def test_reload(self):
        torch.set_num_threads(4)
        model, cfg = reload_model(RUN / "model.pt")
        self.assertFalse(model.training)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        check_bank(model.memory_bank, (627, 1536))
        meta = json.loads((RUN / "metadata.json").read_text())
        self.assertEqual(meta["embeddings"], [6272, 1536])
        self.assertLessEqual(meta["reload"]["max_map_delta"], 1e-6)
        self.assertLessEqual(meta["reload"]["score_delta"], 1e-6)
        data, digest = partition(cfg, "validation")
        self.assertEqual(digest, meta["manifest_sha256"])
        with Image.open(data.root / data.rows[0]["image_path"]) as image:
            score, raw, _ = infer(model, image)
        self.assertEqual(raw.shape, (1, 1, 224, 224))
        self.assertTrue(np.isfinite(score) and np.isfinite(raw).all())
        # Reload into a different instance and compare all pixels.
        del model
        restored, _ = reload_model(RUN / "model.pt")
        with Image.open(data.root / data.rows[0]["image_path"]) as image:
            second, other, _ = infer(restored, image)
        np.testing.assert_allclose(score, second, atol=1e-6, rtol=0)
        np.testing.assert_allclose(raw, other, atol=1e-6, rtol=0)
