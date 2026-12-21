import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from scripts.evaluate import evaluate, patchcore_inputs
from src.calibration import Calibration
from src.evaluation import (classify, image_metrics, pixel_metrics, select_image_threshold,
                            select_pixel_threshold, threshold_curve)

IDENTITY = dict(algorithm="Synthetic", category="fixture", experiment_id="test",
                model_sha256="a"*64, manifest_sha256="b"*64)


class EvaluationTests(unittest.TestCase):
    def test_ranking(self):
        for scores, auc, ap in [([-4, 5], 1, 1), ([5, -4], 0, .5), ([3, 3], .5, .5)]:
            result = image_metrics([0, 1], scores, 1)
            self.assertEqual(result["auroc"], auc)
            self.assertEqual(result["average_precision"], ap)

    def test_counts_and_pooling(self):
        y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
        s = np.array([3, 2, 1, 2, 0, 0, 0, 0])
        result = image_metrics(y, s, 2)
        for name, expected in dict(tp=2, tn=4, fp=1, fn=1, fpr=.2, fnr=1/3, precision=2/3,
                                   recall=2/3, f1=2/3, accuracy=.75, iou=.5).items():
            self.assertAlmostEqual(result[name], expected)
        self.assertEqual(pixel_metrics(y.reshape(2, 2, 2), s.reshape(2, 2, 2), 2), result)
        np.testing.assert_array_equal(classify([1, 2, 3], 2), [False, True, True])

    def test_exact_tie(self):
        # Selecting all four and selecting just the top one both yield 2/3.
        y, s = np.array([1, 0, 0, 1]), np.array([-1., 1., 2., 3.])
        t, _, _, f1 = threshold_curve(y, s)
        np.testing.assert_array_equal(t, s)
        np.testing.assert_allclose(f1, [2/3, .4, .5, 2/3])
        result = select_image_threshold(y, s, split="validation")
        self.assertEqual((result["threshold"], result["recall"], result["ties"]), (-1, 1, 2))
        self.assertEqual(select_pixel_threshold(y[None], s[None], split="validation"), result)
        self.assertEqual(select_image_threshold([0, 1], [7, 7], split="validation")["candidates"], 1)

    def test_undefined(self):
        for value in [0, 1]:
            y = [[value, value]]
            result = pixel_metrics(y, [[1, 2]], 3)
            for key in ("auroc", "average_precision", "precision"):
                self.assertIsNone(result[key])
            if value == 0:
                for key in ("recall", "f1", "iou", "fnr"):
                    self.assertIsNone(result[key])
            else:
                self.assertIsNone(result["fpr"])
                self.assertEqual(result["f1"], 0)
            with self.assertRaises(ValueError):
                select_pixel_threshold(y, [[1, 2]], split="validation")

    def test_invalid(self):
        for bad in [np.nan, np.inf, -np.inf]:
            with self.assertRaises(ValueError):
                image_metrics([0, 1], [bad, 2], 1)
            with self.assertRaises(ValueError):
                pixel_metrics([[0, 1]], [[1, 2]], bad)
        for y, s in [([], []), ([1, 0], [1]), ([0, 2], [0, 1])]:
            with self.assertRaises(ValueError):
                image_metrics(y, s, 1)
        with self.assertRaises(ValueError):
            pixel_metrics([[0, 1]], [[1], [2]], 1)

    def test_isolation(self):
        with self.assertRaises(ValueError):
            patchcore_inputs(SimpleNamespace(split="test"))
        for fun in (select_image_threshold, select_pixel_threshold):
            with self.assertRaises(ValueError):
                fun([0, 1], [1, 2], split="test")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "metadata.json").write_text('{"smoke":true}')
            with self.assertRaisesRegex(ValueError, "full PatchCore"):
                patchcore_inputs(SimpleNamespace(split="validation", artifact=folder / "model.pt"))

    def test_synthetic_pipeline_and_round_trip(self):
        class Fixture:
            rows = [dict(sample_id=str(i), split="validation", defect_type=kind)
                    for i, kind in enumerate(["good", "spot"])]
            seen = []

            def __getitem__(self, i):
                self.seen.append(i)
                mask = torch.zeros(224, 224, dtype=torch.bool)
                if i:
                    mask[:50] = True
                return SimpleNamespace(image=mask.float().repeat(3, 1, 1),
                                       gt_label=torch.tensor(i), gt_mask=mask)

        def predict(x):
            return float(x.max() * 7), x[0].numpy() * 3

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "synthetic"
            evaluate(Fixture(), predict, IDENTITY, folder)
            self.assertEqual(Fixture.seen, [0, 1])
            self.assertEqual(len(list(folder.glob("*.png"))), 3)
            metrics = json.loads((folder / "metrics.json").read_text())
            self.assertEqual(metrics["pixel"]["iou"], 1)
            path = folder / "calibration.json"
            schema = json.loads(Path("configs/calibration.schema.json").read_text())
            self.assertEqual(set(json.loads(path.read_text())), set(schema["required"]) | {"validation_metrics"})
            hashes = {k: v for k, v in IDENTITY.items() if k.endswith("sha256")}
            cal = Calibration.load(path, **hashes)
            self.assertEqual(cal.validation_metrics, metrics)
            self.assertEqual((cal.image_threshold, cal.pixel_threshold), (7, 3))
            with self.assertRaisesRegex(ValueError, "resolution"):
                cal.apply([1], np.zeros((1, 32, 32)))
            with np.load(folder / "raw.npz") as data:
                pred, masks = cal.apply(data["scores"], data["maps"])
                np.testing.assert_array_equal(pred, data["labels"])
                np.testing.assert_array_equal(masks, data["masks"])
            for key in hashes:
                with self.assertRaisesRegex(ValueError, "fingerprint"):
                    Calibration.load(path, **(hashes | {key: "c"*64}))
