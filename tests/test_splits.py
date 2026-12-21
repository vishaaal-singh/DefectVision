import csv
import tempfile
import unittest
from pathlib import Path

from scripts.splits import OUT, REFERENCE, audit, check_content, encode, generate, inventory, save


class SplitTests(unittest.TestCase):
    def test_frozen_manifests(self):
        combined = []
        for category in REFERENCE:
            paths = inventory(category)
            file = OUT / f"{category}.csv"
            with file.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            audit(paths, rows)
            self.assertEqual(file.read_bytes(), encode(generate(paths[::-1])))
            combined.extend(rows)
        check_content(combined)

    def test_reject_corruption(self):
        paths = inventory("bottle")
        rows = generate(paths)
        bad = next(i for i, r in enumerate(rows) if r["label"] == "1")
        good = next(i for i, r in enumerate(rows) if r["split"] == "fit")
        for index, change in [(bad, dict(split="fit")), (good, dict(split="test")),
                              (bad, dict(mask_path="")), (bad, dict(label="0"))]:
            modified = rows.copy()
            modified[index] = rows[index] | change
            with self.assertRaises(ValueError):
                audit(paths, modified)
        for broken in [rows[:-1], rows + rows[:1],
                       [r | dict(split="test") if r["defect_type"] == "broken_large"
                        else r for r in rows]]:
            with self.assertRaises(ValueError):
                audit(paths, broken)

    def test_duplicate_and_write_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save({"a": b"same", "b": b"same"}, root)
            with self.assertRaisesRegex(ValueError, "Cross-partition"):
                check_content([dict(image_path="a", split="validation"),
                               dict(image_path="b", split="test")], root)
            with self.assertRaises(FileExistsError):
                save({"a": b"changed"}, root)
            self.assertEqual((root / "a").read_bytes(), b"same")
