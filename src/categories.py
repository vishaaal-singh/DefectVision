"""Frozen category identities for the three PatchCore baselines."""
from collections import Counter
import csv
import hashlib
from pathlib import Path

SPECS = {
    "bottle": {
        "experiment": "BTL-PC-BASE-001", "fit": 209,
        "validation": {"broken_large": 5, "broken_small": 6, "contamination": 5, "good": 5},
        "probe": "bottle/test/broken_large/004",
        "manifest": "0deb0fdd2c889701f70b9be12c8dcdf8914c6fdab8dc81869eec2143af538deb",
        "archive": "726512129cb3b1f47d4f6cd7c7fc9170db7fc209132249c788fec06029cb5dc3",
    },
    "metal_nut": {
        "experiment": "MNT-PC-BASE-001", "fit": 220,
        "validation": {"bent": 6, "color": 6, "flip": 6, "good": 6, "scratch": 6},
        "probe": "metal_nut/test/bent/006",
        "manifest": "396b561585c2645f5880a2491d2835032142c05afb50e410607ccb775ce6e2b6",
        "archive": "86e3c8e163ceb19146ad3ddc408e85cc34ae02e0da430e07a73bac6bbb48532a",
    },
    "screw": {
        "experiment": "SCR-PC-BASE-001", "fit": 320,
        "validation": {"good": 10, "manipulated_front": 6, "scratch_head": 6,
                       "scratch_neck": 6, "thread_side": 6, "thread_top": 6},
        "probe": "screw/test/manipulated_front/002",
        "manifest": "7f3d48496b9c7882e7eb8472b16e80846821d84d716ac2f8ad6d1a6890776e83",
        "archive": "0a27a365a21e472d19b9fb48cb8e4002b49fabe083bff7f4c16fa57d78154f10",
    },
}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def frozen_rows(category, folder="manifests"):
    spec = SPECS[category]
    path = Path(folder) / f"{category}.csv"
    if digest(path) != spec["manifest"]:
        raise ValueError("Frozen category manifest mismatch")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    fit = [row for row in rows if row["split"] == "fit"]
    validation = [row for row in rows if row["split"] == "validation"]
    if (len(fit) != spec["fit"] or len({row["sample_id"] for row in rows}) != len(rows)
            or any(row["category"] != category for row in rows)
            or any(row["original_split"] != "train" or row["label"] != "0"
                   or row["defect_type"] != "good" for row in fit)
            or Counter(row["defect_type"] for row in validation) != spec["validation"]):
        raise ValueError("Unexpected frozen category inventory")
    return fit, validation


def probe_row(category, rows):
    probe = SPECS[category]["probe"]
    matches = [row for row in rows if row["sample_id"] == probe and row["split"] == "validation"]
    if len(matches) != 1:
        raise ValueError("Fixed validation probe missing")
    return matches[0]
