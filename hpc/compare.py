"""Compare raw single-image predictions after checking artifact transfer integrity."""
import json
import argparse
from pathlib import Path

import numpy as np
from src.categories import SPECS


def read(folder, category="bottle"):
    rows = json.loads((folder / "predictions.json").read_text())
    if len(rows) != 1 or rows[0]["sample_id"] != SPECS[category]["probe"]:
        raise ValueError("Expected only the fixed category validation probe")
    row = rows[0]
    raw = np.load(folder / row["map_file"], allow_pickle=False)
    if raw.shape != (1, 1, 224, 224) or not np.isfinite(raw).all() or not np.isfinite(row["score"]):
        raise ValueError("Invalid prediction")
    return row["score"], raw


def compare(gpu, cpu, category="bottle"):
    score, raw = read(gpu, category)
    other, other_raw = read(cpu, category)
    difference = np.abs(raw - other_raw)
    print("Absolute score delta", abs(score - other))
    print("Absolute map delta max", float(difference.max()), "mean", float(difference.mean()))
    np.testing.assert_allclose(score, other, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(raw, other_raw, rtol=1e-4, atol=1e-3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu", type=Path)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("--category", choices=SPECS, default="bottle")
    args = parser.parse_args()
    compare(args.gpu, args.cpu, args.category)
