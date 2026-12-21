"""Compare raw single-image predictions after checking artifact transfer integrity."""
import json
import sys
from pathlib import Path

import numpy as np


def read(folder):
    rows = json.loads((folder / "predictions.json").read_text())
    if len(rows) != 1 or rows[0]["sample_id"] != "bottle/test/broken_large/004":
        raise ValueError("Expected only the fixed Bottle validation probe")
    row = rows[0]
    raw = np.load(folder / row["map_file"], allow_pickle=False)
    if raw.shape != (1, 1, 224, 224) or not np.isfinite(raw).all() or not np.isfinite(row["score"]):
        raise ValueError("Invalid prediction")
    return row["score"], raw


def compare(gpu, cpu):
    score, raw = read(gpu)
    other, other_raw = read(cpu)
    difference = np.abs(raw - other_raw)
    print("Absolute score delta", abs(score - other))
    print("Absolute map delta max", float(difference.max()), "mean", float(difference.mean()))
    np.testing.assert_allclose(score, other, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(raw, other_raw, rtol=1e-4, atol=1e-3)


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
