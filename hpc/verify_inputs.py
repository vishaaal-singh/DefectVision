"""Verify category inputs and pretrained weight files without held-out inference."""
import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from src.categories import SPECS, digest, frozen_rows, probe_row

REVISION = "30f73aceaaa1911830a9795b83ab1908dba18719"
WEIGHTS = "timm/wide_resnet50_2.racm_in1k"
WEIGHT_HASH = "03b71d65fb2c73bb0de079a1781009f27a782ec481d2f64ab3bde9b1cdec3000"


def verify(category="bottle"):
    # Check the file resolved by timm's default offline lookup, not just any snapshot.
    path = Path(hf_hub_download(WEIGHTS, "model.safetensors", local_files_only=True))
    if path.parent.name != REVISION:
        raise ValueError("Unexpected cached pretrained revision")
    spec = SPECS[category]
    frozen_rows(category)
    expected = {path: WEIGHT_HASH, Path("manifests") / f"{category}.csv": spec["manifest"]}
    if category == "bottle":
        expected[Path("data/raw/bottle.tar.xz")] = spec["archive"]
    else:
        folder = Path("data/raw")
        index = json.loads((folder / f"{category}-fit-probe.json").read_text())
        fit, validation = frozen_rows(category)
        probe = probe_row(category, validation)
        selected = {row["image_path"] for row in fit} | {probe["image_path"]}
        if (index["category"] != category or index["original_sha256"] != spec["archive"]
                or index["manifest_sha256"] != spec["manifest"] or set(index["files"]) != selected):
            raise ValueError("Unexpected category subset identity")
        expected[folder / f"{category}-fit-probe.tar"] = index["subset_sha256"]
        for name, checksum in index["files"].items():
            if digest(Path("data/mvtec_ad") / name) != checksum:
                raise ValueError(f"Selected image hash mismatch: {name}")
        actual = {p.relative_to("data/mvtec_ad").as_posix()
                  for p in (Path("data/mvtec_ad") / category).rglob("*.png")}
        if actual != selected:
            raise ValueError("Unexpected category data staged")
        print(category, len(selected), "fit/probe image fingerprints verified")
    for file, expected_digest in expected.items():
        with file.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected_digest:
            raise ValueError(f"SHA-256 mismatch for {file.name}")
        print(file.name, actual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", choices=SPECS, default="bottle")
    verify(parser.parse_args().category)
