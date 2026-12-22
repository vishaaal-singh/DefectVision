"""Create a fit/probe-only archive from a verified original MVTec archive."""
import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

from src.categories import SPECS, digest, frozen_rows, probe_row


def stage(category, output):
    spec = SPECS[category]
    original = Path("data/raw") / f"{category}.tar.xz"
    if digest(original) != spec["archive"]:
        raise ValueError("Original archive fingerprint mismatch")
    fit, validation = frozen_rows(category)
    probe = probe_row(category, validation)
    selected = {row["image_path"] for row in fit} | {probe["image_path"]}
    root = Path("data/mvtec_ad")
    output.mkdir(parents=True, exist_ok=True)
    subset = output / f"{category}-fit-probe.tar"
    index = output / f"{category}-fit-probe.json"
    hashes = {}
    with tarfile.open(original, "r|xz") as source, tarfile.open(subset, "x") as dest:
        for member in source:
            name = member.name
            if name not in selected:
                continue
            if not member.isfile() or name in hashes:
                raise ValueError("Unexpected selected archive member")
            data = source.extractfile(member).read()
            checksum = hashlib.sha256(data).hexdigest()
            if digest(root / name) != checksum:
                raise ValueError("Extracted local image differs from official archive")
            hashes[name] = checksum
            item = tarfile.TarInfo(name)
            item.size = len(data)
            item.mode = 0o600
            dest.addfile(item, io.BytesIO(data))
    if set(hashes) != selected:
        raise ValueError("Missing selected archive members")
    report = dict(category=category, original_sha256=spec["archive"], manifest_sha256=spec["manifest"],
                  subset_sha256=digest(subset), files=hashes)
    with index.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(category, len(hashes), subset.stat().st_size, report["subset_sha256"], digest(index))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("category", choices=["metal_nut", "screw"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stage(args.category, args.output)
