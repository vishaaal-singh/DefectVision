"""Check official XZ streams, extract missing categories and audit PNGs."""

import hashlib
import lzma
import tarfile
from collections import Counter
from pathlib import Path

from PIL import Image

DATA = Path(__file__).resolve().parents[1] / "data"
REFERENCE = {
    "bottle": (209, 20, 63, 3, 900),
    "metal_nut": (220, 22, 93, 4, 700),
    "screw": (320, 41, 119, 5, 1024),
}


def verify(category: str) -> None:
    archive = DATA / "raw" / f"{category}.tar.xz"
    root = DATA / "mvtec_ad" / category
    with archive.open("rb") as source:
        print(category, archive.stat().st_size, hashlib.file_digest(source, "sha256").hexdigest())
    with lzma.open(archive) as stream:
        while stream.read(1024 * 1024):
            pass  # Read through the XZ integrity footer.
    if not root.exists():
        with tarfile.open(archive, "r:xz") as bundle:
            for member in bundle:
                if not (member.isdir() or member.isfile()) or Path(member.name).parts[0] != category:
                    raise ValueError(member.name)
                bundle.extract(member, root.parent, filter="data")

    audit_category(category)


def audit_category(category: str) -> dict:
    root = DATA / "mvtec_ad" / category
    train = set(root.glob("train/good/*.png"))
    good = set(root.glob("test/good/*.png"))
    defects = set(root.glob("test/*/*.png")) - good
    masks = set(root.glob("ground_truth/*/*.png"))
    expected = {
        root / "ground_truth" / p.parent.name / f"{p.stem}_mask.png" for p in defects
    }
    if masks != expected or set(root.rglob("*.png")) != train | good | defects | masks:
        raise ValueError(f"{category} has unexpected PNGs or mismatched masks")
    groups = Counter(p.parent.name for p in defects)
    counts = (len(train), len(good), len(defects), len(groups))
    print(counts, groups, "masks", len(masks))
    *published, side = REFERENCE[category]
    if list(counts) != published:
        raise ValueError(f"Expected {published}")
    modes = {"image": Counter(), "mask": Counter()}
    for path in train | good | defects | masks:
        with Image.open(path) as image:
            image.load()
            modes["mask" if path in masks else "image"][image.mode] += 1
            if image.size != (side, side):
                raise ValueError(f"{path} has size {image.size}")
    print(category, "all files decoded", side, "x", side)
    return dict(fit=len(train), test_good=len(good), test_defective=len(defects),
                original_test_defective_fraction=len(defects) / (len(good) + len(defects)),
                defects=groups, image_size=[side, side], mask_size=[side, side], modes=modes)


if __name__ == "__main__":
    for name in REFERENCE:
        verify(name)
