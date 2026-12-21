"""Build and audit the frozen MVTec AD partition files."""
import csv
import hashlib
import io
import random
from collections import Counter, defaultdict
from pathlib import Path

from scripts.verify_dataset import DATA, REFERENCE

ROOT = DATA / "mvtec_ad"
OUT = DATA.parent / "manifests"
SEED = 42
FIELDS = "sample_id category image_path mask_path defect_type label split original_split".split()


def record(path, split):
    category, source, kind, filename = path.parts
    defective = kind != "good"
    mask = Path(category, "ground_truth", kind, path.stem + "_mask.png")
    return dict(sample_id=path.with_suffix("").as_posix(), category=category,
                image_path=path.as_posix(), mask_path=mask.as_posix() if defective else "",
                defect_type=kind, label=str(int(defective)), split=split, original_split=source)


def inventory(category):
    return sorted(p.relative_to(ROOT) for source in ("train", "test")
                  for p in (ROOT / category / source).glob("*/*.png"))


def generate(paths, seed=SEED):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for p in sorted(paths):
        if p.parts[1] == "test":
            groups[p.parent].append(p)
    validation = set()
    for group in groups.values():
        rng.shuffle(group)
        # Round n/4 half up, reserving at least one test item.
        count = min(len(group) - 1, max(1, (len(group) + 2) // 4))
        validation.update(group[:count])
    return [record(p, "fit" if p.parts[1] == "train" else
                   "validation" if p in validation else "test") for p in sorted(paths)]


def audit(paths, rows, root=ROOT):
    if Counter(r["image_path"] for r in rows) != Counter(p.as_posix() for p in paths):
        raise ValueError("Duplicate, missing or foreign image path")
    groups = defaultdict(Counter)
    labels = defaultdict(set)
    for r in rows:
        p, split = Path(r["image_path"]), r["split"]
        if r != record(p, split) or not (root / p).is_file():
            raise ValueError(f"Invalid metadata or missing image {p}")
        if r["mask_path"] and not (root / r["mask_path"]).is_file():
            raise ValueError(f"Missing mask for {p}")
        if p.parts[1] == "train":
            if split != "fit" or r["label"] != "0":
                raise ValueError(f"Invalid training assignment {p}")
        elif split in ("validation", "test"):
            groups[p.parent][split] += 1
            labels[split].add(r["label"])
        else:
            raise ValueError(f"Invalid evaluation assignment {p}")
    for split in ("validation", "test"):
        if labels[split] != {"0", "1"}:
            raise ValueError(f"Missing class in {split}")
    for group, counts in groups.items():
        if counts.total() >= 2 and len(counts) != 2:
            raise ValueError(f"Missing stratum {group}")


def check_content(rows, root=ROOT):
    seen = {}
    for row in rows:
        with (root / row["image_path"]).open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").digest()
        previous = seen.setdefault(digest, row)
        if previous["split"] != row["split"]:
            raise ValueError(f"Cross-partition duplicate: {previous} and {row}")


def encode(rows, fields=FIELDS):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def save(files, out=OUT):
    out.mkdir(exist_ok=True)
    for name, data in files.items():
        path = out / name
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Review changed output before replacing {path}")
    for name, data in files.items():
        if not (out / name).exists():
            with (out / name).open("xb") as stream:
                stream.write(data)


def main():
    files, summary, all_rows = {}, [], []
    for category in REFERENCE:
        paths = inventory(category)
        rows = generate(paths)
        audit(paths, rows)
        data = encode(rows)
        if data != encode(generate(paths[::-1])):
            raise ValueError("Non-reproducible ordering")
        files[category + ".csv"] = data
        all_rows.extend(rows)
        for kind in ["ALL"] + sorted({r["defect_type"] for r in rows}):
            counts = Counter(r["split"] for r in rows if kind in ("ALL", r["defect_type"]))
            summary.append(dict(category=category, defect_type=kind, seed=SEED,
                                **{s: counts[s] for s in ("fit", "validation", "test")}))
    check_content(all_rows)
    files["summary.csv"] = encode(summary, list(summary[0]))
    hashes = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n"
                     for name, data in sorted(files.items()))
    files["SHA256SUMS"] = hashes.encode()
    save(files)
    print(hashes, files["summary.csv"].decode())


if __name__ == "__main__":
    main()
