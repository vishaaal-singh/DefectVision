"""Verify only the Bottle inputs needed by the GPU jobs, without opening test images."""
import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download

REVISION = "30f73aceaaa1911830a9795b83ab1908dba18719"
WEIGHTS = "timm/wide_resnet50_2.racm_in1k"
WEIGHT_HASH = "03b71d65fb2c73bb0de079a1781009f27a782ec481d2f64ab3bde9b1cdec3000"


def verify():
    # Check the file resolved by timm's default offline lookup, not just any snapshot.
    path = Path(hf_hub_download(WEIGHTS, "model.safetensors", local_files_only=True))
    if path.parent.name != REVISION:
        raise ValueError("Unexpected cached pretrained revision")
    expected = {
        path: WEIGHT_HASH,
        Path("data/raw/bottle.tar.xz"): "726512129cb3b1f47d4f6cd7c7fc9170db7fc209132249c788fec06029cb5dc3",
        Path("manifests/bottle.csv"): "0deb0fdd2c889701f70b9be12c8dcdf8914c6fdab8dc81869eec2143af538deb",
    }
    for file, digest in expected.items():
        with file.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest:
            raise ValueError(f"SHA-256 mismatch for {file.name}")
        print(file.name, actual)


if __name__ == "__main__":
    verify()
