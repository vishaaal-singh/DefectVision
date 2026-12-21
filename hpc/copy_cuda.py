"""Copy matching CUDA wheel payloads from an existing Linux installation, read-only."""
import base64
import hashlib
import shutil
import sys
import sysconfig
from importlib.metadata import distributions
from pathlib import Path

# Official torch 2.6.0+cu118 pins. Install NCCL separately with pip.
PINS = {
    "nvtx": "11.8.86", "cuda-cupti": "11.8.87", "cuda-nvrtc": "11.8.89",
    "cuda-runtime": "11.8.89", "cudnn": "9.1.0.70", "cublas": "11.11.3.6",
    "cufft": "10.9.0.58", "curand": "10.3.0.86", "cusolver": "11.4.1.48",
    "cusparse": "11.7.5.86",
}


def main():
    source = Path(sys.argv[1]).resolve(strict=True)
    target = Path(sysconfig.get_path("purelib")).resolve(strict=True)
    if not target.is_relative_to((Path.cwd() / "runtime311").resolve()) or target == source:
        raise ValueError("Use only the dedicated scratch runtime311 interpreter")
    packages = {d.name.lower().replace("_", "-"): d for d in distributions(path=[str(source)])}
    for key, pin in PINS.items():
        package = packages[f"nvidia-{key}-cu11"]
        if package.version != pin or not package.files:
            raise ValueError(key)
        for entry in package.files:
            if entry.suffix == ".pyc":
                continue
            src = entry.locate().resolve(strict=True)
            dst = (target / entry).resolve()
            if not src.is_relative_to(source) or not dst.is_relative_to(target):
                raise ValueError(entry)
            if not entry.hash and entry.name != "RECORD":
                raise ValueError(entry)
            dst.parent.mkdir(exist_ok=True, parents=True)
            if not dst.exists():
                shutil.copyfile(src, dst)
            if entry.hash:
                with dst.open("rb") as f:
                    digest = hashlib.file_digest(f, entry.hash.mode).digest()
                if base64.urlsafe_b64encode(digest).rstrip(b"=").decode() != entry.hash.value:
                    raise ValueError(f"Checksum mismatch {entry}")
        print("Verified", package.name, pin, flush=True)


if __name__ == "__main__":
    main()
