"""Create a local transfer bundle from a clean commit, without a virtual environment."""
import hashlib
import subprocess
import tarfile
from pathlib import Path

from huggingface_hub import hf_hub_download

from hpc.verify_inputs import REVISION, WEIGHTS, verify


def main():
    verify()
    files = ["requirements-linux-cu118.lock", "requirements-linux-v100.lock",
             "src/dataset.py", "src/patchcore.py", "src/padim.py", "src/model_io.py", "src/categories.py",
             "scripts/train.py", "scripts/predict.py",
             "scripts/splits.py", "scripts/verify_dataset.py", "configs/patchcore.json", "configs/padim.json",
             "manifests/bottle.csv", "manifests/SHA256SUMS", "hpc/verify_gpu.py",
             "hpc/verify_inputs.py", "hpc/compare.py", "hpc/job.sh", "hpc/copy_cuda.py"]
    if subprocess.check_output(["git", "status", "--porcelain", "--", *files]):
        raise RuntimeError("Commit the transfer files first")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dest = Path("artifacts/transfer") / commit
    dest.mkdir(parents=True, exist_ok=True)
    bundle = dest / "bottle.tar"
    subprocess.run(["git", "archive", "--format=tar", "-o", str(bundle), commit, "--", *files],
                   check=True)
    weight = hf_hub_download(WEIGHTS, "model.safetensors", local_files_only=True)
    cache = "hf/hub/models--timm--wide_resnet50_2.racm_in1k"
    (dest / "revision").write_bytes(REVISION.encode())
    (dest / "COMMIT").write_bytes(commit.encode())
    with tarfile.open(bundle, "a", dereference=True) as archive:
        archive.add("data/raw/bottle.tar.xz")
        archive.add(weight, f"{cache}/snapshots/{REVISION}/model.safetensors")
        archive.add(dest / "revision", f"{cache}/refs/main")
        archive.add(dest / "COMMIT", "COMMIT")
    with bundle.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    (dest / "SHA256SUMS").write_bytes(f"{digest}  bottle.tar\n".encode())
    print(dest, digest)


if __name__ == "__main__":
    main()
