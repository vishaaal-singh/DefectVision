"""Bounded Windows CPU diagnostics. Run with python -m scripts.benchmark_fit."""
import ctypes as ct
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter, sleep
from unittest.mock import patch

MIB = 1024**2
LIMITS = {16: 100, 32: 150, 64: 300}
OUT = Path("artifacts/benchmark_fit/worker")
RESERVE = 1800  # MiB of available physical RAM


def available():
    # MEMORYSTATUSEX: two DWORDs followed by seven DWORDLONGs.
    status = (ct.c_uint64 * 8)()
    status[0] = ct.sizeof(status)
    if not ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(status)):
        raise ct.WinError()
    return status[2] // MIB


def working_set_mib(handle):
    # PROCESS_MEMORY_COUNTERS: two DWORDs followed by eight SIZE_T fields.
    class Counters(ct.Structure):
        _fields_ = [("size", ct.c_uint32), ("faults", ct.c_uint32),
                    ("peak", ct.c_size_t), ("rest", ct.c_size_t * 7)]
    counters = Counters()
    if not ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(handle), ct.byref(counters), ct.sizeof(counters)):
        raise ct.WinError()
    return round(counters.rest[0] / MIB, 2), round(counters.peak / MIB, 2)


def peak_mib(handle):
    return working_set_mib(handle)[1]


def worker(count):
    if count not in LIMITS or str(os.getppid()) != os.environ.get("DV_WATCHDOG"):
        raise RuntimeError("Run the guarded benchmark without worker arguments")
    import random
    import torch
    from anomalib.models.components.sampling.k_center_greedy import SparseRandomProjection
    from hpc.verify_inputs import REVISION, verify
    from src.patchcore import config, fit, partition, fitting_indices

    verify()
    cfg = config(smoke=True, count=count, device="cpu", threads=4, batch_size=1)
    expected = dict(category="bottle", backbone="wide_resnet50_2", layers=["layer2", "layer3"],
                    ratio=.1, neighbors=9, resolution=224, seed=42, workers=0)
    if any(cfg[k] != v for k, v in expected.items()) or torch.get_default_dtype() != torch.float32:
        raise ValueError("Unapproved benchmark configuration")
    data, _ = partition(cfg, "fit")
    order = random.Random(42).sample(range(len(data)), max(LIMITS))[:count]
    ids = [data.rows[i]["sample_id"] for i in order]
    stats = dict(config=cfg, revision=REVISION, fit_ids=ids)
    original_fit = SparseRandomProjection.fit
    original_transform = SparseRandomProjection.transform

    def select(rows, settings):
        fitting_indices(rows, settings)  # retain the pipeline normal-only checks
        if [rows[i]["sample_id"] for i in order] != ids:
            raise ValueError("Fitting inventory changed")
        return order

    def timed_fit(self, embedding):
        stats["embeddings"] = list(embedding.shape)
        start = perf_counter()
        result = original_fit(self, embedding)
        stats["projection_fit_s"] = perf_counter() - start
        return result

    def timed_transform(self, embedding):
        start = perf_counter()
        projected = original_transform(self, embedding)
        stats["projection_transform_s"] = perf_counter() - start
        stats["projected"] = list(projected.shape)
        print(json.dumps(stats), flush=True)
        return projected

    with patch("src.patchcore.fitting_indices", select), \
         patch.object(SparseRandomProjection, "fit", timed_fit), \
         patch.object(SparseRandomProjection, "transform", timed_transform):
        model, meta = fit(cfg)
    if meta["fit_ids"] != ids or model.memory_bank.dtype != torch.float32:
        raise ValueError("Unexpected fit")
    stats.update(meta)
    stats["projection_s"] = stats["projection_fit_s"] + stats["projection_transform_s"]
    stats["remaining_coreset_s"] = meta["coreset_s"] - stats["projection_s"]
    print(json.dumps(stats), flush=True)


def run(count, deadline):
    start = perf_counter()
    free = available()
    result = dict(count=count, threads=4, batch_size=1, available_mib=free, min_available_mib=free,
                  peak_mib=0, status="running")
    log = OUT / f"{count}.log"
    with log.open("w") as stream, (OUT / f"{count}.err").open("w") as errors:
        # CPython 3.11 on Windows uses a separate venv launcher process.
        # Preserve the venv prefix but start the interpreter directly so the
        # monitored process handle actually owns the tensors.
        env = dict(os.environ, HF_HUB_OFFLINE="1", DV_WATCHDOG=str(os.getpid()),
                   __PYVENV_LAUNCHER__=sys.executable)
        proc = subprocess.Popen([sys._base_executable, "-m", "scripts.benchmark_fit", str(count)],
                                env=env, stdout=stream, stderr=errors)
        try:
            while proc.poll() is None:
                result["peak_mib"] = max(result["peak_mib"], peak_mib(proc._handle))
                result["min_available_mib"] = min(result["min_available_mib"], available())
                if result["min_available_mib"] < RESERVE:
                    result["status"] = "memory stop"
                    break
                if perf_counter() >= min(deadline, start + LIMITS[count]):
                    result["status"] = "timeout"
                    break
                sleep(.25)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    for line in log.read_text().splitlines():
        if line.startswith("{"):
            result.update(json.loads(line))
    if result["status"] == "running":
        result["status"] = "complete" if proc.returncode == 0 and "total_s" in result else "failed"
    result["wall_s"] = perf_counter() - start
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=595)
    args = parser.parse_args()
    if not 0 < args.seconds <= 595:
        parser.error("Use a budget between 1 and 595 seconds")
    OUT.mkdir(exist_ok=True, parents=True)
    deadline = perf_counter() + args.seconds
    required = 1850
    for count in LIMITS:
        if available() < RESERVE + required or deadline - perf_counter() < 30:
            print("Skipped", count, "due to RAM or time budget", flush=True)
            break
        result = run(count, deadline)
        (OUT / f"{count}.json").write_text(json.dumps(result, indent=2))
        print({k: v for k, v in result.items() if k not in ("fit_ids", "config")}, flush=True)
        if result["status"] != "complete":
            break
        required = result["peak_mib"] + 650
        if count == 32 and (result["min_available_mib"] < RESERVE + 500
                            or 6 * result["coreset_s"] + 3 * result["collection_s"] + 30 > 300):
            print("64 skipped by measured safety gate")
            break


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] in {str(n) for n in LIMITS}:
        worker(int(sys.argv[1]))
    else:
        main()
