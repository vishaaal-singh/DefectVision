"""Single guarded full Bottle run on Windows CPython 3.11."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter, sleep

from scripts.benchmark_fit import MIB, RESERVE, available, working_set_mib

RUN = Path("artifacts/BTL-PC-BASE-001")


def preflight():
    ram = available()
    disk = shutil.disk_usage(".").free // MIB
    print(f"Available RAM {ram} MiB, disk {disk} MiB", flush=True)
    if ram < 4096 or disk < 1024:
        raise SystemExit("Preflight blocked: need 4096 MiB RAM and 1024 MiB disk")
    return ram, disk


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-full-cpu", action="store_true")
    args = parser.parse_args()
    if not args.allow_full_cpu:
        parser.error("Explicit --allow-full-cpu required")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    ram, disk = preflight()
    RUN.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, __PYVENV_LAUNCHER__=sys.executable, HF_HUB_OFFLINE="1",
               DEFECTVISION_COMMIT=commit, DV_CPU_PARENT=str(os.getpid()))
    start = perf_counter()
    with (RUN / "fit.log").open("x") as log, (RUN / "monitor.jsonl").open("x") as stream:
        proc = subprocess.Popen([sys._base_executable, "-u", "-m", "scripts.train", "--allow-full-cpu"],
                                env=env, stdout=log, stderr=subprocess.STDOUT)
        report = dict(pid=proc.pid, start_ram_mib=ram, free_disk_mib=disk,
                      min_ram_mib=ram, peak_mib=0, status="running")
        next_log = 0
        try:
            while proc.poll() is None:
                elapsed = perf_counter() - start
                free = available()
                rss, peak = working_set_mib(proc._handle)
                report.update(min_ram_mib=min(free, report["min_ram_mib"]),
                              peak_mib=max(peak, report["peak_mib"]))
                if elapsed >= next_log:
                    print(json.dumps(dict(elapsed_s=elapsed, ram_mib=free, rss_mib=rss, **report)),
                          file=stream, flush=True)
                    next_log = elapsed + 5
                if free < RESERVE or elapsed >= 2100:
                    report["status"] = "memory stop" if free < RESERVE else "timeout"
                    break
                sleep(.25)
        finally:
            if proc.poll() is None:
                proc.kill()
            report.update(exit_code=proc.wait(), wall_s=perf_counter() - start)
            if report["status"] == "running":
                report["status"] = "failed" if proc.returncode else "complete"
            (RUN / "resources.json").write_text(json.dumps(report, indent=2))
            print(report)
    if report["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
