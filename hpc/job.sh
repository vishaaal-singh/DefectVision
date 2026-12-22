#!/bin/bash
# Submit from the staged project root with PBS resources specified at submission.
set -euo pipefail
cd "${PBS_O_WORKDIR:?}"
echo "Job ${PBS_JOBID:?} stage ${STAGE:?}"
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
case "${DV_RUNTIME:-runtime311}" in
    runtime311) py="$PWD/runtime311/bin/python" ;;
    v100env) py="$PWD/v100env/bin/python" ;;
    *) echo "Unknown DefectVision runtime" >&2; exit 2 ;;
esac
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME
getconf GNU_LIBC_VERSION
"$py" -V
if [[ "$STAGE" == probe ]]; then
    exit 0
fi
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1
export DEFECTVISION_COMMIT="$(cat COMMIT)"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONUNBUFFERED=1
"$py" -m pip check
case "$STAGE" in
    verify) "$py" -m hpc.verify_gpu; exit 0 ;;
    smoke) set -- --smoke; mode=smoke ;;
    baseline) set --; mode=full ;;
    *) exit 2 ;;
esac
category="${DV_CATEGORY:-bottle}"
case "$category" in
    bottle|metal_nut|screw) ;;
    *) echo "Unknown DefectVision category" >&2; exit 2 ;;
esac
output="artifacts/$PBS_JOBID"
run="$output/$category/$mode"
algorithm="${DV_ALGORITHM:-patchcore}"
case "$algorithm" in
    patchcore|padim) ;;
    *) echo "Unknown DefectVision algorithm" >&2; exit 2 ;;
esac
if [[ -n "${DV_EXPERIMENT:-}" ]]; then
    set -- "$@" --experiment-id "$DV_EXPERIMENT"
fi
"$py" -m scripts.train --algorithm "$algorithm" --category "$category" "$@" --device cuda --threads 2 --output "$output"
"$py" -m pip freeze > "$run/linux.lock"
cd "$run"
sha256sum model.pt metadata.json linux.lock gpu/map_0.npy gpu/predictions.json > SHA256SUMS
date -u
