#!/bin/bash
# ONE-OFF: same debug-queue run as run_cascade_memray_debug.sh (1 h, 2 nodes, same flags), but WITHOUT memray,
# to measure the driver's RSS as in production (see 15_memray_fix_comparison.ipynb, 16_no_memray.ipynb).
# --max-wall-hours 0.75 kept identical so the runs are comparable.
# Run from an Aurora login node inside screen, with pg/pg-serve.sh running.
set -eo pipefail  # no -u: lmod references unset variables

cd "$(dirname "${BASH_SOURCE[0]}")"
REPO=$(cd .. && pwd)
PGROOT=${PGROOT:-$(dirname "$REPO")/cascade-pg}

module load frameworks
source "$REPO/venv/bin/activate"
export CASCADE_DB_URL=$(cat "$PGROOT/db_url")

python run_cascade_academy.py \
    --parsl-config aurora \
    --queue debug \
    --nodes 2 \
    --walltime 1:00:00 \
    --max-wall-hours 0.75 \
    --init-config-json init_config_aurora_192_hfilt.json \
    --log-level DEBUG \
    --chunk-size 200 \
    --target-length 100000 \
    --retrain-len 10 \
    --retrain-fraction 0.5 \
    --n-ensemble 4 \
    --n-sample-frames 2 \
    --burn-in-rounds 1 \
    --audit-task last_frame_error \
    --last-frame-error-sample-task random \
    --prioritize-non-dynamics 1 \
    --target-ferr 1.4 \
    --early-stop-on-uq-spike 0 \
    --catch-dynamics-crashes 1 \
    --calibration-history-length 8 \
    --per-trajectory-threshold 1 \
    --sample-task audit_reason \
    --threshold-sample-task max_uq \
    --learner mace \
    --learner-model small \
    --calc-type fairchem \
    --calc-model ../1_ml-potential/uma/uma_omat_ft_mofoff_r2scan.pt \
    --num-epochs 2 \
    --batch-size 2 \
    --replay-dataset datasets/mptrj-gga-ggapu \
    --replay-downselect 1000 \
    --replay-frequency 1 \
    --replay-lr-reduction 1 \
    --replay-batch-size 2 \
    --min-interatomic-distance 0.5 \
    --max-training-retries 1 \
    --device-dyn xpu \
    --device-label xpu \
    --device-train xpu \
    "$@"
