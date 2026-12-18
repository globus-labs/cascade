#!/bin/bash
# ONE-OFF: profile the driver's memory growth (run ae0356 hit ~330 GB and was killed; see
# 13_ae0356_driver_memory.ipynb). Runs the driver under memray on a 1 h, 2-node PBS *debug-queue* job.
# Settings match run_cascade_aurora_nsf2_192.sh (same 192 MOFs, last-frame-error audit, 2 sampled frames,
# non-dynamics priority) except for shorter chunks and frequent short training rounds, so several
# dynamics waves and rounds happen inside the hour. --max-wall-hours 0.75 leaves ~15 min for the driver
# to exit on its own so memray can write its file.
# Run from an Aurora login node inside screen, with pg/pg-serve.sh running.
set -eo pipefail  # no -u: lmod references unset variables

cd "$(dirname "${BASH_SOURCE[0]}")"
REPO=$(cd .. && pwd)
PGROOT=${PGROOT:-$(dirname "$REPO")/cascade-pg}

module load frameworks
source "$REPO/venv/bin/activate"
export CASCADE_DB_URL=$(cat "$PGROOT/db_url")

MEMRAY_OUT=memray_debug_$(date -u +%Y%m%d-%H%M%S).bin
echo "memray capture: $MEMRAY_OUT"

memray run --aggregate --native -o "$MEMRAY_OUT" run_cascade_academy.py \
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
