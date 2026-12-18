#!/bin/bash
# Cascade on the MOFs in init_config_aurora_initial.json, stopped after 6 h of batch-job runtime
# Run from an Aurora login node inside screen/tmux; Parsl submits the PBS job
# (capacity queue, 4 nodes, one worker per XPU tile). Start pg/pg-serve.sh first.
# Extra arguments are passed through and override the ones below.
# --walltime is the PBS request per job and --max-wall-hours is cascade's own stop; to change the
# run length, override both (e.g. --walltime 18:00:00 --max-wall-hours 18), otherwise Parsl chains
# several 6:30 jobs to reach the budget.
set -eo pipefail  # no -u: lmod references unset variables

cd "$(dirname "${BASH_SOURCE[0]}")"
REPO=$(cd .. && pwd)
PGROOT=${PGROOT:-$(dirname "$REPO")/cascade-pg}

module load frameworks
source "$REPO/venv/bin/activate"
export CASCADE_DB_URL=$(cat "$PGROOT/db_url")

# Limit glibc to 2 malloc arenas: with the default (8 per core) the driver kept freed memory in many
# per-thread arenas (Academy runs each agent in its own thread); see 17_malloc_arena.ipynb
export MALLOC_ARENA_MAX=2

python run_cascade_academy.py \
    --parsl-config aurora \
    --queue capacity \
    --nodes 4 \
    --walltime 6:30:00 \
    --max-wall-hours 6 \
    --init-config-json init_config_aurora_initial.json \
    --log-level DEBUG \
    --chunk-size 1000 \
    --target-length 10000 \
    --retrain-len 10000000000 \
    --retrain-fraction 0.1 \
    --n-ensemble 4 \
    --n-sample-frames 100 \
    --burn-in-rounds 1 \
    --audit-task uq_threshold \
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
    --num-epochs 10 \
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
