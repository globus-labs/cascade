#!/bin/bash
# Run cascade from an Aurora login node (e.g. inside screen); Parsl submits a
# debug-queue PBS job and runs the tasks there, one worker per GPU tile.
# Start the database first with pg/pg-serve.sh. Extra arguments are passed
# through, e.g. ./run_cascade_academy_aurora.sh --calc-type fairchem --calc-model <ckpt>
# Add --max-wall-hours H to stop cleanly after H hours of batch-job runtime (queue
# wait not counted); --walltime still sets the length of each PBS job.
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
    --queue debug \
    --walltime 0:30:00 \
    --nodes 1 \
    --init-config-json smoke_test_init_config.json \
    --chunk-size 5 \
    --target-length 10 \
    --retrain-len 10 \
    --retrain-fraction 0.5 \
    --n-sample-frames 5 \
    --accept-rate .5 \
    --learner mace \
    --learner-model small \
    --calc-type mace \
    --calc-model medium \
    --n-ensemble 4 \
    --num-epochs 2 \
    --log-level DEBUG \
    --device-train xpu \
    --device-label xpu \
    --device-dyn xpu \
    "$@"  # extra args override the ones above
