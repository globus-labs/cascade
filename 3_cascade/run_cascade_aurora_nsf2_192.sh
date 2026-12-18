#!/bin/bash
# Last-frame-error audit, 2 sampled frames per failed chunk, 192 MOFs (short-H filtered) on 4 nodes for 18 h.
# Baseline for the 1920-MOF scale-up (run_cascade_aurora_nsf2_1920.sh); otherwise matches run 0f5184.
# Run from an Aurora login node inside screen, with pg/pg-serve.sh already running. Extra arguments override.
cd "$(dirname "${BASH_SOURCE[0]}")"
exec ./run_cascade_aurora_6h.sh \
    --init-config-json init_config_aurora_192_hfilt.json \
    --nodes 4 \
    --walltime 18:00:00 \
    --max-wall-hours 18 \
    --audit-task last_frame_error \
    --last-frame-error-sample-task random \
    --prioritize-non-dynamics 1 \
    --n-sample-frames 2 \
    "$@"
