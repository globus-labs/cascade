#!/bin/bash
# Last-frame-error audit, 2 sampled frames per failed chunk, 1920 MOFs (short-H filtered) on 16 nodes for 48 h (capacity queue max is 16 nodes).
# 10x scale-up of run_cascade_aurora_nsf2_192.sh; its first 192 MOFs are that run's MOFs.
# Run from an Aurora login node inside screen, with pg/pg-serve.sh already running. Extra arguments override.
cd "$(dirname "${BASH_SOURCE[0]}")"
exec ./run_cascade_aurora_6h.sh \
    --init-config-json init_config_aurora_1920_hfilt.json \
    --nodes 16 \
    --walltime 48:00:00 \
    --max-wall-hours 48 \
    --audit-task last_frame_error \
    --last-frame-error-sample-task random \
    --prioritize-non-dynamics 1 \
    --n-sample-frames 2 \
    "$@"
