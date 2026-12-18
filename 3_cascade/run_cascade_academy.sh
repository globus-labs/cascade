#!/bin/bash
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --exclusive


source /home/michael/miniconda3/etc/profile.d/conda.sh
conda activate cascade

source "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")}/env_setup.sh"
# Limit glibc to 2 malloc arenas: with the default (8 per core) the driver kept freed memory in many
# per-thread arenas (Academy runs each agent in its own thread); see 17_malloc_arena.ipynb
export MALLOC_ARENA_MAX=2

python run_cascade_academy.py \
    --max-workers 1 \
    --init-config-json init_config_mof_crystalline_1000K.json \
    --chunk-size 1000 \
    --target-length 10000 \
    --retrain-len 10000000000 \
    --retrain-fraction 1 \
    --n-sample-frames 100 \
    --n-ensemble 4 \
    --learner mace \
    --audit-task uq_threshold \
    --target-ferr 1.4 \
    --audit-random-fail-rate 0.25 \
    --early-stop-on-uq-spike 0 \
    --calc-type fairchem \
    --calc-model ../1_ml-potential/uma/uma_omat_ft_mofoff_r2scan.pt \
    --replay-dataset ./datasets/mace-mp/sampled_1000.traj \
    --replay-batch-size 2 \
    --log-level DEBUG \
    --device-train cuda:0 \
    --device-label cuda:0 \
    --device-dyn cuda:0
