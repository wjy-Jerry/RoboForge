#!/usr/bin/env bash
set -eo pipefail
if [ "$#" -ne 4 ]; then
    printf 'Usage: %s LE_ROBOT_TRAIN OUTPUT_DIR SEED STEPS\n' "$0" >&2
    exit 2
fi
dataset=$1
output=$2
seed=$3
steps=$4
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled
export ROBOFORGE_TRAIN_RESOURCES="${output}.resources.json"
python -m roboforge.vision_act_train \
    --dataset.root="$dataset" --dataset.repo_id=roboforge/act-train-success \
    --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
    --policy.chunk_size=10 --policy.n_action_steps=1 \
    --policy.dim_model=128 --policy.n_heads=4 --policy.dim_feedforward=512 \
    --policy.n_encoder_layers=2 --policy.n_vae_encoder_layers=2 \
    --policy.kl_weight=1.0 --policy.optimizer_lr=0.0001 \
    --seed="$seed" --steps="$steps" --batch_size=16 --num_workers=4 \
    --log_freq=25 --save_freq="$steps" --eval_freq=0 --wandb.enable=false \
    --output_dir="$output" --job_name="roboforge-act-$seed"
