#!/usr/bin/env bash
set -eo pipefail
if [ "$#" -ne 3 ]; then
    printf 'Usage: %s PINNED_CHECKPOINT OUTPUT_DIR N_EPISODES_PER_TASK\n' "$0" >&2
    exit 2
fi
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled MUJOCO_GL=glx
xvfb-run -a python -m roboforge.vision_libero_eval \
    --policy.path="$1" --policy.device=cuda --output_dir="$2" \
    --env.type=libero --env.task=libero_spatial --env.task_ids='[0,1]' \
    --env.observation_height=256 --env.observation_width=256 --env.control_mode=relative \
    --env.max_parallel_tasks=1 --eval.batch_size=1 --eval.n_episodes="$3" --seed=1000 \
    --rename_map='{"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}'
