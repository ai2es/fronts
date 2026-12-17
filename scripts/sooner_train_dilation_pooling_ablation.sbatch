#!/usr/bin/bash

#SBATCH --job-name=abl_dil_pool
#SBATCH --array=0-2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --tasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --mail-user=mandelbaum.taylor@ou.edu
#SBATCH --mail-type=ALL
#SBATCH --mem=388G
#SBATCH -p ai2es
#SBATCH --output=/ourdisk/hpc/ai2es/tman/logs/abl_dil_pool_%A_%a_out
#SBATCH --error=/ourdisk/hpc/ai2es/tman/logs/abl_dil_pool_%A_%a_err
#SBATCH -t 96:00:00
#SBATCH --chdir=/home/tman/fronts

# Label-dilation vs loss-pooling ablation. Each array task trains one variant, then scores its best checkpoint.
#   0: front_dilation 1 + 25 km pooling (the current setup)
#   1: front_dilation 1, no pooling (nbs_tolerance_km 0 = pixelwise Brier)
#   2: front_dilation 0 + 25 km pooling
#
# All three train on, and are scored against, the regenerated USAD labels (branch fix/regenerate-fronts). The truth is
# configs/sooner_eval_regenerated.yaml with eval_config.front_dilation 1. Compare the variants with these eval stats,
# not with val_loss. Each val_loss uses that variant's own labels and pooling.
#
# Each task takes 4 GPUs, like the earlier sooner training runs. batch_size 32 is the global batch, and
# MirroredStrategy gives each GPU 8. On 1 GPU, all 32 ran out of memory.
#
# Submit from the repo root on sooner:  sbatch scripts/sooner_train_dilation_pooling_ablation.sbatch
# Run one variant only:                 sbatch --array=1 scripts/sooner_train_dilation_pooling_ablation.sbatch

set -eo pipefail
export LD_LIBRARY_PATH="${PIXI_ENV}/lib:${LD_LIBRARY_PATH}"

VARIANTS=(dil1_pool25 dil1_pool0 dil0_pool25)
VARIANT=${VARIANTS[$SLURM_ARRAY_TASK_ID]}
TRAIN_CONFIG=configs/sooner_train_ablation_${VARIANT}.yaml
RUN_NAME=ablation_regen_nodew_${VARIANT}
MODEL_PATH=/ourdisk/hpc/ai2es/tman/models/${RUN_NAME}/_best_loss.keras
STATS_DIR=/ourdisk/hpc/ai2es/tman/models/stats/${RUN_NAME}/
# Array job names do not hold the run name, so put it in the job comment for scripts/pull_best_loss.sh.
scontrol update JobId="$SLURM_JOB_ID" Comment="$RUN_NAME" || true

echo "Task ${SLURM_ARRAY_TASK_ID}: ${VARIANT} (${TRAIN_CONFIG})"

LABELS=/ourdisk/hpc/ai2es/tman/regenerated_front_data/icechunk
if [[ ! -d "$LABELS" ]]; then
    echo "No regenerated labels at ${LABELS}. Run the fix/regenerate-fronts jobs first." >&2
    exit 1
fi

# Early stopping should end training first. The timeout keeps 12 h of the walltime for eval if it does not.
# Exit code 124 means the timeout fired. The best checkpoint is already on disk, so eval goes on.
status=0
timeout --kill-after=10m 84h pixi run -e schooner python src/fronts/train.py --config "$TRAIN_CONFIG" || status=$?
if [[ $status -ne 0 && $status -ne 124 ]]; then
    echo "Training failed with exit code ${status}" >&2
    exit "$status"
fi
if [[ ! -f "$MODEL_PATH" ]]; then
    echo "No checkpoint at ${MODEL_PATH}" >&2
    exit 1
fi

# All USAD, then land only, then ocean only. Each writes stats_{spatial,aggregate,derived}[_mask].nc to STATS_DIR.
for mask in "" land ocean; do
    pixi run -e schooner python src/fronts/evaluate.py \
        --config_path configs/sooner_eval_regenerated.yaml \
        --model_path "$MODEL_PATH" \
        --outdir "$STATS_DIR" \
        ${mask:+--mask "$mask"}
done

# 4-panel performance diagrams for every stats_derived*.nc in STATS_DIR
pixi run -e schooner python -m fronts.evaluation.figures \
    --stats_dir "$STATS_DIR" \
    --coordinates 0.25 80.0 130.0 369.75
