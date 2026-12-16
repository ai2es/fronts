#!/usr/bin/bash

#SBATCH --job-name=eval_bench_regen
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --tasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --mail-user=mandelbaum.taylor@ou.edu
#SBATCH --mail-type=ALL
#SBATCH --mem=388G
#SBATCH -p ai2es
#SBATCH --output=/ourdisk/hpc/ai2es/tman/logs/eval_bench_regen_%j_out
#SBATCH --error=/ourdisk/hpc/ai2es/tman/logs/eval_bench_regen_%j_err
#SBATCH -t 24:00:00
#SBATCH --chdir=/home/tman/fronts

# Score the benchmark (nbs_square_dilation_trof_tt_no_inst_no_dewpoint, trained on the old labels) against the
# regenerated labels, with the same config and steps the ablation uses. Its gap to the ablation runs then shows what
# the new training changed, apart from the new truth. Stats go to a new _regen folder, so its stats on the old labels
# stay as they are.
#
# Submit from the repo root on sooner:  sbatch scripts/sooner_eval_benchmark_regenerated.sbatch

set -eo pipefail
export LD_LIBRARY_PATH="${PIXI_ENV}/lib:${LD_LIBRARY_PATH}"

RUN_NAME=nbs_square_dilation_trof_tt_no_inst_no_dewpoint
MODEL_PATH=/ourdisk/hpc/ai2es/tman/models/${RUN_NAME}/_best_loss.keras
STATS_DIR=/ourdisk/hpc/ai2es/tman/models/stats/nbs_square_dilation_trof_tt_no_inst_no_dewpoint_regen/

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
