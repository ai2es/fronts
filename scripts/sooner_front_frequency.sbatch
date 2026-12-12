#!/usr/bin/bash

#SBATCH --job-name=front_frequency
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --tasks-per-node=1
#SBATCH --mail-user=mandelbaum.taylor@ou.edu
#SBATCH --mail-type=ALL
#SBATCH --mem=128G
#SBATCH -p ai2es
#SBATCH --output=/ourdisk/hpc/ai2es/tman/logs/front_frequency_%j_out
#SBATCH --error=/ourdisk/hpc/ai2es/tman/logs/front_frequency_%j_err
#SBATCH -t 12:00:00
#SBATCH --chdir=/home/tman/fronts

# Front frequency maps (Justin et al. 2025 Fig. 6 style) from the USAD targets store. CPU only, no GPU.
#
# Submit from the repo root on sooner:  sbatch scripts/sooner_front_frequency.sbatch
# Change settings without editing:  sbatch --export=ALL,RADIUS_KM=50,START=2010 scripts/sooner_front_frequency.sbatch
#
# By default the maps cover every year in the targets store. Set START and/or END to limit the years.
# The first run computes the maps and saves them to a zarr cache. Later runs with the same settings reuse the cache
# and only redraw the figure. Delete the cache (or change RADIUS_KM, START, or END, which change its name) to recompute.

set -eo pipefail
export LD_LIBRARY_PATH="${PIXI_ENV}/lib:${LD_LIBRARY_PATH}"

RADIUS_KM=${RADIUS_KM:-100}
OUTDIR=${OUTDIR:-/ourdisk/hpc/ai2es/tman/figures/front_frequency}
NAME=front_frequency_${START:-first}_${END:-last}_r${RADIUS_KM}km

mkdir -p "$OUTDIR"
pixi run -e schooner python -m fronts.evaluation.front_frequency \
    --config_path configs/sooner_eval_regenerated.yaml \
    --coordinates 0.25 80.0 130.0 369.75 \
    ${START:+--start "$START"} ${END:+--end "$END"} \
    --radius_km "$RADIUS_KM" \
    --cache "${OUTDIR}/${NAME}.zarr" \
    --out "${OUTDIR}/${NAME}.png"

# A PDF copy for the paper, drawn from the cache (no recompute)
pixi run -e schooner python -m fronts.evaluation.front_frequency \
    --config_path configs/sooner_eval_regenerated.yaml \
    --cache "${OUTDIR}/${NAME}.zarr" \
    --out "${OUTDIR}/${NAME}.pdf"
