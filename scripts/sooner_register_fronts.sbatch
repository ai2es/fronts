#!/usr/bin/bash

#SBATCH --job-name=register_fronts
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH -p ai2es
#SBATCH --mail-user=mandelbaum.taylor@ou.edu
#SBATCH --mail-type=ALL
#SBATCH --output=/ourdisk/hpc/ai2es/tman/logs/register_fronts_%j_out
#SBATCH --error=/ourdisk/hpc/ai2es/tman/logs/register_fronts_%j_err
#SBATCH -t 24:00:00
#SBATCH --chdir=/home/tman/fronts-regen

# Commit every regenerated front netCDF to the new icechunk store, in one commit. Run it after
# scripts/sooner_regenerate_fronts.sbatch (see the submit commands there). It reuses the netCDFs the array wrote
# and converts only XML files that have none yet, so it is safe to rerun.

set -eo pipefail
export LD_LIBRARY_PATH="${PIXI_ENV}/lib:${LD_LIBRARY_PATH}"

pixi run -e data python -m fronts.data.generate_fronts --config configs/regenerate_fronts.yaml
