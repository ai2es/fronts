#!/usr/bin/bash

#SBATCH --job-name=regen_fronts
#SBATCH --array=0-19
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -p ai2es
#SBATCH --mail-user=mandelbaum.taylor@ou.edu
#SBATCH --mail-type=FAIL
#SBATCH --output=/ourdisk/hpc/ai2es/tman/logs/regen_fronts_%A_%a_out
#SBATCH --error=/ourdisk/hpc/ai2es/tman/logs/regen_fronts_%A_%a_err
#SBATCH -t 6:00:00
#SBATCH --chdir=/home/tman/fronts-regen

# Convert one year of front XML to netCDF per array task, for configs/regenerate_fronts.yaml. Tasks only write
# netCDFs (--convert_only). scripts/sooner_register_fronts.sbatch then commits all of them to the store at once,
# because parallel commits to one local icechunk store are unsafe.
#
# One-time setup, from a login node:
#   git -C /home/tman/fronts fetch origin
#   git -C /home/tman/fronts worktree add /home/tman/fronts-regen origin/fix/regenerate-fronts
#   cd /home/tman/fronts-regen && pixi install -e data
#   mkdir -p /ourdisk/hpc/ai2es/tman/front_xmls
#   find /ourdisk/hpc/ai2es/fronts/raw_front_data/xmls -maxdepth 1 -name 'pres_pmsl_*f000.xml' \
#       -exec ln -s -t /ourdisk/hpc/ai2es/tman/front_xmls {} +
#   find /ourdisk/hpc/ai2es/fronts/raw_front_data/xml_tars/2025/xml -maxdepth 1 -name '*.xml' \
#       -exec ln -s -t /ourdisk/hpc/ai2es/tman/front_xmls {} +
# The links point at the shared archive (2006-12-20 to 2024-09-06, pres_pmsl_YYYYMMDDHHf000.xml) and the 2025 MPC
# files, so nothing is copied. September to December 2024 has no XML, so those months stay empty.
#
# Submit both jobs, the second after every task of the first succeeds:
#   cd /home/tman/fronts-regen
#   A=$(sbatch --parsable scripts/sooner_regenerate_fronts.sbatch)
#   sbatch --dependency=afterok:${A} scripts/sooner_register_fronts.sbatch

set -eo pipefail
export LD_LIBRARY_PATH="${PIXI_ENV}/lib:${LD_LIBRARY_PATH}"

YEARS=(2006 2007 2008 2009 2010 2011 2012 2013 2014 2015 2016 2017 2018 2019 2020 2021 2022 2023 2024 2025)
YEAR=${YEARS[$SLURM_ARRAY_TASK_ID]}
XML_DIR=/ourdisk/hpc/ai2es/tman/front_xmls

if [[ ! -d "$XML_DIR" ]] || [[ -z "$(ls -A "$XML_DIR")" ]]; then
    echo "No XML files in ${XML_DIR}. Run the one-time setup at the top of this script first." >&2
    exit 1
fi

echo "Task ${SLURM_ARRAY_TASK_ID}: converting ${YEAR}"
pixi run -e data python -m fronts.data.generate_fronts \
    --config configs/regenerate_fronts.yaml \
    --convert_only \
    --year "$YEAR"
