#!/bin/bash
# Build the ERA5 ocean-wave climatology (runscripts/build_wave_climatology.py) on a Slurm CPU partition.
#
#   bash runscripts/build_wave_climatology.sh <STORE> <SIF> [PARTITION] [TASKS] [DAYS]
#
# STORE      output zarr, e.g. <SUPPORT_FOLDER>/climatology/AIUQ-wave-climatology.zarr (WAVE_CLIMATOLOGY_DATA)
# SIF        Singularity/Apptainer image with xarray, zarr, gcsfs, cdsapi and eccodes (image_era.sif); the
#            spectra need a CDS key (~/.cdsapirc) and take one to a few days in the CDS queue
# PARTITION  CPU partition with internet access; without it, or with "", Slurm uses its default partition
# TASKS      parallel array tasks (default 6); DAYS (default 1-366)
#
# The jobs run the image with the container command found here (singularity or apptainer): where a module provides
# it, load the module first.
#
# Submits: init (unless STORE exists) -> the CDS spectra -> an array of TASKS jobs over the days -> finalize. Re-running
# the script resumes: spectra already fetched and days already built are skipped.
set -euo pipefail
STORE=$(readlink -m "$1"); SIF=$2; PARTITION=${3:-}; TASKS=${4:-6}; DAYS=${5:-1-366}
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$CODE/../lib/functions.sh"
CONTAINER=$(container_command) || exit 1
ON=${PARTITION:+--partition=$PARTITION}      # empty: Slurm chooses
LOGS=${STORE}.logs; mkdir -p "$LOGS" "$(dirname "$STORE")"
RUN="$CONTAINER exec --bind $(dirname "$STORE") --bind $CODE $SIF python3 $CODE/build_wave_climatology.py"
FIRST=${DAYS%-*}; LAST=${DAYS#*-}

DEP=""
if [ ! -e "$STORE" ]; then
    INIT=$(sbatch --parsable $ON -c 2 --mem=8G -t 00:30:00 -J wclim_init -o "$LOGS/init.out" \
        --wrap "$RUN init --output $STORE")
    DEP="--dependency=afterok:$INIT"
fi
SPECTRA=$(sbatch --parsable $DEP $ON -c 2 --mem=24G -t 2-00:00:00 -J wclim_spectra -o "$LOGS/spectra.out" \
    --wrap "$RUN spectra --output $STORE --days $DAYS")
ARRAY=$(sbatch --parsable --dependency=afterok:$SPECTRA $ON -c 8 --mem=24G -t 2-00:00:00 -J wclim_days \
    --array=0-$((TASKS - 1)) -o "$LOGS/days_%a.out" --wrap "
        N=\$(( ($LAST - $FIRST + 1 + $TASKS - 1) / $TASKS )); A=\$(( $FIRST + SLURM_ARRAY_TASK_ID * N ))
        B=\$(( A + N - 1 )); [ \$B -gt $LAST ] && B=$LAST; [ \$A -gt $LAST ] && exit 0
        $RUN days --output $STORE --days \$A-\$B --workers 32")
FINAL=$(sbatch --parsable --dependency=afterok:$ARRAY $ON -c 1 --mem=4G -t 00:30:00 -J wclim_final \
    -o "$LOGS/finalize.out" --wrap "$RUN finalize --output $STORE")
echo "init ${INIT:-skipped}, spectra $SPECTRA, days $ARRAY (array of $TASKS), finalize $FINAL
partition ${PARTITION:-chosen by Slurm}; logs in $LOGS"
