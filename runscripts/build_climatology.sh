#!/bin/bash
# Build the ERA5 climatology of u100, v100, clwc and ciwc (runscripts/build_climatology.py) on a Slurm CPU partition.
#
#   bash runscripts/build_climatology.sh <FILE> <SIF> [PARTITION] [TASKS]
#
# FILE       output netCDF, e.g. <SUPPORT_FOLDER>/climatology/AIUQ-climatology.nc (CLIMATOLOGY_DATA); a file already
#            there is replaced only at the end, and kept as FILE.before-<date>.bak
# SIF        Singularity image with xarray, zarr, gcsfs and netCDF4 (image_era.sif)
# PARTITION  CPU partition with internet access (default felipe); TASKS months built at the same time (default 4)
#
# Submits an array of 12 jobs (one per month) and then finalize. Re-running the script resumes, once the jobs of the
# previous run have ended.
set -euo pipefail
FILE=$(readlink -f "$1"); SIF=$2; PARTITION=${3:-felipe}; TASKS=${4:-4}
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LOGS=${FILE}.logs; mkdir -p "$LOGS"
RUN="singularity exec --bind $(dirname "$FILE") --bind $CODE $SIF python3 $CODE/build_climatology.py"

BUILD=$(sbatch --parsable -p "$PARTITION" -c 8 --mem=16G -t 2-00:00:00 -J clim_build --array="1-12%$TASKS" \
    -o "$LOGS/build_%a.out" --wrap "$RUN build --output $FILE --months \$SLURM_ARRAY_TASK_ID --workers 16")
FINAL=$(sbatch --parsable --dependency="afterok:$BUILD" -p "$PARTITION" -c 1 --mem=4G -t 12:00:00 -J clim_final \
    -o "$LOGS/finalize.out" --wrap "$RUN finalize --output $FILE")
echo "build $BUILD (12 months, $TASKS at a time), finalize $FINAL; logs in $LOGS"
