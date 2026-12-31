#!/bin/bash

HPCROOTDIR=%HPCROOTDIR%
EXPID=%DEFAULT.EXPID%
JOBNAME=%JOBNAME%

source %HPCROOTDIR%/lib/functions.sh
SIF_PATH=%PATHS.SIF_FOLDER%/image_weathernext.sif
AIUQ_ROOT=$(dirname "$(dirname "$SIF_PATH")")

JOBNAME_WITHOUT_EXPID=$(echo "$JOBNAME" | sed 's/^[^_]*_//')

logs_dir="${HPCROOTDIR}/LOG_${EXPID}"
configfile="${logs_dir}/config_${JOBNAME_WITHOUT_EXPID}"
# The outputs this job writes are listed here; the STORE job of the start date moves them (templates/store.sh).
OUTPUT_RECORD="${HPCROOTDIR}/store_pending/%SDATE%/${JOBNAME}.txt"

# Modules of the site (SITE.MODULES, conf/jobs/<PLATFORM.NAME>/site.yml)
load_modules "%SITE.MODULES%" || exit 1

# NVIDIA_TF32_OVERRIDE=0: full float32 matrix products on the GPU. With TF32 (the default on recent NVIDIA
# cards) JAX rounds their inputs to a 10-bit mantissa (seen in NeuralGCM as steps in the global-mean
# geopotential; not measured with this model).
container_exec --nv \
    --bind "$HPCROOTDIR:$HPCROOTDIR" \
    --bind "$AIUQ_ROOT:$AIUQ_ROOT:ro" \
    --env HPCROOTDIR="$HPCROOTDIR" \
    --env configfile="$configfile" \
    --env AIUQ_OUTPUT_RECORD="$OUTPUT_RECORD" \
    --env PYTHONNOUSERSITE=1 \
    --env NVIDIA_TF32_OVERRIDE=0 \
    "$SIF_PATH" \
    python3 "$HPCROOTDIR/runscripts/sim_weathernext.py" \
        -c "$configfile"
