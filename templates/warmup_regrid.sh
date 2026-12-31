#!/bin/bash

HPCROOTDIR=%HPCROOTDIR%
EXPID=%DEFAULT.EXPID%
JOBNAME=%JOBNAME%

source %HPCROOTDIR%/lib/functions.sh
SIF_PATH=%PATHS.SIF_FOLDER%/$(aifs_sif_name "%MODEL.CHECKPOINT_NAME%")

JOBNAME_WITHOUT_EXPID=$(echo ${JOBNAME} | sed 's/^[^_]*_//')
AIUQ_ROOT=$(dirname "$(dirname "$SIF_PATH")")
logs_dir=${HPCROOTDIR}/LOG_${EXPID}
configfile=$logs_dir/config_${JOBNAME_WITHOUT_EXPID}

EARTHKIT_CACHE=${HPCROOTDIR}/earthkit_cache
export EARTHKIT_REGRID_CACHE=${EARTHKIT_CACHE}

# Modules of the site (SITE.MODULES, conf/jobs/<PLATFORM.NAME>/site.yml)
load_modules "%SITE.MODULES%" || exit 1

container_exec --nv \
    --bind $HPCROOTDIR \
    --bind "$AIUQ_ROOT:$AIUQ_ROOT:ro" \
    --env HPCROOTDIR=$HPCROOTDIR \
    --env configfile=$configfile \
    ${SIF_PATH} \
    python3 $HPCROOTDIR/runscripts/warmup_regrid.py -c $configfile