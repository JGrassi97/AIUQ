#!/bin/bash

# Input variables (should be passed via env or set before calling the script)
HPCROOTDIR=%HPCROOTDIR%
CHUNK_START_DATE=%CHUNK_START_DATE%
CHUNK_END_DATE=%CHUNK_END_DATE%

MODEL_NAME=%MODEL.NAME%
MODEL_CHECKPOINT_NAME=%MODEL.CHECKPOINT_NAME%
INI_DATA_PATH=%DIRS.INI_DATA_PATH%

IC_SOURCE=%MODEL.ICS%
# ICS eerie: store of daily means used by the lead-0 check (read-only; skipped when the folder is not there)
IC_CHECK_STORE="%IC_CHECK.STORE%"

JOBNAME=%JOBNAME%
EXPID=%DEFAULT.EXPID%
GSV_CONTAINER=%GSV.CONTAINER%

FDB_HOME=%DIRS.FDB_PATH%

PLATFORM_NAME=%PLATFORM.NAME%

# Derived paths
JOBNAME_WITHOUT_EXPID=$(echo ${JOBNAME} | sed 's/^[^_]*_//')
LOGS_DIR=${HPCROOTDIR}/LOG_${EXPID}
CONFIGFILE=$LOGS_DIR/config_${JOBNAME_WITHOUT_EXPID}
REQUESTS_DIR=${HPCROOTDIR}/requests


# Load Singularity module only on MareNostrum5
if [ "$PLATFORM_NAME" = "MARENOSTRUM5" ]; then
    ml singularity
fi

LIBDIR=${HPCROOTDIR}/lib

source ${LIBDIR}/functions.sh


if [ "$IC_SOURCE" = "era5" ]; then
    SIF_PATH=%PATHS.SIF_FOLDER%/image_era.sif
    prepare_ics_era5 $HPCROOTDIR $LOGS_DIR $CONFIGFILE $SIF_PATH

elif [ "$IC_SOURCE" = "eerie" ]; then
    SIF_PATH=%PATHS.SIF_FOLDER%/image_eerie.sif
    prepare_ics_eerie_mars $HPCROOTDIR $LOGS_DIR $CONFIGFILE $SIF_PATH "$IC_CHECK_STORE"

elif [ "$IC_SOURCE" = "ecmwf-an" ]; then
    # cfgrib/xarray image shared with EERIE; Open Data needs no credentials.
    SIF_PATH=%PATHS.SIF_FOLDER%/image_eerie.sif
    prepare_ics_ecmwf_an $HPCROOTDIR $LOGS_DIR $CONFIGFILE $SIF_PATH

elif [ "$IC_SOURCE" = "ec-earth3" ]; then
    # EC-Earth3 CMIP6 state from ESGF over OPeNDAP (netCDF4 in the EERIE image); no credentials.
    SIF_PATH=%PATHS.SIF_FOLDER%/image_eerie.sif
    prepare_ics_ec_earth3 $HPCROOTDIR $LOGS_DIR $CONFIGFILE $SIF_PATH

elif [ "$IC_SOURCE" = "eerie-fesom" ]; then
    # IFS-FESOM2-SR coupled state from the DKRZ km-scale cloud: GRIB messages over HTTP, decoded with
    # ecCodes (EERIE image); no credentials.
    SIF_PATH=%PATHS.SIF_FOLDER%/image_eerie.sif
    prepare_ics_eerie_fesom $HPCROOTDIR $LOGS_DIR $CONFIGFILE $SIF_PATH

else
    echo "Invalid IC source specified. Please use 'era5' / 'eerie' / 'ecmwf-an' / 'ec-earth3' / 'eerie-fesom'."
    exit 1
fi