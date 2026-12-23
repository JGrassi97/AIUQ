#!/bin/bash

# Anemoi image for an AIFS checkpoint (conf/cards/models/aifs_card.yml, 'checkpoints' block): the
# 2.x checkpoints need anemoi-inference 0.8 / torch 2.7 (remote_set/image_anemoi-2.def), the 1.x
# ones keep the original image. Usage: aifs_sif_name <checkpoint file name>
aifs_sif_name() {
    case "$1" in
        aifs-*-[2-9].*.ckpt) echo "image_anemoi-2.sif" ;;
        *)                   echo "image_anemoi.sif" ;;
    esac
}

# Function to prepare ICs from ERA5 source
prepare_ics_era5() {
    local hpc_rootdir="$1"
    local logs_dir="$2"
    local configfile="$3"
    local sif_path="$4"

    aiuq_root=$(dirname "$(dirname "$sif_path")")

    echo "Downloading ERA5 data..."
    singularity exec \
        --nv \
        --bind "$hpc_rootdir","$logs_dir" \
        --bind "$aiuq_root:$aiuq_root:ro" \
        --env HPCROOTDIR="$hpc_rootdir" \
        --env configfile="$configfile" \
        "$sif_path" \
        python3 "$hpc_rootdir/runscripts/download_era5.py" --config "$configfile"
}


# Function to prepare ICs from the latest ECMWF analysis (ECMWF Open Data, IFS step 0)
prepare_ics_ecmwf_an() {
    local hpc_rootdir="$1"
    local logs_dir="$2"
    local configfile="$3"
    local sif_path="$4"

    aiuq_root=$(dirname "$(dirname "$sif_path")")

    echo "Downloading the latest ECMWF analysis from ECMWF Open Data..."
    singularity exec \
        --bind "$hpc_rootdir","$logs_dir" \
        --bind "$aiuq_root:$aiuq_root:ro" \
        --env HPCROOTDIR="$hpc_rootdir" \
        --env configfile="$configfile" \
        "$sif_path" \
        python3 "$hpc_rootdir/runscripts/download_ecmwf_an.py" --config "$configfile"
}


# Function to prepare ICs from the EC-Earth3 CMIP6 simulations (ESGF, OPeNDAP)
prepare_ics_ec_earth3() {
    local hpc_rootdir="$1"
    local logs_dir="$2"
    local configfile="$3"
    local sif_path="$4"

    aiuq_root=$(dirname "$(dirname "$sif_path")")

    echo "Reading the EC-Earth3 CMIP6 state from ESGF (OPeNDAP)..."
    singularity exec \
        --bind "$hpc_rootdir","$logs_dir" \
        --bind "$aiuq_root:$aiuq_root:ro" \
        --env HPCROOTDIR="$hpc_rootdir" \
        --env configfile="$configfile" \
        "$sif_path" \
        python3 "$hpc_rootdir/runscripts/download_ec_earth3.py" --config "$configfile"
}


# Function to prepare ICs from the EERIE coupled simulations of IFS-FESOM2-SR (DKRZ km-scale cloud)
prepare_ics_eerie_fesom() {
    local hpc_rootdir="$1"
    local logs_dir="$2"
    local configfile="$3"
    local sif_path="$4"

    aiuq_root=$(dirname "$(dirname "$sif_path")")

    echo "Reading the IFS-FESOM2-SR (EERIE) state from the DKRZ km-scale cloud..."
    singularity exec \
        --bind "$hpc_rootdir","$logs_dir" \
        --bind "$aiuq_root:$aiuq_root:ro" \
        --env HPCROOTDIR="$hpc_rootdir" \
        --env configfile="$configfile" \
        "$sif_path" \
        python3 "$hpc_rootdir/runscripts/download_eerie_fesom.py" --config "$configfile"
}


# Function to prepare ICs from EERIE source
# a) From mars
prepare_ics_eerie_mars() {
    local hpc_rootdir="$1"
    local logs_dir="$2"
    local configfile="$3"
    local sif_path="$4"
    local check_store="${5:-}"      # store of daily means for the lead-0 check (optional)

    aiuq_root=$(dirname "$(dirname "$sif_path")")

    # The store is only read; without the folder the check reports "not run" instead of failing.
    local bind_store=()
    if [ -n "$check_store" ] && [ -d "$check_store" ]; then
        bind_store=(--bind "$check_store:$check_store:ro")
    fi

    echo "Downloading EERIE data..."
    singularity exec \
        --nv \
        --bind "$hpc_rootdir","$logs_dir" \
        --bind "$aiuq_root:$aiuq_root:ro" \
        "${bind_store[@]}" \
        --env HPCROOTDIR="$hpc_rootdir" \
        --env configfile="$configfile" \
        "$sif_path" \
        python3 "$hpc_rootdir/runscripts/download_eerie.py" --config "$configfile"
}

# b) From local archive
prepare_ics_eerie_local() {
    local hpc_rootdir="$1"
    local logs_dir="$2"
    local configfile="$3"
    local sif_path="$4"

    echo "Downloading EERIE data..."
    singularity exec \
        --nv \
        --bind "$hpc_rootdir","$logs_dir" \
        --env HPCROOTDIR="$hpc_rootdir" \
        --env configfile="$configfile" \
        "$sif_path" \
        python3 "$hpc_rootdir/runscripts/retrieve_eerie_local.py" --config "$configfile"
}