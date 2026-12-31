#!/bin/bash

# Shell functions shared by the job templates and the climatology build scripts. Sourced as is, never rendered by
# Autosubmit: keep it free of placeholders.

# Load the modules of the site. Usage: load_modules "<names separated by spaces>", the value of SITE.MODULES or
# SITE.MODULES_CDO (conf/jobs/<PLATFORM.NAME>/site.yml). Nothing to load is fine: Autosubmit renders a setting that
# is not there, or "", as an empty text and a key without a value as None. A YAML list arrives as ['a', 'b'] and is
# read as its names.
load_modules() {
    local modules
    modules=$(printf '%s' "${1:-}" | tr "[]',\"" ' ')
    case "${modules// /}" in ""|None) return 0 ;; esac
    # Not quoted: one argument per module.
    if ! module load $modules; then
        echo "ERROR: could not load the modules '${modules}' on $(uname -n): check SITE.MODULES and SITE.MODULES_CDO" \
             "in conf/jobs/<PLATFORM.NAME>/site.yml" >&2
        return 1
    fi
}

# The container command of this host: singularity or, where only that is installed, apptainer (same options).
container_command() {
    local name
    for name in singularity apptainer; do
        if command -v "$name" >/dev/null 2>&1; then
            echo "$name"
            return 0
        fi
    done
    echo "ERROR: neither 'singularity' nor 'apptainer' found on $(uname -n). If a module provides it, name the module" \
         "in SITE.MODULES (conf/jobs/<PLATFORM.NAME>/site.yml), or load it before running a script by hand." >&2
    return 1
}

# Run "<container command> exec" with the given arguments.
container_exec() {
    local container
    container=$(container_command) || return 1
    "$container" exec "$@"
}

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
    container_exec \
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
    container_exec \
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
    container_exec \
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
    container_exec \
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
    container_exec \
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
    container_exec \
        --nv \
        --bind "$hpc_rootdir","$logs_dir" \
        --env HPCROOTDIR="$hpc_rootdir" \
        --env configfile="$configfile" \
        "$sif_path" \
        python3 "$hpc_rootdir/runscripts/retrieve_eerie_local.py" --config "$configfile"
}
