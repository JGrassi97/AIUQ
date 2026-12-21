# AIUQ scorecards

Four A4 pages per experiment (one checkpoint × one source of initial conditions) in the "Overlap" identity
(`docs/brand/README.md`). Every scorecard stands alone: no number is compared with another model.

## Make scorecards

```bash
tools/scorecards/scorecard /data/users/jgrassi/AIUQ-scorecards            # every experiment in the folder
tools/scorecards/scorecard /data/users/jgrassi/AIUQ-scorecards/a03t_20261210T153540
tools/scorecards/scorecard <run> --host local --out ~/Desktop             # on a machine that sees /data
```

Paths are on the host that reads the output store (default `AIUQ_HPC_HOST` from `~/.aiuq/config`, else `felipe`).
The command copies `extract.py` to a temporary folder on that host, runs it (about 10 minutes: most of it reads the
ERA5 1991–2020 climatology), brings back `metrics.json` and `fields.npz` to `extracts/<run>/`, deletes the remote
folder, builds the HTML and prints `scorecard_<expid>__<checkpoint>__<ics>.pdf` with headless Google Chrome into `--out`,
else `AIUQ_SCORECARD_OUT` from `~/.aiuq/config`, else `tools/scorecards/pdf/`.
Nothing is filled in by hand: model, checkpoint and initial conditions come from the attributes of the AIUQ outputs
(`aiuq_model`, `aiuq_checkpoint`, `aiuq_initial_conditions`).

Needs on this machine: `uv` and Google Chrome (or Chromium). On the host: `~/.local/bin/uv`, or
`AIUQ_SCORECARD_PYTHON` set to a Python with numpy, xarray and netCDF4.

## What is measured

The layout is fixed: every scorecard has the same sections and figures in the same places. A figure whose data does
not exist is a grey "Not applicable" area with the reason (the model does not produce the variable, the output is
daily so the first 6 hours are not resolved, the initial conditions are a simulated state with no real weather to
compare with, or no ERA5 reference on hand yet).

Today the ERA5 reference on hand is Z500 daily means (`/data/datasets/obs/ERA5/geopotential/day`): useful range,
error, spread / error, rank histograms, start against the 1991–2020 range and drift are measured for Z500. Adding an
ERA5 field means reading it in `extract.py` and listing it in `REF_ON_HAND` in `build_real.py`.

## Files

| File | Role |
|---|---|
| `scorecard`, `scorecard.py` | command line: store → extraction on the host → HTML → PDF |
| `extract.py` | runs on the host: metrics and fields of one experiment, verified against ERA5 daily means |
| `build_real.py` | `extracts/<run>/` → `scorecard_<stem>.html`, in the prototype layout, grey where data is missing |
| `credits.yml` | credits and licences per checkpoint and IC source (checked 2026-12-10); checkpoint file → entry; IC short name and whether it can be verified |
| `plot.py`, `figures.py` | SVG figures (contour maps on Equal Earth, line charts, rulers) in the brand colours; region ranking |
| `build.py`, `old.py`, `metrics/*.json` | the prototype with synthetic data (AIFS ENS 1.0 from ERA5 and EC-Earth3), its text helpers and credits table; `run.sh` builds it |
| `scorecard.css`, `viewer.html` | page style; viewer of the prototype pages |

Names and grids of the checkpoints come from `docs/support-matrix.yml`, the variables a checkpoint can produce from
`conf/cards/models/<model>_card.yml`. Generated files (`extracts/`, `pdf/`, `scorecard_*.html`, `*.pdf`) are not tracked.
Not yet merged with `tools/report/` (`figstyle.py`, `aiuq_report.css`).
