# AIUQ scorecards (prototype)

Generator of the AIUQ scorecards in the "Overlap" identity (`docs/brand/README.md`): four A4 pages per
checkpoint × initial-condition source. Moved here on 2026-12-10 from session scratchpads; still a prototype.

| File | Role |
|---|---|
| `build.py` | `metrics/<stem>.json` → `scorecard_<stem>.html` (A4), printed to PDF by headless Chrome |
| `figures.py`, `plot.py` | synthetic fields and region ranking; SVG figures (contour maps on Equal Earth, line charts, plume, rulers) in the brand colours and map scales |
| `old.py` | text helpers and the credits table |
| `credits.yml` | credits and licences per checkpoint and IC source (checked 2026-12-10) |
| `scorecard.css`, `viewer.html` | page style; viewer of the prototype pages |
| `metrics/*.json` | example metrics (AIFS ENS 1.0 from ERA5 and from EC-Earth3) — synthetic data |
| `extract.py` | runs on felipe: metrics + fields from an experiment in the output store, Z500 verified against ERA5 daily means |
| `run.sh` | builds the two example cards and their PDF/PNG previews (macOS, Google Chrome, uv) |

Status: the example cards use synthetic fields (`figures.Fields`); `extract.py` is the first step towards real data
(pilot experiment a03t). Not yet merged with `tools/report/` (`figstyle.py`, `aiuq_report.css`).
Generated files (`scorecard_*.html`, `*.pdf`, `pv_*.png`, `sheet_*.png`) are not tracked.
