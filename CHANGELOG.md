# Changelog

All notable changes to AIUQ are listed here. Versions follow [semantic versioning](https://semver.org/).

## [1.1.0] - unreleased

### Fixed
- **Aurora 1.5 stopped with "StepBuffer is full" when `INNER_STEPS` was below 6** (issue #68): the buffer had one slot
  per 6 h model step, while the model gives one output every `INNER_STEPS` hours. Aurora 1.5 and 1.5 Ensemble now write
  every output with `INNER_STEPS` 1, 2 or 3. Any other value except 6, and any value except 6 with Aurora 1.0, stops
  the job before the model is loaded: values above 6, or below 6 with Aurora 1.0, spaced the output times by
  `INNER_STEPS` although the model steps 6 h, so outputs written that way have wrong times. The default, 6, is unchanged.
- **NeuralGCM daily totals on the wrong days** (`tp` with `OUT_FREQ: daily`, issue #67): the zero total at the start of the
  run made an extra day before the start date, and an AMIP run split the last day of every chunk of `CHUNK_STEPS` steps
  between two files (and added a day of NaN to the other variables). Now the steps of an unfinished day are kept, also in
  the restart checkpoint, and the day is written once, with the chunk that finishes it. AMIP daily files are named after
  the days they hold: with chunks of whole days, `tp` files start and end one day before those of `t`, except at the
  ends of the run. A daily AMIP run cannot resume in the middle of a day from a checkpoint of an older version: it stops
  and asks to start again. Daily `tp` of AMIP runs made before this change, with chunks of whole days, can be repaired by
  adding the two values of each day found in two files and dropping the day before the start date. 6-hourly output and
  the other models are unchanged.
- **Soil type upside down in the static file** (`slt` in `static/AIUQ-static.nc`, issue #59): the file used until now, made
  by hand, had `slt` with north and south exchanged; its other fields (`lsm`, `sdor`, `slor`, `z`) are right. Every source
  of initial conditions copies `slt` from this file, but only Aurora 1.0 (`aurora-0.25-pretrained.ckpt`,
  `aurora-0.25-finetuned.ckpt`) reads it, and only when `aurora-0.25-static.pickle` is not in the support folder: other
  forecasts are not affected. **Existing sites:** `remote_set/support_folder.py check` now reports that file as not valid;
  the same choices with `setup --replace` build it again (needs `image_era.sif` or `image_eerie.sif`). By hand, on a node
  with internet access: `apptainer exec --bind <SUPPORT_FOLDER> --bind <CODE> <SUPPORT_FOLDER>/sif/image_era.sif python3
  <CODE>/runscripts/build_static.py --output <SUPPORT_FOLDER>/static/AIUQ-static.nc --replace`. The other fields keep the
  same values. Initial conditions already prepared keep the old `slt`; prepare them again only for the Aurora case above.
- **ERA5 wave spectra: the wait for the CDS was too short** (`ICS: era5` with AIFS ENS 2.0): `PREPARE_ICS` gave up on a
  2D wave spectrum after one hour in the CDS queue and built the period bands `h1012` … `h2530` from the wave
  partitions instead, with only a warning in the log. In two reforecasts of December 2026 this happened on 5 of 16 start
  dates, every time with the request still queued; when the spectrum came, it came within a quarter of an hour. The wait
  is now 6 hours per request (`auxiliary.wave_spectrum.timeout_s` in `conf/cards/ics/era5_card.yml`, and the default of
  `retrieve_spectrum`), the status of the CDS job is asked less often as the wait grows (every 5 s at first, up to every
  60 s) and its changes are logged. `PREPARE_ICS` with ERA5 has a wallclock of 13 hours and its platforms
  (`FELIPE`, `MARENOSTRUM5-LOGIN-NOOVERLAP-2`) a `MAX_WALLCLOCK` of 14 hours. Initial conditions made before this change
  may carry the approximation: look for "wave spectrum not available" in the `PREPARE_ICS` log, or at the `source`
  attribute of the bands.
- **EERIE initial conditions were interpolated linearly in pressure between levels** (`ICS: eerie`): MARS holds 19
  pressure levels, and the 18 other standard levels were filled by `check_pressure_levels` with an interpolation linear in
  p, while every other source (`ecmwf-an`, `ec-earth3`, `eerie-fesom`) interpolates in log(p). Geopotential is close to
  linear in log(p), so on those levels it was too high: about 40 m at 775 hPa, 70 m at 350 hPa, 120 m at 125 hPa and
  2 km at 2-3 hPa (global means of two start dates); t, u, v and q went through the same interpolation. The 19 archived
  levels were not affected. `check_pressure_levels` now calls `to_standard_levels` (log(p)), for every caller; ERA5 has
  all 37 levels and is unchanged. Initial conditions from EERIE made before this change, and the forecasts started
  from them, carry the old interpolation.
- **EERIE initial conditions came from another simulation than the 10-member ensemble** (`ICS: eerie`): the MARS
  request used `expver=0001`, the single-member Tco1279 (9 km) run, while the EERIE ensemble used for verification is
  `expver=0002` (Tco399, 28 km, 10 members). The two share SST and sea ice but have independent weather, so forecasts
  "from EERIE" were as far from member 1 of the ensemble at lead 0 as from any other member (T850: 3.2 K against 0.8-1.2 K
  for the right state, instantaneous field against daily mean). The source is now explicit: `expver` and `realization`
  in `conf/cards/ics/eerie_card.yml` (default `0002`, `1`), per experiment `MODEL.ICS_EXPERIMENT` (expver) and
  `MODEL.ICS_MEMBER` (realization); `0001` stays available. All models share the retrieval (`download_eerie.py`).
  Experiments run before this change with `ICS: eerie` started from `expver 0001`, whatever their outputs say.

### Added
- **Installation guide** (`remote_set/README.md`, issue #61): from a new machine to a first short forecast (NeuralGCM from
  ERA5), with the files, images and credentials of the other models and IC sources. The README and the documentation link
  to it instead of repeating the steps. The recipes and a run on a clean account are still to be tried.
- **Scripts that make `AIUQ-static.nc` and `aifs_grid.txt`** (issue #59), until now without a source.
  `runscripts/build_static.py` takes `lsm`, `sdor`, `slor`, `z` from ECMWF Open Data (one fixed run) and `slt` from ARCO
  ERA5, anonymously; `runscripts/build_aifs_grid.py` computes the N320 grid with Python only. Both check their result and,
  with `--check`, an existing file. `support_folder.py setup` runs them, the first after its image is there.
- **Command that creates and checks the support folder** (`remote_set/support_folder.py`, issue #55): `setup` creates
  the folder tree and installs what the chosen models, checkpoints and IC sources need (`--dry-run` shows files, sizes,
  credentials and long jobs); `check` only reads, names what is missing and returns a non-zero exit code. Downloads
  resume, are verified by size and checksum and get their name only at the end; existing files are never overwritten
  without `--replace`. Images are built from the recipes in `remote_set/`. Files without a public source are reported
  as missing and can be copied with `--from`. The files are listed in `remote_set/support_files.json`, which replaces
  the downloads of `remote_set/get_models.txt` (now only a pointer to the command). Python 3.8 or newer, no packages.
- **Recipes of the ERA5 and NeuralGCM images** (`remote_set/image_era.def`, `remote_set/image_neuralgcm.def`), the two
  images a NeuralGCM forecast from ERA5 needs. The package versions are those of the images in use on FELIPE; the
  NeuralGCM recipe starts from the official Python image, with the CUDA 12 libraries from pip, instead of the Docker image
  used so far. The recipes have not been built yet. `tests/test_image_recipes.py` checks that they cover every
  third-party import of the scripts they run.
- **Recipes of the EERIE and AIFS 1.x images** (`remote_set/image_eerie.def`, for the initial conditions from EERIE, the
  ECMWF analysis and EC-Earth3, and `remote_set/image_anemoi.def`), with the package versions of the images in use on
  FELIPE and covered by the same test. `remote_set/image_aurora.def` installs Aurora at a fixed commit, the one of the
  image in use, instead of GitHub `main`, and checks that the Aurora 1.5 classes are there. Not built yet.
- **Job templates for any Slurm site**: nothing in `templates/` checks the platform name any more. The modules of the jobs
  are a setting of the site, `SITE.MODULES` (container command) and `SITE.MODULES_CDO` (`cdo`, AIFS `POSTPROCESS`), in the
  new `conf/jobs/<PLATFORM.NAME>/site.yml`; the default is no modules. MareNostrum 5 loads the same modules as before and
  FELIPE none. Jobs and climatology build scripts run the images with `singularity`, or `apptainer` where that is the only
  one, and stop with a clear message when neither is found (`load_modules`, `container_command` and `container_exec` in
  `lib/functions.sh`). `conf/site-template/` has the platforms and the job files of every model and IC source to copy for
  a new site; see "Running AIUQ at a new site" in the documentation. The templates need the new `lib/functions.sh` on the
  HPC: after updating the code of an existing experiment, run its `SYNCHRONIZE` job again.
- **Provenance and checks of the EERIE initial conditions**: the ICs and every output file carry `aiuq_ics_class`,
  `aiuq_ics_expver`, `aiuq_ics_realization`, `aiuq_ics_date`, `aiuq_ics_time`, `aiuq_ics_source` and `aiuq_ics_check`
  (`RunInfo` copies the `aiuq_ics_*` attributes of the ICs of the start date, `ICS_PROVENANCE_PATH`). `PREPARE_ICS`
  fails when a GRIB message is not of the requested class, expver, realization, date and time, and when the state is
  not the source member of a store of daily means of the simulation (`IC_CHECK.STORE`, default
  `/data/users/<user>/eerie/daily`): T850 (mean of 00 and 06 UTC) further than 2 K from the member's daily mean, or
  closer to another member. Not run, and said so in the log and in `aiuq_ics_check`, when the store, the month or the
  member is missing or the store holds another expver. New `AIUQst_lib/ic_check.py`, tests in `tests/test_ic_check.py`.
- **AIFS ENS 2.0 from EERIE with climatological ocean waves** (`ICS: eerie` and `eerie-fesom`): EERIE has no wave
  fields, so `PREPARE_ICS` fills the eleven wave inputs of AIFS ENS 2.0 (`swh mwd mwp cdww wmb h1012 … h2530`) from an
  ERA5 climatology of the calendar day and UTC hour, 1991-2020 (means; circular mean for `mwd`; square root of the mean
  band energy for the period bands, integrated from the ERA5 2D wave spectrum as for `ICS: era5`, on every 8th
  calendar day (00 UTC, for every hour) and interpolated in between; ERA5 bathymetry). The fields are placed on EERIE's
  own land and sea ice (NaN there, as ERA5 waves; `cdww`/`wmb` over sea ice too); coastline and ice-edge gaps of the
  climatology within 1° take the nearest value (0 for the bands). Variable attributes and the ICs' `wave_fields`
  attribute record that the waves are climatological. The climatology is precomputed once
  (`runscripts/build_wave_climatology.py`/`.sh`: 1,380 spectra from the CDS, which needs a CDS key, then a Slurm array
  reading ARCO ERA5 anonymously; one to a few days, set by the CDS queue; resumable) into `WAVE_CLIMATOLOGY_DATA`
  (`<SUPPORT_FOLDER>/climatology/AIUQ-wave-climatology.zarr`, ~4 GB, 16-bit packed); without it the wave fields are
  left out with a warning, as before. A store whose bands come from the wave partitions has to be rebuilt. On 5 ERA5
  start dates (1993-2015, 30 days, 5 members) the fair CRPS of z500, t850, msl, u850, t2m and tp against the true ERA5
  waves was about 1 % worse on days 1-7 and within 1 % afterwards (about 25 % worse on days 1-7 with partition bands).
  Lookup and mask logic in `AIUQst_lib/wave_climatology.py`, with tests.
- **Checkpoint names and facts in the dashboard**: every checkpoint in `docs/support-matrix.yml` has a `title` and a
  one-line `about`, plus standard facts taken from the model cards and papers (`developer`, `released` when stated,
  `training` data and years, `grid`, `licence`, `paper` with link). The Launcher and the Monitor show the name instead
  of the file name, linked to the checkpoint's page, with the facts of the chosen checkpoint; the Monitor also names
  every kind of initial conditions (EC-Earth3, ECMWF analysis, EERIE coupled).
- **EERIE coupled initial conditions** (`ICS: eerie-fesom`, branch `ics/eerie-fesom`): the state of the EERIE coupled
  simulations of IFS-FESOM2-SR (AWI; IFS CY48R1 Tco1279 + FESOM2 5 km) at 00 and 06 UTC, read from the DKRZ km-scale
  cloud without an account: `hist-1950` (6-hourly from 1970) up to 2014, `highres-future-ssp245` (to 2099) after,
  member `r1i1p1f1` by default (`r2i1p1f1`, `r3i1p1f1`: 1975–2050). Optional `MODEL.ICS_EXPERIMENT` /
  `MODEL.ICS_MEMBER`. Only the 268 GRIB messages of the two states are fetched (about 550 MB per date) from the
  service's `/kerchunk` endpoint and decoded with ecCodes in the EERIE image, at most four at a time with back-off on
  HTTP 429/5xx; each collection's time axis is read once per experiment and every message is checked against its
  validity date. All fields are published on 0.25° except surface geopotential and land-sea mask (constant fields of
  the EERIE IFS AMIP Tco1279 run), `slt sdor slor` (static file) and `u100 v100 clwc ciwc` (ERA5 climatology).
  NeuralGCM takes the SST and sea ice of the same simulation; the Launcher refuses AMIP runs and start dates outside
  the 6-hourly coverage. No ocean-wave fields: AIFS ENS 2.0 is not supported. Every other NeuralGCM, AIFS and Aurora
  checkpoint is "available" after 2-day test runs on FELIPE (2026-12-03, from 2000-07-01 of `hist-1950` and 2060-07-01
  of `highres-future-ssp245`, 2 members for ensemble checkpoints). Licence: CC BY 4.0 in the dataset metadata, CC BY-NC-SA 4.0 in the WDCC entry.
- **Outputs stored while the experiment runs** (branch `workflow/rolling-archive`, FELIPE): a `STORE` job per start
  date (Autosubmit host, `templates/store.sh`) moves the outputs of that date to the output store as soon as its
  simulations are done and removes its initial conditions; `ARCHIVE` moves only what is left at the end. The jobs
  list the files they write (`write_output` → `<HPCROOTDIR>/store_pending/<SDATE>/<job>.txt`), so `STORE` moves
  exactly those. `PREPARE_ICS` of a start date now waits for the `SIM` jobs two dates earlier: a long experiment
  (e.g. a 30-year climatology, 731 start dates) keeps the initial conditions and outputs of a few dates on the HPC
  instead of ~1 TB, and Slurm holds about two dates of `SIM` jobs instead of thousands. `OUTPUT_STORE.json` says
  `partial` while dates are being stored; shared code of the two jobs in `lib/output_store.sh`.
- **WeatherNext 2** (`MODEL.NAME: weathernext`, branch `models/weathernext-2`): Google DeepMind's ensemble model
  (FGN, [github.com/google-deepmind/weathernext](https://github.com/google-deepmind/weathernext), code Apache 2.0,
  weights CC BY 4.0, released August 2026). Two checkpoints, each a folder with one weights file per
  independently trained model ("seed"): `WeatherNext2_2025` (operational, 0.25°, 4 seeds, fine-tuned on HRES
  analyses) and `WeatherNextCyclones_Mini_2024` (1°, 1 seed). Member *m* runs seed ((*m* − 1) mod *n*) + 1 with its
  own noise, so an ensemble takes the same number of members from every seed, as in the paper. Inputs at T−6h
  and T from the AIUQ-st initial conditions (`z t u v w q` on 13 levels, `t2m msl u10 v10 u100 v100 sst`, surface
  geopotential and land-sea mask); outputs the same fields plus `tp` (6 h totals). New image
  `remote_set/image_weathernext.def` (weathernext v0.3.0, JAX with CUDA 12). Verified so far on FELIPE on CPU: with
  the same inputs the AIUQ code gives the same forecast as the upstream demo, to the bit; the 1° model from the
  ECMWF analysis gives physical fields. **`WeatherNext2_2025` does not run on FELIPE**: one 0.25° step does not
  fit in the 46 GB of an L40S (upstream recommends an 80 GB GPU); it ran on CPU only, for tests.
  `WeatherNextCyclones_Mini_2024` runs on an L40S (48 h in under a minute; same result as on CPU up to rounding).
  The Autosubmit chain is still to be tested.
- **Every output variable of every checkpoint** (branch `cards/output-variables`): the model cards list per checkpoint
  what `SIM` can write (`checkpoints` block), checked against the checkpoints themselves (AIFS metadata, Aurora model
  classes, NeuralGCM `data_to_xarray`) and the upstream documentation. New outputs: AIFS diagnostics `tp cp sf ro
  ssrd strd tcc lcc mcc hcc u100 v100`, soil temperature `stl1 stl2`, ENS 2.0 `fscov`; Aurora 1.5 `i10fg blh` and its
  hourly totals as mean rates/fluxes (`avg_tprate avg_tsrwe avg_sdswrf avg_tnlwrf avg_sduvrf`); NeuralGCM
  precipitation checkpoints `tp` (de-accumulated from the running total) and `avg_ie`. The output-only fields are
  defined in the new `conf/AIUQ-st/v100/outputs.yml` (the IC sources are not asked for them). Outputs now carry
  `units`, `long_name` and, for totals and means, the period (`aiuq_period`, `cell_methods`); daily output sums the
  accumulations instead of averaging them.
- The Launcher offers the variables and levels of the chosen checkpoint and rejects the others; the Monitor names and
  scales the new variables; Weather shows model gusts and, marked ≈, Aurora 1.5 precipitation estimated from its
  hourly rate; the `aiuq options` command prints the outputs per checkpoint.
- **EC-Earth3 CMIP6 initial conditions** (`ICS: ec-earth3`): the state of
  the EC-Earth3 `historical` and ScenarioMIP simulations (member `r4i1p1f1`) read from ESGF over OPeNDAP, only the
  time steps needed. Upper-air profiles combine the 6-hourly fields (7 levels) with the daily means (19 levels);
  the variables EC-Earth3 does not publish are derived or taken from the support files. Optional
  `MODEL.ICS_EXPERIMENT` / `MODEL.ICS_MEMBER`. The vertical-interpolation helpers of the ECMWF analysis moved to
  `AIUQst_lib/pressure_levels.py`. Verified on FELIPE with every checkpoint except AIFS ENS 2.0 (no wave fields);
  the NeuralGCM deterministic checkpoints do not pass (see Known issues).
- **AIFS ENS v2** (`MODEL.CHECKPOINT_NAME: aifs-ens-crps-2.0.ckpt`, ECMWF's operational ensemble model since
  May 2026): 14 pressure levels (10 hPa added), snow depth and soil moisture in input, the ocean-wave component
  (11 wave fields in input and output) and vertical velocity as a diagnostic. It needs a new container image
  (`remote_set/image_anemoi-2.def`: anemoi-inference 0.8.3, torch 2.7, FlashAttention 2.8), chosen by the AIFS
  templates from the checkpoint name; the 1.x checkpoints keep `image_anemoi.sif`. Verified on FELIPE from ERA5 and
  from the ECMWF analysis; not available with EERIE and EC-Earth3, which have no wave fields.
- **AIUQ-st v100**: the standard adds the wave fields (`swh`, `mwd`, `mwp`, `cdww`, `wmb`, `h1012` … `h2530`, type
  `wave`, sea points only) as *optional* variables; everything else is as in v010, which stays in
  `conf/AIUQ-st/v010` as reference. ERA5 takes them from ARCO ERA5 (the period bands `h1012` … `h2530`, not
  archived, are derived from the wave partitions), the ECMWF analysis from the `wave` stream of Open Data.
  Initial conditions written with v010 lack the wave fields and cannot initialise AIFS ENS v2, but remain valid
  for every other checkpoint.
- `SAVE_ICS` for AIFS builds the checkpoint input from the checkpoint metadata (`Checkpoint.variables_from_input`)
  instead of a hard-coded field list, so one model card covers the 1.x and 2.x checkpoints
  (`checkpoints` block of `conf/cards/models/aifs_card.yml`: fields masked over sea, image).
- **Output store**: on FELIPE a final `ARCHIVE` job (Autosubmit host, `templates/archive.sh`) moves the experiment
  folder from the HPC scratch to `<OUTPUT_STORE.DIR>/<expid>_<time>/` (unique even when Autosubmit reuses an expid;
  default `/data/users/<PLATFORM.USER_CODE>/AIUQ-outputs`, configurable per experiment in `main.yml` or in the Launcher): outputs,
  checkpoints, all job logs, the code that ran, the Autosubmit configuration and an `archive.json` record (git commit
  included). The HPC folder is removed only after verification, and `~/autosubmit/<expid>/OUTPUT_STORE.json` points
  to the store. The Monitor, the Launcher (new "Output store" field), Compare, Weather and the `aiuq` skill follow it.

### Changed
- **Climatology build scripts: no default partition** (`runscripts/build_climatology.sh`, `build_wave_climatology.sh`): it
  was `felipe`. Without the `PARTITION` argument, or with `""`, Slurm uses its own default; on FELIPE pass `felipe`.
- **ERA5 climatology by month and UTC hour, 1991-2020** (issue #7; `ICS: eerie`, `eerie-fesom`, `ecmwf-an`,
  `ec-earth3`): `u100`, `v100`, `clwc` and `ciwc` of `CLIMATOLOGY_DATA` varied with the UTC hour only, so every start
  date got the same values whatever the season. The new `runscripts/build_climatology.py`/`.sh` builds all four from
  ARCO ERA5 as means by calendar month and UTC hour (resumable, bounded memory, source and period in the attributes);
  it replaces `runscripts/update_wind_climatology.py`. Every reader selects the month and the UTC hour of each IC time
  and loads only those fields; `download_era5.py` and `retrieve_eerie_local.py` took the first two hours of the file.
  **The file has to be built on each site** (see the README); files without months still work. ICs built with the old
  file (100 m wind 1980-1990, cloud water of unrecorded period) differ from those built with the new one: the
  `climatology_period` attribute of the four variables in the ICs tells them apart.
- **One CF-compliant output format for every model** (`aiuq_output_format` 1.0, described in the new documentation
  page "Output format"). NeuralGCM, Aurora and AIFS used to write their files each in its own way; they now go
  through one writer (`runscripts/AIUQst_lib/output.py`):
  - NetCDF-4 files following CF-1.8, dimensions `(valid_time, [level,] latitude, longitude)` for all models
    (NeuralGCM stored longitude before latitude, AIFS named them `lat`/`lon`), latitudes south to north, levels
    from 1000 hPa upwards, CF attributes on every coordinate;
  - the initial time of the forecast (`time`), the lead time (`step`) and the member (`number`) in every file:
    AIFS files had lost them in the cdo regridding;
  - `standard_name`, `long_name`, CF units and the ECMWF parameter number on every variable; totals and means
    carry `cell_methods` and the period they refer to (`valid_time_bnds`); fields at 2, 10 and 100 m a `height`;
  - global attributes that say what wrote the file: model, checkpoint, initial conditions, experiment, member,
    commit, and the institution when `OUTPUT_FORMAT.INSTITUTION` is set;
  - compressed and chunked as the experiment asks (next entry). Files are written under a temporary name, read
    back, compared with what was computed and renamed when complete.
  The AIFS `POSTPROCESS` job writes the final file in the AIFS image after cdo
  (`runscripts/finalize_aifs_output.py`). Verified with the IOOS compliance checker (no CF-1.8 error) and by
  rewriting real outputs in the four model images; the Monitor, Compare, Weather and AIUQ-store read the new
  files unchanged. Outputs written before this change keep their format.
- **Output compression, chosen per experiment**: `EXPERIMENT.OUT_COMPRESSION` = `none` | `lossless` (default) |
  `bits` | `integer` | `mixed` | `custom`, with `OUT_COMPRESSION_OPTS` (`KEEPBITS` 4-23, `CHUNKS` point / map /
  three numbers, `COMPLEVEL`, `CUSTOM`). Until now SIM wrote uncompressed files, `float64` for NeuralGCM and
  Aurora: an operational run (3 models, 10 members, 10 days at 0.25 degrees) took about 100 GB.
  - `lossless` is `float32` with zlib and shuffle; `bits` rounds to significant bits; `integer` and `mixed` store
    the variables that have a step as CF integers (`scale_factor` / `add_offset`): 1 degree C, 1 m/s, 1 hPa, 1 m,
    1 %, and precipitation at 1 mm (`integer`) or 0.1 mm (`mixed`). The steps are in the AIUQ-st standard (`pack`).
  - One library for the three models and for AIFS after cdo (`runscripts/AIUQst_lib/compression.py`); every file
    is verified before it gets its name and says how it is stored in `aiuq_compression` (JSON).
  - `runscripts/compress_outputs.py` compresses existing outputs in place: parallel, verified before the atomic
    replacement, repeatable. It recognises the files compressed by the earlier scripts and leaves alone a file
    stored with less precision than asked.
  - Launcher: the presets with a size estimate, advanced options and a rule table for `custom`; `mixed` proposed
    for `ics: ecmwf-an`, `lossless` otherwise; warnings and errors in the preview. New JSON fields
    `out_compression`, `out_compression_opts`. Monitor: the scheme and the size of every experiment.
  - The rules of `custom` are a list of texts in `main.yml`: Autosubmit hands the jobs single values only, so a
    nested mapping would be lost; a job that does not find its rules stops instead of using others.
- **AIUQ-st v100 describes every variable for CF**: `standard_name` (49 of 62 variables, checked against version
  95 of the CF table), `height`, and the units in CF notation (`m2 s-2` instead of `m2 s**-2`, `1` instead of
  `(0 - 1)` and `Numeric`, `m` instead of `m of water equivalent`). `z` is named "Geopotential", which is what
  its units say (it was "Geopotential height").
- **No personal or site values in the repository.** The FELIPE platforms take the HPC user and the scratch folder
  from `PLATFORM.USER_CODE` of the experiment's `main.yml` (as MareNostrum 5 already did), and the default output
  store is `/data/users/<PLATFORM.USER_CODE>/AIUQ-outputs`. Experiments whose `main.yml` sets `USER_CODE` (every
  experiment created by the Launcher) resolve to the same folders as before.
- **Dashboard**: the settings that describe an installation have no default any more and must be set in
  `~/.config/aiuq-dashboard.env`: `AIUQ_REMOTE_HOST`, `AIUQ_REMOTE_BASE`, `AIUQ_LAUNCH_PLATFORM`,
  `AIUQ_SUPPORT_FOLDER`, `AIUQ_REMOTE_DELETE_ROOTS` (`AIUQ_REMOTE_USER` defaults to the local user). `install.sh`
  lists the ones still empty, and the dashboard names a missing setting instead of guessing; a Launcher delete is
  refused while the HPC folder cannot be determined. **When updating an existing installation, add these settings
  before restarting the service.** The HPC helpers are now `helpers/hpc_probe.py`, `hpc_preview.py`, `hpc_delete.py`.
- **Launcher**: the support status of a checkpoint with an IC source comes from `docs/support-matrix.yml` of the
  chosen branch instead of a table in the code, so it follows the documentation (and knows `ecmwf-an`).
- **Agent skill**: `aiuq` reads the two hosts and the experiments folder from `~/.aiuq/config`
  (`skill/aiuq/config.example`) and has no built-in host; `aiuq site` prints the settings and the user's site notes
  (`~/.aiuq/site.md`, template `skill/aiuq/site.example.md`), which hold what is specific to an installation. New
  optional settings `AIUQ_AS_BIN`, `AIUQ_DASH_SOCK`, `AIUQ_GPU_PARTITIONS`, `AIUQ_SRUN_PARTITION`.
- Documentation: "Running AIUQ at a new site" (`docs/source/configuration.rst`) says where every site setting
  lives and how to add a machine. `tests/test_no_site_paths.py` fails when a personal path or a built-in host
  comes back.

### Removed
- **ACE**: the planned ACE2-ERA5 integration is dropped. The model is gone from the support matrix
  (`docs/support-matrix.yml`, README table, Launcher), the documentation, the brand colours (`docs/brand`, four
  model colours are left) and the dashboard. No code, job or image for it had been added.

### Fixed
- **Full float32 precision for NeuralGCM on the GPU**: the `SIM` job now sets `NVIDIA_TF32_OVERRIDE=0`
  (`templates/sim_neuralgcm.sh`; also `templates/sim_weathernext.sh`, the other JAX model, not tested there). On
  recent NVIDIA cards (FELIPE's L40S) JAX matrix products use TF32 by default, which rounds their inputs to a 10-bit
  mantissa. In NeuralGCM this rounds the global mean of log surface pressure in the spectral transform: the decoded
  geopotential was offset at every level (global mean at 1000 hPa 796 instead of 920 m² s⁻² for 1992-08-23, as on the
  CPU) and jumped by about 90 m² s⁻² (1.1 hPa) in one model step whenever that mean crossed a rounding boundary
  (212 of 300 30-day runs had one to three jumps); the hour-to-hour noise of the global mean was four times larger.
  With the setting the GPU matches the CPU and the jumps are gone; run time is unchanged. NeuralGCM runs made before
  this fix carry the offset, most visibly in `z`. The PyTorch models (AIFS, Aurora) do not use TF32 for matrix
  products by default.
- **ERA5 wave spectra fetched only for models that read the wave bands**: `PREPARE_ICS` with `ICS: era5` asked the
  CDS for the two 2D wave spectra of every start date (about 125 MB each, up to an hour in the CDS queue) for every
  model. `download_era5.py` now does it only when the model's card lists the period bands (AIFS); for NeuralGCM,
  Aurora and WeatherNext the bands are approximated from the wave partitions, as before the spectra were introduced.
- **Ocean-wave period bands from ERA5 for AIFS ENS 2.0** (`h1012` … `h2530`, which ERA5 does not archive): they are
  now integrated from the ERA5 2D wave spectrum (param 140251, 24 directions × 30 frequencies), fetched from the CDS
  dataset `reanalysis-era5-complete` for each initial time (about 125 MB, deleted after use; needs a CDS key in
  `~/.cdsapirc`), with the new `AIUQst_lib/era5_spectra.py` (plain `requests`, no new package in the images) and
  `waves.bands_from_spectrum`. Until now each wave partition's whole energy went into the band of its mean period:
  against the bands of the IFS analysis (28 September 2026) that method had a spatial correlation of 0.45 to 0, no
  energy over 56–98% of the ocean and spurious 4–6 m maxima in the 21–30 s bands, and a test with climatological
  bands showed that it degraded the first week of AIFS ENS 2.0 forecasts from ERA5 (CRPS of 500 hPa geopotential
  about 20% worse on day 1). The spectrum bands match IFS with correlation 0.98 for 10–17 s. If the spectrum
  cannot be fetched, the bands are approximated from the partitions spread over the bands with a JONSWAP spectrum
  of their mean period (`wave_partition_shape: jonswap` in the ERA5 card; correlation 0.89–0.66 for 10–21 s); the
  old method stays available as `shape="narrow"`. ICs written before this change (e.g. the a02h hindcast) used the
  old bands.
- **Dashboard maps failed with `ModuleNotFoundError: No module named 'netCDF4'`**: the map and time-series
  helpers ran with the first `python3` of the HPC login shell, which on FELIPE became a conda base environment
  without netCDF4 and numpy (installed with `conda init` on 2026-12-04). The dashboard now looks once for a Python
  that imports both (`python3`, then `/usr/bin/python3*`, `/usr/local/bin/python3*`) and looks again if one stops
  working; `AIUQ_REMOTE_PYTHON` still chooses it (now empty by default). The error names the setting when no such
  Python is found.
- **Data tab offered files still being written**: for a running AIFS experiment the output list held the
  `*_temp.nc` (SIM) and `*_grid.nc` (POSTPROCESS) files, which are renamed or removed within minutes, so a map
  often failed with `No such file or directory` (a02h: 42 of 53 listed files). The probe now leaves them out, as
  `compress_outputs.py` already did.
- **`STORE` marked FAILED after storing the outputs**: `templates/store.sh` set its own `EXIT` trap (to remove a
  temporary file), which replaced the one of the Autosubmit job header that writes the end of the `_STAT_` file and
  the `_COMPLETED` flag. The outputs were stored and the initial conditions removed, but `ARCHIVE` never started
  (seen in a02g). The file is now removed without a trap.
- **ERA5 initial conditions had their static fields upside down** (`orog lsm slor sdor slt`, from the static
  support file): `download_era5.py` overwrote the coordinates of the south-to-north static file with the
  north-to-south ERA5 ones instead of aligning by value, so mountains and land-sea mask were mirrored north to
  south. Now aligned like the other sources (`align_support_grid`). AIFS already detected and undid the flip
  (`ics_aifs.py`), and Aurora takes its static fields from its own files; WeatherNext used them as stored (seen in
  a02g) and now undoes the flip of initial conditions prepared before the fix.
- **Out of memory in the SIM post-processing with fine output grids**: NeuralGCM and Aurora regridded every model
  level to `OUT_RES` and only then selected `OUT_LEVS`. A 16-day NeuralGCM run with `OUT_RES: 0.25` and two levels
  needed about 60 GB and was killed (limit 48 GB). Levels are now selected first and the regridding works in blocks
  of time steps: the same run peaks at about 3.5 GB, and results are unchanged.
- **AIFS output times were 12 h early**: `valid_time` was rebuilt from the first IC state (T−6h) instead of the
  initial state used by AIFS (T), so every AIFS step was labelled 12 h before its true valid time (and daily means
  mixed the wrong hours). Times now come from the states returned by the model. Existing AIFS 6-hourly outputs can
  be corrected by adding 12 h to `valid_time`; daily means must be recomputed.
- **AIFS ignored `OUT_RES`**: the POSTPROCESS job always regridded to 1°. It now produces the requested grid
  (0.25° / 0.5° / 1° / 1.5° / 2°, the same regular grids as the other models) and keeps the native N320 grid for
  `original`. AIFS experiments run with another `OUT_RES` need SIM and POSTPROCESS again (the native SIM output is
  removed after POSTPROCESS).
- AIFS POSTPROCESS now fails when cdo fails (it used to finish as COMPLETED without the output), removes the SIM
  output only after the final file is written, and skips variables the SIM did not produce.

### Verified
- **Support matrix, 2026-11-21** (FELIPE, commit `d1880c0`): every combination that was "work in progress" was run
  as a 2-day forecast through the Launcher (19 experiments, 2 members for ensemble checkpoints) and its outputs
  checked: no NaN, temperature and geopotential height at 850 and 500 hPa within physical ranges, stable global
  means, different members. 16 are now available: AIFS ENS 2.0 from ERA5 and from the ECMWF analysis; AIFS single
  1.1 and the four Aurora checkpoints from EERIE; from EC-Earth3 the three NeuralGCM stochastic checkpoints, AIFS
  single 1.1, AIFS ENS 1.0 and the four Aurora checkpoints. The same runs exercised the site-settings change
  (user, scratch folder and output store resolved from `PLATFORM.USER_CODE`) and the `ARCHIVE` job.

### Known issues
- **NeuralGCM deterministic checkpoints from EC-Earth3** (`deterministic_0_7/1_4/2_8_deg.pkl`, still work in
  progress): the jobs complete, but the outputs have unphysical values at isolated points over the tropical oceans
  from the first output time (temperature at 850 hPa up to 3199 K with `deterministic_1_4`, 380 K with
  `deterministic_2_8`; a few points of geopotential height with `deterministic_0_7`). The same checkpoints are
  clean from ERA5 and the stochastic checkpoints are clean from EC-Earth3, which points to the EC-Earth3 initial
  state for these checkpoints.
- ECMWF accepts at most 5 queued MARS requests per user: several `ICS: eerie` experiments started together fail in
  `PREPARE_ICS` with `USER_QUEUED_LIMIT_EXCEEDED`. Start them one at a time.
- Aurora 1.5 writes precipitation, snowfall and radiation only for the last hour of each 6 h step; their units are
  not documented upstream (inferred: m and J m⁻²). None of the new outputs has been produced by a real run yet.
- AIFS output files (written by cdo) name the horizontal dimensions `lat`/`lon`; the other models use
  `latitude`/`longitude`.

## [1.0.0] - 2026-11-17

First stable release. The ERA5 and ECMWF-analysis combinations of the support matrix were run on FELIPE for this
release; the EERIE column keeps its 0.x status and will be re-tested. See the support matrix in the
[README](README.md) and the [documentation](https://aiuq.readthedocs.io).

### Added
- **Microsoft Aurora** (`MODEL.NAME: ms-aurora`): 0.25° pretrained, fine-tuned, 1.5 and 1.5 Ensemble checkpoints.
  The 1.5 Ensemble is stochastic: each member gets a reproducible noise seed from its member number.
- **Latest ECMWF analysis** as initial conditions (`ICS: ecmwf-an`): IFS HRES step 0 from ECMWF Open Data, with
  analysis-cycle selection, selective GRIB downloads and fallback fields. No ECMWF account needed.
- **FELIPE** (Politecnico di Torino) platform: Slurm job configuration with memory and wall-clock limits measured
  for each job.
- **Dashboard** (`tools/dashboard`): an Autosubmit Monitor (read-only) and an AIUQ Launcher to create, start, stop and
  delete experiments, served on a private Unix socket.
- Sphinx documentation on Read the Docs, with the support matrix generated from `docs/support-matrix.yml`;
  `docs/generate_table.py` regenerates the README table from the same file.
- `runscripts/update_wind_climatology.py`, a resumable tool that adds the 100 m wind climatology from ARCO ERA5
  to the climatology file.
- Test suite (`tests/`): ECMWF analysis and EERIE retrieval, fallbacks, wind climatology, output streaming, output
  regridding and support-matrix consistency.

### Changed
- Model outputs are written to disk step by step and post-processed one variable at a time, so memory no longer
  grows with forecast length or number of output variables. NeuralGCM hindcasts unroll in blocks of `CHUNK_STEPS`
  steps instead of the whole run at once.
- AIFS output files and folders use the AIUQ-st names, as for the other models (for example `t2m/` instead of
  `2t/`). Scripts that read AIFS surface outputs from 0.x experiments need the new names.
- EERIE initial conditions use expver 0001 and soil moisture, with validated ERA5 fallbacks for fields that are not
  archived.
- AMIP forcings are selected with `EXPERIMENT.FORCING_VERSION` (`ESA-CCI-v3.0` or `AIMIP`) and loaded from
  `<SUPPORT_FOLDER>/amip-forcings/<FORCING_VERSION>/`.
- The support folder is mounted read-only in the containers.
- The documentation and the README use the GitHub repository (`https://github.com/JGrassi97/AIUQ.git`).

### Fixed
- **NeuralGCM runs longer than one chunk** (`CHUNK_STEPS`, AMIP runs in 0.x): every chunk after the first skipped
  one model state and its outputs were labelled 6 h early. Each chunk now continues exactly from the previous one
  (verified bit-for-bit against a single-chunk run). AMIP outputs produced with 0.x should be regenerated.
- **Missing values at the grid edges with `OUT_RES`**: regridding NeuralGCM and Aurora outputs left all-NaN rows at
  the poles (latitudes beyond the outermost model row: ±88–90° at 2.8°, ±90° at 0.7°, −90° for Aurora) and, for
  NeuralGCM, all-NaN columns just below 360° (no periodic wrap). Longitude is now interpolated periodically and
  polar rows take the outermost model row; all other values are unchanged.
- A requested output variable that the model does not produce (for example `t2m` with NeuralGCM) is skipped with a
  warning instead of failing the SIM job after the forecast; the job fails only if none is available.
- AIFS with `OUT_LEVS: original` no longer fails.
- Checkpoint download links: AIFS links pointed to the Hugging Face web page instead of the file, and NeuralGCM
  links required a Google login.
- `EARTHKIT_REGRID_CACHE` was set to a literal string in the AIFS templates.
- FELIPE GPU jobs are submitted to the `gpu` partition, which FELIPE's Slurm now requires.

### Known issues
- Aurora output files are written by xarray 2025.12, which stores the `step` coordinate with a `dtype` attribute.
  Older xarray versions fail to open them; use xarray ≥ 2025.12 or `xr.open_dataset(..., decode_timedelta=False)`.
- AIFS forecasts on GPU are not bit-reproducible: two identical runs differ slightly from the first step.
- NeuralGCM specific humidity (`q`) can be slightly negative (down to about −1 g/kg at a few percent of the points),
  from the model's spectral representation; the initial conditions are positive. AIUQ does not clip it.
- NeuralGCM output files are laid out (time, level, longitude, latitude), the other models (time, level, latitude,
  longitude). Select by dimension name rather than by position.

### Removed
- The GitLab mirror workflow.
- ACE is listed as planned for a later release (it was marked as in development for ERA5 but has no integration yet).

## [0.2.0] - 2026-03-24

AMIP simulations with AIMIP and ESA-CCI-v3.0 forcings.

[1.1.0]: https://github.com/JGrassi97/AIUQ/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/JGrassi97/AIUQ/compare/v0.2.0...v1.0.0
[0.2.0]: https://github.com/JGrassi97/AIUQ/releases/tag/v0.2.0
