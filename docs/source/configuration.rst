Experiment configuration
========================

The experiment's ``conf/main.yml`` connects a model, initial conditions and HPC
paths. Autosubmit expands these values into the job templates.

Example: AIFS hindcast
----------------------

This example uses AIFS-single with ERA5, a combination marked available in the
support matrix. Replace the HPC path and user code before use.

.. code-block:: yaml

   MODEL:
     NAME: aifs
     CHECKPOINT_NAME: aifs-single-mse-1.1.ckpt
     ICS: era5

   EXPERIMENT:
     RUN_TYPE: hindcast
     MEMBERS: "1 2"
     DATELIST: 20100101
     CHUNKSIZEUNIT: day
     CHUNKSIZE: 2
     NUMCHUNKS: 1
     CALENDAR: standard
     OUT_VARS: [t]
     OUT_FREQ: daily
     OUT_RES: "1"
     OUT_LEVS: [1000, 850, 700, 500, 250, 100, 50, 10]
     FORCING_VERSION: ESA-CCI-v3.0

   PATHS:
     SUPPORT_FOLDER: /path/to/AIUQ
     SIF_FOLDER: "%PATHS.SUPPORT_FOLDER%/sif"

   PLATFORM:
     NAME: MARENOSTRUM5
     USER_CODE: your_hpc_user

Model and initial conditions
----------------------------

``MODEL.NAME``
   Model identifier used by the job configurations: ``aifs``, ``neuralgcm``,
   ``ms-aurora`` or ``weathernext``.
``MODEL.CHECKPOINT_NAME``
   Checkpoint filename. It must match the checkpoint installed under
   ``<SUPPORT_FOLDER>/models/<MODEL.NAME>/``. For ``weathernext`` it is a folder
   (``WeatherNext2_2025``, ``WeatherNextCyclones_Mini_2024``) holding one weights
   file per seed.
``MODEL.ICS``
   Initial-condition source: ``era5``, ``eerie``, ``ecmwf-an``, ``ec-earth3`` or
   ``eerie-fesom``.
   Availability varies by checkpoint; see :doc:`models`.
``MODEL.ICS_EXPERIMENT``, ``MODEL.ICS_MEMBER``
   Optional: the simulation and member the state is read from.
   ``eerie``: MARS ``expver`` (``"0002"``, the default: Tco399, 10 members; ``"0001"``:
   Tco1279, one member) and ``realization`` (``1``, the default, to ``10``); see
   :ref:`eerie-amip`.
   ``ec-earth3``: CMIP6 experiment (``historical``, ``ssp119`` …
   ``ssp585``) and member of EC-Earth3. By default dates up to 2014 use
   ``historical`` and later dates the scenario of ``conf/cards/ics/ec-earth3_card.yml``.
   ``eerie-fesom``: experiment (``hist-1950``/``historical`` or
   ``highres-future-ssp245``/``ssp245``) and member (``r1i1p1f1``, the default,
   ``r2i1p1f1``, ``r3i1p1f1``) of IFS-FESOM2-SR; by default dates up to 2014 use
   ``hist-1950`` and later dates ``highres-future-ssp245``.

Latest ECMWF analysis (``ecmwf-an``)
------------------------------------

``ecmwf-an`` initialises the models from the newest ECMWF IFS analysis published in
`ECMWF Open Data <https://www.ecmwf.int/en/forecasts/datasets/open-data>`_
(the IFS HRES state at step 0, 0.25°, CC BY 4.0). No ECMWF account is needed.

* **Cycle selection.** ``PREPARE_ICS`` picks the newest cycle *T* for which both
  *T*-6 h and *T* are published, searching from 18 UTC of the start date back to
  ``max_lookback_hours`` (card ``conf/cards/ics/ecmwf-an_card.yml``) before 00 UTC.
  Set ``DATELIST`` to today's date to forecast from the latest analysis; a past date
  within the Open Data archive (0.25° files from February 2024, Google Cloud mirror)
  gives that day's 18 UTC analysis. The chosen cycle is stored in the ``analysis_time``
  attribute of the initial conditions, and the model outputs take their valid times
  from it, which may precede the ``DATELIST`` date by up to the lookback.
* **Fields not in Open Data.** ``slt``, ``lsm``, ``sdor``, ``slor`` and ``orog`` come
  from the static file and ``clwc``/``ciwc`` from the ERA5 climatology, as for the other
  sources. ``sst`` is the skin temperature over open sea (271.46 K under ice) and
  ``ci`` is 1 where the IFS ocean model has sea ice (binary, so it slightly
  overestimates the ice edge).
* **Levels.** Open Data publishes 10–1000 hPa; the remaining standard levels are
  interpolated in log-pressure, and 1–7 hPa are extrapolated (temperature following
  the US Standard Atmosphere profile anchored at 10 hPa, hydrostatic geopotential,
  constant winds and humidity).

EC-Earth3 CMIP6 simulations (``ec-earth3``)
-------------------------------------------

``ec-earth3`` initialises the models from the state of the EC-Earth3 CMIP6 simulations
(member ``r4i1p1f1``) at 00 and 06 UTC of the start date, read from ESGF over OPeNDAP
without credentials. It is a climate-model state, not an analysis.

* **Upper air.** EC-Earth3 publishes instantaneous 6-hourly fields on 7 levels
  (925–50 hPa) and daily means on 19 levels (1000–1 hPa). The profiles are the daily
  means plus the 6-hourly departure from them, interpolated in log-pressure between
  the 6-hourly levels, held below 925 hPa and tapered to zero above 50 hPa.
* **Means.** Daily and 6-hourly means (cloud cover, snow, soil moisture, sea ice, SST,
  100 m wind, vertical velocity) are interpolated in time to 00/06 UTC.
* **Derived.** ``sp`` (``msl`` reduced to the static orography), ``d2m``, ``tcwv``,
  ``tcw``, ``skt``, ``sot`` and the cloud layers; static fields and ``clwc``/``ciwc``
  come from the support files. No ocean-wave fields (AIFS ENS v2 is not supported).

.. _eerie-amip:

EERIE AMIP simulations (``eerie``)
----------------------------------

``eerie`` initialises the models from the state of the EERIE IFS AMIP historical
simulations (IFS CY48R1, 1980-2023) at 00 and 06 UTC of the start date, read from the
ECMWF MARS archive (``class=ed``, ``stream=clte``, ``type=fc``) with ECMWF Web API
credentials. It is a climate-model state, not an analysis.

* **Two simulations.** ``expver=0002`` is the 10-member ensemble at Tco399 (28 km),
  ``expver=0001`` a single member at Tco1279 (9 km). They share SST and sea ice but
  have independent weather: a forecast started from one is as far from the other at
  lead 0 as from any unrelated state. The default is ``expver 0002``, ``realization 1``
  (``conf/cards/ics/eerie_card.yml``); ``MODEL.ICS_EXPERIMENT`` (expver) and
  ``MODEL.ICS_MEMBER`` (realization) change it per experiment. Unknown combinations
  are refused before the retrieval.
* **Request.** Four MARS requests per start date (surface, 2 m, soil, 19 pressure
  levels) on 0.25°, instantaneous fields at 00 and 06 UTC.
* **Levels.** The 19 pressure levels (1000–1 hPa) are interpolated to the 37 standard
  levels in log-pressure; the 19 archived levels are kept as they are.
* **Provenance.** The initial conditions carry ``aiuq_ics_class``, ``aiuq_ics_expver``,
  ``aiuq_ics_realization``, ``aiuq_ics_date``, ``aiuq_ics_time``, ``aiuq_ics_source``
  and ``aiuq_ics_check``; every output file repeats them (see :doc:`outputs`).
* **Identity check.** Every GRIB message returned by MARS must carry the requested
  class, expver, realization, date and time, or ``PREPARE_ICS`` fails.
* **Lead-0 check.** T850 of the state (mean of 00 and 06 UTC) is compared with the
  daily mean of the same day of every member in a store of daily means of the
  simulation, ``IC_CHECK.STORE`` (layout
  ``<store>/t/r<NN>/*-t-r<NN>-<YYYY>-<MM>.nc``, variable ``t(valid_time, level,
  latitude, longitude)``, a ``source`` attribute naming the expver). ``PREPARE_ICS``
  fails when the area-weighted mean absolute difference from the source member exceeds
  the limit (2 K: ``check.max_mae`` in the card, ``IC_CHECK.MAX_MAE`` per experiment) or
  another member is closer. Measured on expver 0002: 0.8-1.0 K from the own member,
  2.8-3.8 K from the others and from expver 0001. When the store is missing, holds
  another expver, or lacks the month or the member, the check is not run: the log
  and ``aiuq_ics_check`` say why.
* **Fields from elsewhere.** ``orog``, ``lsm``, ``slt``, ``sdor``, ``slor`` come from the
  static file (operational IFS), ``u100``/``v100``/``clwc``/``ciwc`` from the ERA5
  climatology, the ocean-wave fields from the ERA5 wave climatology (see below).

EERIE coupled simulations (``eerie-fesom``)
-------------------------------------------

``eerie-fesom`` initialises the models from the state of the EERIE coupled simulations
of IFS-FESOM2-SR (AWI: IFS CY48R1 Tco1279 coupled to FESOM2) at 00 and 06 UTC of the
start date, read from the `DKRZ km-scale cloud
<https://easy.gems.dkrz.de/simulations/EERIE/eerie_data-access_online.html>`_ without
an account. It is a climate-model state, not an analysis.

* **Coverage.** ``hist-1950`` has 6-hourly states from 1970-01-01 06 UTC (member
  ``r1i1p1f1``; 1975 for ``r2i1p1f1`` and ``r3i1p1f1``) to 2014;
  ``highres-future-ssp245`` from 2015-01-01 06 UTC to 2099 (2050 for ``r2i1p1f1`` and
  ``r3i1p1f1``). 2015-01-01 cannot be a start date (no 00 UTC state). The Launcher
  checks the dates of member ``r1i1p1f1``.
* **Access.** Each data chunk of the service's ``/kerchunk`` endpoint is one GRIB2
  message of the original output: only the 268 messages of the two states are fetched
  (about 550 MB), at most four at a time, with back-off when the service answers 429
  (it allows 60 simultaneous requests per dataset). The time axis of each collection is
  read once per experiment (cached under ``ics_temp/``) and every message is checked
  against its validity date.
* **Fields.** All published on 0.25°, in the standard units; the 19 pressure levels
  are interpolated to the 37 standard levels in log-pressure. Surface geopotential and
  land-sea mask come from the constant fields of the EERIE IFS AMIP Tco1279 simulation,
  ``slt``/``sdor``/``slor`` from the static file and ``u100``/``v100``/``clwc``/``ciwc``
  from the ERA5 climatology. The ocean-wave fields come from the ERA5 wave climatology
  (see below).
* **SST and sea ice.** NeuralGCM takes them from the same simulation, held at their
  start-date values over the hindcast. AMIP runs are refused with these ICs, since
  they would force the simulated state with observed SST and sea ice.
* **Licence.** CC BY 4.0 in the dataset metadata (AWI); CC BY-NC-SA 4.0 in the WDCC
  archive entry. Check the terms before redistributing outputs.

.. _era5-climatology:

ERA5 climatology of the 100 m wind and cloud water
--------------------------------------------------

``CLIMATOLOGY_DATA`` (``<SUPPORT_FOLDER>/climatology/AIUQ-climatology.nc``) gives ``u100``,
``v100``, ``clwc`` and ``ciwc`` to ``eerie`` and ``eerie-fesom``, and ``clwc`` and ``ciwc``
to ``ecmwf-an`` and ``ec-earth3``.

* **Content.** ERA5 means by calendar month and UTC hour (00, 06, 12, 18) over 1991–2020.
  Each initial-condition time takes its own month and hour.
* **Build.** Once per site, with ``runscripts/build_climatology.sh`` (one Slurm job per
  month, then a job that writes the file). It reads ARCO ERA5 without an account: about
  2 TB of transfer, up to 15 GB for the file and 30 GB of temporary files next to it. Run
  it again to resume. An existing file is replaced only when the new one is complete, and
  kept as ``AIUQ-climatology.nc.before-<date>.bak``.

  .. code-block:: bash

     bash runscripts/build_climatology.sh \
       <SUPPORT_FOLDER>/climatology/AIUQ-climatology.nc \
       <SUPPORT_FOLDER>/sif/image_era.sif <PARTITION> 4

  ``<PARTITION>`` is a CPU partition with internet access; pass ``""`` for the default
  partition of Slurm. The script needs ``singularity`` or ``apptainer`` where it is
  submitted: load the module first where a module provides it. The same holds for
  ``runscripts/build_wave_climatology.sh``.

* **Older files** have the UTC hour only: ``u100``/``v100`` are 1980–1990 means and the
  period of ``clwc``/``ciwc`` is not recorded. They still work, but initial conditions
  built with them differ from those built with the new file: do not mix the two in one
  set of experiments. The ``climatology_period`` attribute of the four variables in the
  initial conditions tells them apart (``1991-01-01/2020-12-31`` for the new file).

Ocean waves for EERIE
---------------------

AIFS ENS 2.0 needs eleven ocean-wave inputs (``swh mwd mwp cdww wmb h1012 … h2530``),
which neither EERIE source (``eerie``, ``eerie-fesom``) publishes. ``PREPARE_ICS`` fills
them from an ERA5 climatology of the calendar day and UTC hour (1991–2020), precomputed
once in ``WAVE_CLIMATOLOGY_DATA`` (``<SUPPORT_FOLDER>/climatology/AIUQ-wave-climatology.zarr``,
built by ``runscripts/build_wave_climatology.sh``, ~4 GB). The build needs a CDS key for
the ERA5 2D wave spectra and takes one to a few days, set by the CDS queue; it resumes
when run again.

* **Fields.** ``swh``, ``mwp``, ``cdww``: means over the years; ``mwd``: circular mean;
  ``h1012`` … ``h2530``: square root of the mean band energy, the bands of each year
  integrated from the ERA5 2D wave spectrum as for ``era5``, on every 8th calendar
  day and interpolated in between; ``wmb``: the ERA5 model bathymetry. 29 February
  averages the leap years only.
* **Masks.** The fields follow EERIE's own surface: NaN over land (where its SST is
  undefined) and, except ``cdww`` and ``wmb``, over sea ice above 30 %, as the ERA5 wave
  fields are. Open-water points of EERIE where the ERA5 climatology is undefined (a
  different coastline or ice edge, within 1°) take the nearest climatological value,
  and 0 for the period bands; farther points stay NaN.
* **Provenance.** Each wave variable carries ``source`` and ``fallback_reason``
  attributes, and the initial conditions a ``wave_fields`` attribute.
* **Effect.** On 5 ERA5 start dates, the fair CRPS of AIFS ENS 2.0 with climatological
  waves, against the true ERA5 waves, was about 1 % worse on days 1–7 and within 1 %
  on days 8–30.
* Without the store, the wave fields are left out of EERIE ICs with a warning; only
  AIFS ENS 2.0 needs them.

Experiment controls
-------------------

``RUN_TYPE``
   ``hindcast`` or ``amip``, depending on model support.
``MEMBERS``
   Space-separated ensemble member identifiers. Deterministic models produce the
   same result from identical initial conditions; initial-condition perturbation
   methods are still under development.
``DATELIST``
   Initial date or date list interpreted by Autosubmit.
``CHUNKSIZEUNIT``, ``CHUNKSIZE``, ``NUMCHUNKS``
   Units, duration and number of chunks used to split the simulation.
``CALENDAR``
   Experiment calendar; the example uses ``standard``.

Output controls
---------------

.. list-table:: Postprocessing settings
   :header-rows: 1
   :widths: 25 35 40

   * - Setting
     - Values
     - Purpose
   * - ``OUT_VARS``
     - List, for example ``[t]``
     - AIUQ-st short names (``variables.yml`` and ``outputs.yml``). Each checkpoint
       writes the names listed in its model card (see :doc:`models`); others
       (for example ``t2m`` with NeuralGCM) are skipped with a warning.
   * - ``OUT_FREQ``
     - ``original`` / ``daily``
     - Output time frequency.
   * - ``OUT_RES``
     - ``original`` / ``0.25`` / ``0.5`` / ``1`` / ``1.5`` / ``2``
     - Target horizontal resolution in degrees: a regular grid with latitudes −90…90
       and longitudes from 0. ``original`` keeps the model grid (N320 for AIFS).
   * - ``OUT_LEVS``
     - List of pressure levels in hPa, or ``original``
     - Pressure-level selection.

Every model writes the same CF-compliant NetCDF files, described in :doc:`outputs`.

Output compression
------------------

``EXPERIMENT.OUT_COMPRESSION`` chooses how the values are stored; the default,
``lossless``, is in ``conf/general.yml``.

.. list-table::
   :header-rows: 1
   :widths: 16 84

   * - Value
     - Storage
   * - ``none``
     - As the model gives them, not compressed.
   * - ``lossless``
     - ``float32``, compressed, nothing rounded. Default.
   * - ``bits``
     - As ``lossless``, rounded to ``KEEPBITS`` significant bits (default 12).
   * - ``integer``
     - Whole degrees, m/s, hPa, metres, millimetres and percent; the other variables
       as ``bits``. Whole millimetres set light rain to zero.
   * - ``mixed``
     - As ``integer`` with precipitation at 0.1 mm: for operational forecasts.
   * - ``custom``
     - A rule per variable, in ``OUT_COMPRESSION_OPTS.CUSTOM``.

.. code-block:: yaml

   EXPERIMENT:
     OUT_COMPRESSION: mixed
     OUT_COMPRESSION_OPTS:       # optional
       KEEPBITS: 12              # 4-23
       CHUNKS: point             # point | map | [valid times, latitudes, longitudes]
       COMPLEVEL: 1              # zlib 1-9
       CUSTOM:                   # only with OUT_COMPRESSION: custom; a list of texts
         - "t2m: {step: 0.5, offset: 273.15}"
         - "default: {keepbits: 12}"

The steps, the errors, the chunks and the command that compresses existing outputs
are in :doc:`outputs`. A wrong value (an unknown preset, bits outside 4-23, a step
of zero, ``custom`` without rules) stops the ``SIM`` job at its start with a message
that names it. One more setting says who produced the data:

.. code-block:: yaml

   OUTPUT_FORMAT:
     INSTITUTION: ""     # written as the global attribute "institution"; left out when empty

Output store
------------

On FELIPE the outputs leave the HPC while the experiment runs, so the scratch
folder holds only the start dates being simulated:

* ``STORE`` runs once per start date, on the Autosubmit host
  (``templates/store.sh``), as soon as every simulation job of that date (and, for
  AIFS, every ``POSTPROCESS`` and ``CLEAN`` job) is done. It moves the outputs of
  that date to ``<OUTPUT_STORE.DIR>/<expid>_<YYYYmmddTHHMMSS>/outputs/`` and removes
  the date's initial conditions. It moves exactly the files the jobs of that date
  wrote: ``write_output`` lists each of them in
  ``<HPCROOTDIR>/store_pending/<SDATE>/<job>.txt``.
* ``PREPARE_ICS`` of a start date waits for every ``SIM`` job two start dates
  earlier (``DEPENDENCIES: SIM-2`` in ``conf/jobs/FELIPE/models/``). Initial
  conditions are prepared at most two dates ahead, and Slurm holds at most about
  two start dates of ``SIM`` jobs instead of the whole experiment. For a stricter
  limit set ``JOBS: {PREPARE_ICS: {DEPENDENCIES: SIM-1}}`` in ``main.yml``
  (dependencies of the same job in several files add up, so the limit can only be
  made stricter there).
* ``ARCHIVE`` runs once, last, after every ``STORE`` job. It copies what is left:
  outputs no ``STORE`` job moved (restart checkpoints), the whole ``LOG_<expid>/``,
  ``runscripts/``, ``conf/`` and ``lib/``, the experiment's Autosubmit
  configuration in ``autosubmit/`` and completes ``archive.json`` (source, time,
  files, bytes, git commit, stored start dates). It then removes ``<HPCROOTDIR>``.

Autosubmit can reuse an expid, so the time of the first copy makes the folder
name unique. ``~/autosubmit/<expid>/OUTPUT_STORE.json`` records the folder:
``partial`` while ``STORE`` jobs have moved some start dates (readers keep using
the HPC folder), ``done`` once ``ARCHIVE`` has finished (the Monitor switches to
the store). A store folder without ``LOG_<expid>/`` belongs to a running
experiment; Compare and Weather skip it.

.. list-table:: ``OUTPUT_STORE`` settings (defaults in ``conf/general.yml``)
   :header-rows: 1
   :widths: 25 35 40

   * - Setting
     - Default
     - Purpose
   * - ``DIR``
     - ``/data/users/<PLATFORM.USER_CODE>/AIUQ-outputs``
     - Store folder on the Autosubmit host. Set it per experiment in ``main.yml``
       or in the Launcher.
   * - ``DELETE_SOURCE``
     - ``true``
     - Remove ``<HPCROOTDIR>`` once a second rsync pass finds nothing left to
       copy. ``false`` keeps the HPC folder.
   * - ``ENABLED``
     - ``true``
     - ``false`` leaves everything on the HPC (the job finishes without doing anything).

The job refuses to move anything while Slurm still lists jobs of the experiment.
Running it again completes the same folder.

AMIP forcings
-------------

For a supported AMIP model, set ``RUN_TYPE: amip`` and choose
``FORCING_VERSION: ESA-CCI-v3.0`` or ``FORCING_VERSION: AIMIP``.
The forcing path is resolved to
``<SUPPORT_FOLDER>/amip-forcings/<FORCING_VERSION>/``. This setting selects prescribed
forcings for AMIP runs; it does not turn a hindcast-only model into an AMIP model.

HPC platform
------------

``PLATFORM.NAME`` selects the matching configuration under ``conf/jobs/``.
The repository includes ``MARENOSTRUM5`` and ``FELIPE`` job directories. Set
``PLATFORM.USER_CODE`` to your HPC user and review ``conf/platforms.yml`` for
site-specific resources and access settings.

Running AIUQ at a new site
--------------------------

Nothing in the repository is tied to a person. Everything that belongs to you or to
your machine is set in one of three places:

.. list-table:: Where site settings live
   :header-rows: 1
   :widths: 30 70

   * - Place
     - What it holds
   * - The experiment's ``conf/main.yml``
     - ``PLATFORM.USER_CODE`` (your HPC user), ``PLATFORM.NAME``,
       ``PATHS.SUPPORT_FOLDER`` and, where the platform archives its outputs,
       ``OUTPUT_STORE.DIR``. The platforms and the default output store take the user
       from ``PLATFORM.USER_CODE``.
   * - ``conf/platforms.yml``
     - The machines: host, scheduler, queue or partition, scratch folder and project
       of each platform. ``FELIPE`` and MareNostrum 5 are examples that work as they are
       for users of those machines; the MareNostrum 5 ``PROJECT`` is the allocation the
       framework was developed on, replace it with yours.
   * - ``conf/jobs/<PLATFORM.NAME>/``
     - One file per model and per initial-condition source: which platform each job
       runs on, its resources, wall-clock limits and dependencies. ``site.yml`` in the same
       folder holds the modules the jobs load (``SITE``, below).

The new machine needs Slurm. To add it, start from the template in
``conf/site-template/``:

1. Fork the repository, so that Autosubmit can clone your configuration.
2. Copy the job files and give them the name of your site (letters, digits and ``_``)
   in place of ``MYSITE``:

   .. code-block:: bash

      NAME=<your site>
      cp -r conf/site-template/jobs conf/jobs/$NAME
      grep -rl MYSITE conf/jobs/$NAME | xargs sed -i "s/MYSITE/$NAME/g"

3. Copy the three platforms of ``conf/site-template/platforms.yml`` into
   ``conf/platforms.yml``, with the same name in place of ``MYSITE``: a login platform of
   type ``ps`` for the jobs that need the internet, a Slurm platform for the GPU jobs and
   one for the CPU jobs. Replace the values marked ``CHANGE``. Keep
   ``USER: "%PLATFORM.USER_CODE%"`` so that no user name is committed.
4. Set the modules in ``conf/jobs/<NAME>/site.yml`` (below), and adjust the memory, the
   wall-clock limits and the GPU request (``CUSTOM_DIRECTIVES``) in
   ``conf/jobs/<NAME>/models/``.
5. Prepare the support folder on the HPC (:doc:`quickstart`).
6. Commit and push, create the experiment with ``--HPC <NAME>`` and
   ``--git_repo <your fork>``, and set ``PLATFORM.NAME: <NAME>`` in ``main.yml``.
   ``autosubmit inspect <EXPID>`` writes the job scripts without submitting them: check
   the ``#SBATCH`` lines and the modules there first.

The template keeps the outputs on the HPC. For an `Output store`_, add the ``STORE`` and
``ARCHIVE`` jobs of ``conf/jobs/FELIPE/models/<model>/<model>.yml``, remove ``CLEAN``
where that file has none, and set ``OUTPUT_STORE.DIR``.

.. list-table:: ``SITE`` settings (``conf/jobs/<PLATFORM.NAME>/site.yml``)
   :header-rows: 1
   :widths: 25 75

   * - Setting
     - Purpose
   * - ``MODULES``
     - Modules every job that runs a container loads first: what provides ``singularity``
       or ``apptainer``. MareNostrum 5: ``singularity``.
   * - ``MODULES_CDO``
     - Modules the AIFS ``POSTPROCESS`` job loads before ``MODULES``: what provides
       ``cdo``. MareNostrum 5: ``EB/apps EB/install CDO/2.2.2-gompi-2023b``.

Both are one text with the names separated by spaces, passed to ``module load`` in that
order. Empty (the default, and the value on FELIPE) or absent, nothing is loaded. An
experiment can override them in its ``main.yml``. A module that cannot be loaded stops the
job.

Jobs and climatology build scripts run the images with ``singularity``, or with
``apptainer`` where there is no ``singularity`` command, and stop with an error message
when neither is found.

The :doc:`dashboard` and the agent skill (``skill/``) read their own site settings
from files in your home folder; neither has a built-in host or user.
