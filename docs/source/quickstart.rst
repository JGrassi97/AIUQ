Quickstart
==========

Create an AIUQ experiment with Autosubmit and connect it to your HPC resources.

Before you begin
----------------

* Install Autosubmit on your local machine using the
  `Autosubmit installation guide <https://autosubmit.readthedocs.io/en/master/>`_.
* Set up access to your HPC account and the matching platform configuration. The
  inference jobs need Slurm, Singularity/Apptainer and GPUs; MareNostrum 5 and FELIPE
  are configured in ``conf/platforms.yml``. For another machine see *Running AIUQ at a
  new site* in :doc:`configuration`.
* Prepare model checkpoints, container images and supporting data on the HPC, as described below.
* Choose an available combination in :doc:`models`.

Prepare supporting files
------------------------

Use a shared support directory accessible from the compute nodes. Set
``PATHS.SUPPORT_FOLDER`` to the **AIUQ directory itself**, as shown below.

.. code-block:: text

   <SUPPORT_FOLDER>/
   ├── models/
   │   ├── neuralgcm/       # *.pkl checkpoints
   │   ├── aifs/            # *.ckpt checkpoints
   │   ├── ms-aurora/       # *.ckpt checkpoints
   │   └── weathernext/     # one folder per checkpoint: model1.npz, model2.npz, ...
   ├── sif/                 # image_era.sif, image_eerie.sif (also ecmwf-an),
   │                        # image_neuralgcm.sif, image_anemoi.sif (AIFS 1.x),
   │                        # image_anemoi-2.sif (AIFS 2.x), image_aurora.sif, image_weathernext.sif
   ├── static/              # AIUQ-static.nc, aurora-0.25-static.pickle,
   │                        # aurora-0.25-v1.5-static.pickle
   ├── climatology/         # AIUQ-climatology.nc (built by
   │                        # runscripts/build_climatology.sh); AIUQ-wave-climatology.zarr (built
   │                        # by runscripts/build_wave_climatology.sh), AIFS ENS 2.0 from EERIE
   ├── amip-forcings/       # <FORCING_VERSION>/, AMIP experiments only
   └── aifs_grid.txt        # AIFS N320 grid, used by the AIFS POSTPROCESS job

Checkpoints are resolved as ``<SUPPORT_FOLDER>/models/<MODEL.NAME>/<CHECKPOINT_NAME>``,
so file names must match :doc:`models`. The remaining runtime paths are defined in
``templates/config.yml`` and the job templates.

``remote_set/support_folder.py`` creates the folder and checks it. Run it on the HPC, from a
clone of the repository, for the models, checkpoints and initial conditions you want to use:

.. code-block:: bash

   # show files, sizes, credentials and long jobs; nothing is changed
   python3 remote_set/support_folder.py setup <SUPPORT_FOLDER> --model neuralgcm --ics era5 --dry-run
   # install what is missing
   python3 remote_set/support_folder.py setup <SUPPORT_FOLDER> --model neuralgcm --ics era5
   # list what is present and missing; only reads
   python3 remote_set/support_folder.py check <SUPPORT_FOLDER> --model neuralgcm --ics era5

It needs Python 3.8 or newer and no other package, HTTPS access to
``storage.googleapis.com`` and ``huggingface.co`` (with its download hosts), and ``apptainer``
or ``singularity`` to build the images. If the login node has no internet access, prepare the
folder on another machine and copy it.

A NeuralGCM forecast from ERA5 needs two images, built from ``remote_set/image_era.def``
(ERA5 initial conditions and climatologies) and ``remote_set/image_neuralgcm.def``
(NeuralGCM, JAX with CUDA 12). The initial conditions from EERIE, the ECMWF analysis and
EC-Earth3 use ``remote_set/image_eerie.def``. AIFS uses ``remote_set/image_anemoi.def`` for
the 1.x checkpoints and ``remote_set/image_anemoi-2.def`` for the 2.x ones, Aurora
``remote_set/image_aurora.def`` and WeatherNext ``remote_set/image_weathernext.def``.

.. list-table:: Options
   :header-rows: 1
   :widths: 30 70

   * - Option
     - Meaning
   * - ``--model``, ``--checkpoint``, ``--ics``, ``--forcing``
     - What the folder is for; each can be repeated. A model stands for all its
       checkpoints, unless ``--checkpoint`` names some. ``--forcing`` is for AMIP runs.
   * - ``--all``
     - Every model, source and forcing.
   * - ``--checksum``
     - Also verify the checksum of the files already there; by default only their size.
   * - ``--dry-run`` (setup)
     - Show the plan and change nothing.
   * - ``--from <FOLDER>`` (setup)
     - Copy the files found in a folder with the layout above.
   * - ``--replace`` (setup)
     - Install again the existing files that are not valid. Without it they are reported
       and left as they are. Valid files are always kept.
   * - ``--no-images`` (setup)
     - Do not build container images. ``AIUQ-static.nc`` is then made only if its image is there.

An interrupted download stays in ``<file>.part`` and the next run resumes it; a file gets its
name only after its size and checksum are verified. The exit code is 0 when everything needed
is there, 1 when something is missing or not valid (each file is named) and 2 for wrong
arguments. Credentials are looked for, but their content is never read or printed.

Two files are made by scripts, which ``setup`` runs and which can also be run by hand:

* ``aifs_grid.txt`` by ``runscripts/build_aifs_grid.py``: the N320 grid, computed with Python only;
* ``static/AIUQ-static.nc`` by ``runscripts/build_static.py``, in ``image_era.sif`` or
  ``image_eerie.sif``: ``lsm``, ``sdor``, ``slor`` and ``z`` from ECMWF Open Data (one fixed run,
  2026-01-23 06 UTC) and ``slt`` from ERA5, about 2.5 MB in all. Sources and licences are in the
  attributes of the file.

With ``--check <FILE>`` instead of ``--output <FILE>`` they check an existing file.

.. important::

   Some files have no public source yet: the climatologies and the AMIP forcings. The command
   reports them as missing; copy them from an existing support folder, by hand or with
   ``--from``. The climatologies can also be built, with long jobs that the command suggests
   and never starts. The AIFS POSTPROCESS job also needs
   `CDO <https://code.mpimet.mpg.de/projects/cdo>`_ on the HPC.

The files, with source, size, checksum and what needs them, are listed in
``remote_set/support_files.json``. A new checkpoint in ``docs/support-matrix.yml`` must be added
there too.

Create the experiment
---------------------

The example targets MareNostrum 5; use ``--HPC FELIPE`` on FELIPE:

.. code-block:: bash

   autosubmit expid \
     --description "AIUQ" \
     --HPC MareNostrum5ACC \
     --minimal_configuration \
     --git_as_conf conf/bootstrap/ \
     --git_repo https://github.com/JGrassi97/AIUQ.git \
     --git_branch main

Keep the experiment ID returned by Autosubmit. Create ``<EXPID>/conf/main.yml``
using the example in :doc:`configuration`, and replace the support directory and
HPC user with your own values, then run ``autosubmit create <EXPID>`` and
``autosubmit run <EXPID>``. The :doc:`dashboard` can do the same from a web page.

Data access
-----------

.. list-table:: Initial-condition access
   :header-rows: 1
   :widths: 20 35 45

   * - Source
     - Retrieval
     - Credentials
   * - ERA5
     - Google Cloud Storage
     - None, except a CDS key (``~/.cdsapirc``) for the wave spectra of AIFS ENS 2.0; without
       it the wave period bands are approximated.
   * - EERIE
     - MARS / ECMWF Web API
     - ECMWF Web API credentials required.
   * - ECMWF analysis (``ecmwf-an``)
     - ECMWF Open Data (data.ecmwf.int, Google Cloud mirror)
     - No credentials required. HTTPS access from the platform running ``PREPARE_ICS``.

See the `ECMWF Web API guide <https://www.ecmwf.int/en/computing/software/ecmwf-web-api>`_
for credential setup. Never store credentials in a committed experiment file.

Next, review :doc:`configuration` for output controls and AMIP forcing settings.
To follow running experiments, see :doc:`dashboard`.
