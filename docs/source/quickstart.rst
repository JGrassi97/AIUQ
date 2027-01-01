Quickstart
==========

.. _installation guide: https://github.com/JGrassi97/AIUQ/blob/main/remote_set/README.md

To install AIUQ on a new machine, follow the `installation guide`_: it goes step by step from
nothing to a first short forecast (Autosubmit, ssh access, HPC platform, credentials, support
folder, first experiment).

If AIUQ is already installed:

1. Choose an available combination of model and initial conditions in :doc:`models`.
2. Check that the support folder has its files, with ``support_folder.py check`` (below).
3. Create the experiment, write its ``conf/main.yml`` (:doc:`configuration`) and run it: the
   commands are in `First experiment`_. The :doc:`dashboard` can do the same from a web page.

Some sources of initial conditions need credentials: see `Credentials`_.

.. _First experiment: https://github.com/JGrassi97/AIUQ/blob/main/remote_set/README.md#7-first-experiment
.. _Credentials: https://github.com/JGrassi97/AIUQ/blob/main/remote_set/README.md#5-credentials

Support folder
--------------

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

``remote_set/support_folder.py`` creates the folder (``setup``) and says what is missing
(``check``); the `installation guide`_ shows how to use it. It needs Python 3.8 or newer and no
other package, HTTPS access to ``storage.googleapis.com`` and ``huggingface.co`` (with its
download hosts), and ``apptainer`` or ``singularity`` to build the images.

.. code-block:: bash

   python3 remote_set/support_folder.py setup <SUPPORT_FOLDER> --model neuralgcm --ics era5 --dry-run

The images are built from the recipes in ``remote_set/``, which have the same names:

* ``image_era.def``: ERA5 initial conditions and climatologies;
* ``image_eerie.def``: initial conditions from EERIE, the ECMWF analysis and EC-Earth3;
* ``image_neuralgcm.def``: NeuralGCM, JAX with CUDA 12;
* ``image_anemoi.def``: AIFS 1.x checkpoints, anemoi-inference 0.6, torch 2.5, FlashAttention;
* ``image_anemoi-2.def``: AIFS 2.x checkpoints, anemoi-inference 0.8, torch 2.7, FlashAttention;
* ``image_aurora.def``: Aurora;
* ``image_weathernext.def``: WeatherNext.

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

Next, review :doc:`configuration` for output controls and AMIP forcing settings.
To follow running experiments, see :doc:`dashboard`.
