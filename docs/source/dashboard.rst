Dashboard
=========

``tools/dashboard`` is a web dashboard for AIUQ experiments run with Autosubmit. It is
made of two apps, switched in the header:

* **Autosubmit Monitor** is read-only. It reads Autosubmit's job-list pickles,
  databases (opened read-only), YAML configuration and logs, and queries ``squeue``
  and ``nvidia-smi`` on the HPC host.
* **AIUQ Launcher** creates experiments, starts and stops their runs and deletes
  them, always through Autosubmit commands (see `Launcher`_). It is the only part
  that writes.

The dashboard runs on the Autosubmit host as a ``systemd --user`` service and listens
on a private Unix socket, ``~/.aiuq-dashboard/dash.sock`` (folder 0700, socket 0600),
so only your user can reach it.

Open it
-------

From your laptop, forward a local port to the socket on the Autosubmit host (the
socket path must be absolute) and browse to http://localhost:8765:

.. code-block:: bash

   ssh -N -L 8765:/home/<user>/.aiuq-dashboard/dash.sock <autosubmit-host>

The selected experiment is part of the URL (``?exp=<expid>``), so links can be shared.

In the Monitor, the experiments panel on the left groups experiments by state and has a
filter (id, model, initial conditions, start date, description). An experiment page has
three tabs under the header, **Live**, **Run review** and **Data**; clicking a job
anywhere opens its attempts and logs in a panel on the right. Keyboard: ``/`` filter,
``J`` / ``K`` next / previous experiment, ``1``–``4`` tabs, ``R`` refresh, ``[`` hide
the panel, ``Esc`` close the job details, ``?`` guide.

What it shows
-------------

.. list-table::
   :header-rows: 1
   :widths: 30 45 25

   * - Panel
     - Source
     - Kind
   * - Experiments, active/stopped badge, setup card
     - ``conf/main.yml``, ``conf/minimal.yml``, ``autosubmit.db``, live ``autosubmit run`` process
     - measured / config
   * - Job counts and status grid (date × section/member/chunk)
     - ``pkl/job_list_<expid>.pkl``, read with Autosubmit's own Python
     - measured
   * - Timeline (Gantt) and durations
     - ``<job>_STAT_<n>`` files on the HPC host, falling back to the job-data database
     - measured
   * - Time to finish
     - jobs left × median duration ÷ observed parallelism, per section
     - estimate
   * - Initial conditions
     - key lines of the ``PREPARE_ICS`` output (requests, MARS cost, errors)
     - parsed logs
   * - SLURM and GPU
     - ``squeue``, ``sinfo``, ``nvidia-smi`` on the HPC host; GPU history kept 7 days
     - snapshot
   * - Running and failed jobs
     - tail of stdout/stderr; stderr of failed jobs from the last ``Traceback``
     - measured
   * - Outputs: map, point time series, area average
     - ``outputs/<var>/<member>/*.nc``, read on the HPC host; for archived experiments from the output
       store: once ``~/autosubmit/<expid>/OUTPUT_STORE.json`` says the ARCHIVE job is done, the whole experiment
       (logs and outputs) is read from ``<store>/<expid>_<time>/``. While it says ``partial`` the STORE jobs have
       already moved the outputs of some start dates: only the dates still on the HPC are shown until the end
     - measured
   * - HPC performance
     - waiting, queued and running time per step, parallelism, failed attempts
     - measured; findings are heuristics

How data is collected
---------------------

A single background thread refreshes the data every 45 s by default
(``AIUQ_REFRESH``). Local files are re-read only when they change, and the HPC host is
reached with **one** ssh call per cycle through a persistent ControlMaster, streaming a
standard-library probe over stdin, so nothing is installed on the HPC host. Idle
experiments are refreshed every 600 s (``AIUQ_SLOW_REFRESH``). HTTP requests never wait
on ssh, except map previews, which are cached.

Launcher
--------

The Launcher has four views: **New experiment**, **Launch & stop**, **Delete** and
**Activity**. Launch & stop and Delete list the experiments grouped by state, with a text
filter and a chip for each state; Activity lists the actions of the dashboard since it
started, each with its steps and the output of its commands. New experiment is a five-step
form (start from a blank form or from an existing experiment, model and checkpoint, initial
conditions and run type, members and start dates, outputs) that is kept in the browser
across reloads and builds ``conf/main.yml`` from the selected Git branch: models and
initial conditions with a job configuration for the platform, model cards and the
AIUQ-st standard. The checkpoints offered are those of the support matrix
(``docs/support-matrix.yml``), checked on the HPC: one missing there cannot be chosen.
Each checkpoint is shown with the name and one-line description of the matrix; the chosen one
also with its developer, release, training data, grid, licence and paper, its name linked to
the checkpoint's page. The Monitor shows the same name, link and facts on an experiment's page
(read from the matrix of ``main``).
The matrix is shown next to each choice; initial conditions marked as not implemented
for the chosen checkpoint cannot be selected (work in progress gives a warning). A summary
next to the form shows the number of simulations, the estimated time and output size, and
what is still to fix: each message leads to the field it is about.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Action
     - What runs on the Autosubmit host
   * - Create
     - ``autosubmit expid``, writes ``<expid>/conf/main.yml`` (never overwrites), ``autosubmit create``. Nothing is submitted.
   * - Launch / resume
     - ``autosubmit run <expid>`` in its own ``systemd-run --user`` unit, so restarting the dashboard does not stop it.
   * - Stop
     - ``autosubmit stop`` (optionally cancelling queued and running jobs).
   * - Delete
     - Refused while the experiment runs or has jobs in the queue. After the expid is typed in:
       ``autosubmit delete`` and removal of the experiment's working folder on the HPC, which must be
       ``<scratch root>/<project>/<user>/<expid>``, owned by you, with no symlinks.

Every action needs a confirmation in the page and is appended to
``~/.local/share/aiuq-dashboard/launcher.log``. Write requests must carry the
``X-AIUQ-Launcher: 1`` header and come from ``localhost``.

Install and manage
------------------

On the Autosubmit host, from a copy of ``tools/dashboard`` (for example ``rsync``-ed to
``~/aiuq-dashboard``):

.. code-block:: bash

   bash deploy/install.sh                        # create/update env, install and start the service
   systemctl --user status aiuq-dashboard        # state
   systemctl --user restart aiuq-dashboard       # after updating the code
   journalctl --user -u aiuq-dashboard -f        # logs
   curl -s --unix-socket ~/.aiuq-dashboard/dash.sock http://localhost/api/health   # 200 when fresh

``install.sh`` creates the conda environment ``aiuq-dash`` (Python, FastAPI, Uvicorn,
PyYAML), downloads the front-end libraries, installs the systemd unit, enables linger
and restarts the service.

Settings go in ``~/.config/aiuq-dashboard.env``, created from
``deploy/aiuq-dashboard.env`` at the first install. The settings that describe your
site have no default; ``install.sh`` lists those still empty, and the dashboard names
the missing one instead of guessing. Restart the service after editing the file.

.. list-table:: Site settings
   :header-rows: 1
   :widths: 32 68

   * - Setting
     - Meaning
   * - ``AIUQ_REMOTE_HOST``
     - HPC login node where jobs run (the ``HOST`` of the platform in
       ``conf/platforms.yml``), reached by key-based ssh.
   * - ``AIUQ_REMOTE_USER``
     - Your user on the HPC. Default: your user on the Autosubmit host. The Launcher
       writes it to ``PLATFORM.USER_CODE``.
   * - ``AIUQ_REMOTE_BASE``
     - Where experiments live on the HPC: ``<SCRATCH_DIR>/<PROJECT>/<USER>`` of the platform.
   * - ``AIUQ_LAUNCH_PLATFORM``
     - Launcher: the platform new experiments use (``autosubmit expid -H``).
   * - ``AIUQ_SUPPORT_FOLDER``
     - Launcher: the AIUQ support folder on the HPC (``PATHS.SUPPORT_FOLDER``).
   * - ``AIUQ_REMOTE_DELETE_ROOTS``
     - Launcher: HPC folders may only be deleted below these roots (``:``-separated).

Maps and time series of the outputs run a small script on the HPC that needs a Python with
netCDF4 and numpy. The dashboard finds one (``python3`` of the login shell, then
``/usr/bin/python3*`` and ``/usr/local/bin/python3*``) and remembers it; set
``AIUQ_REMOTE_PYTHON`` to a full path to choose it yourself.

Limits
------

* Only experiments whose jobs run on the configured remote host are probed remotely.
* GPU figures cover the whole node; other users' processes cannot be attributed to a job.
* The time-to-finish estimate ignores failed jobs and anything blocked behind them.

See ``tools/dashboard/README.md`` for the full list of panels, the settings, the API and the code layout.
