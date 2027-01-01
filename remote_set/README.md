# Install AIUQ on a new machine

This guide goes from nothing to a first short forecast: NeuralGCM from ERA5, one member, three days. Follow the steps
in order. Other models and sources of initial conditions (ICs) are [at the end](#other-models-and-initial-conditions).

> **Not verified yet (31 December 2026).** The image recipes in this folder have not been built, and no forecast has been
> run on an HPC with images built from them. The steps that need no HPC were run: Autosubmit 4.1.17 up to
> `autosubmit inspect`, the site template, and `support_folder.py` without images. If a step fails, please
> [open an issue](https://github.com/JGrassi97/AIUQ/issues).

Two machines are involved. They can be the same one.

| Name in this guide | What it does |
|---|---|
| **Autosubmit host** | Runs Autosubmit, which sends the jobs and follows them. It must stay on during an experiment |
| **HPC** | Runs the jobs. It holds the support folder (models, images, data) and the experiment folders |

Replace what is written as `<...>`. `a000` stands for the id of your experiment.

1. [What you need](#1-what-you-need)
2. [Autosubmit](#2-autosubmit)
3. [ssh access](#3-ssh-access)
4. [Platform](#4-platform)
5. [Credentials](#5-credentials)
6. [Support folder](#6-support-folder)
7. [First experiment](#7-first-experiment)
8. [Did it work?](#8-did-it-work)
9. [Dashboard (optional)](#9-dashboard-optional)
10. [Common problems](#10-common-problems)

## 1. What you need

**Autosubmit host**

- Linux with Python 3.10, 3.11 or 3.12, `git`, `rsync`, `graphviz`, `sqlite3` and `subversion`
  ([Autosubmit requirements](https://autosubmit.readthedocs.io/en/master/installation/index.html)).
- Internet access to GitHub, and ssh access to the HPC.

**HPC**

- Slurm, and a partition with NVIDIA GPUs. The NeuralGCM image needs driver 525 or newer.
- `apptainer` or `singularity`, on the login and compute nodes, with permission to build images.
- Python 3.8 or newer and `git` on the login node.
- One file system that the login and compute nodes share.
- For AIFS only: [CDO](https://code.mpimet.mpg.de/projects/cdo) on the compute nodes.
- Internet access (HTTPS) on the login node:

  | For | Hosts |
  |---|---|
  | Models and ICs | `storage.googleapis.com`; `huggingface.co` and its download hosts for AIFS and Aurora |
  | Images | Docker Hub, `pypi.org`, `files.pythonhosted.org`, Debian mirrors; also `github.com` for AIFS 2.x, Aurora and WeatherNext |

**Disk space on the HPC**

| What | Size | Origin |
|---|---|---|
| NeuralGCM checkpoint of this guide | 58 MB | published size, in [`support_files.json`](support_files.json) |
| All the checkpoints and Aurora files | 28.3 GB | the same, printed by `setup --all --dry-run` |
| Images, experiment folders | not measured yet | |

Check the HPC from its login node:

```bash
python3 --version
sbatch --version
command -v apptainer singularity          # one is enough; if none, load its module first
curl -sI https://storage.googleapis.com | head -1      # any HTTP answer is fine
```

## 2. Autosubmit

On the Autosubmit host, install Autosubmit in its own environment. 4.1.17 is the version AIUQ was checked with.

```bash
python3 -m venv ~/autosubmit-env          # Python 3.10, 3.11 or 3.12
source ~/autosubmit-env/bin/activate      # again in every new terminal
pip install "autosubmit==4.1.17.3"
autosubmit -v
```

The first time only, create its settings (`~/.autosubmitrc`) and its database. The experiments go in `~/autosubmit`:

```bash
autosubmit configure
autosubmit install
```

If Autosubmit is already installed and configured, skip this step.

## 3. ssh access

Autosubmit logs in to the HPC with your key, and nobody is there to type a password or a second factor. On the
Autosubmit host:

```bash
ssh-keygen -t rsa -b 4096 -m PEM          # only if you have no key; Autosubmit advises this format
ssh-copy-id <hpc-user>@<hpc-host>
```

Then test it. The command must print the name of the HPC without asking anything:

```bash
ssh -o BatchMode=yes <hpc-user>@<hpc-host> hostname
```

- Use the exact `HOST` of the platform (step 4), and log in once to **every** `HOST` that it uses, to accept their keys.
- If your key has a passphrase, load it first: `eval "$(ssh-agent -s)"; ssh-add`.

## 4. Platform

A platform tells Autosubmit how to reach the HPC and which resources to ask for.

### 4a. Existing platform

| HPC | `--HPC` | `PLATFORM.NAME` |
|---|---|---|
| MareNostrum 5 | `MareNostrum5ACC` | `MARENOSTRUM5` |
| FELIPE | `FELIPE` | `FELIPE` |

- **MareNostrum 5:** the project and the queue in [`conf/platforms.yml`](../conf/platforms.yml) are those AIUQ was
  developed with. Put yours in the experiment's `main.yml` (step 7). No fork is needed:

  ```yaml
  PLATFORMS:
    MARENOSTRUM5ACC: {PROJECT: <project>, QUEUE: <qos>}
    MARENOSTRUM5-LOGIN: {PROJECT: <project>}
    MARENOSTRUM5-LOGIN-NOOVERLAP-2: {PROJECT: <project>}
  ```

  AIFS also uses `MARENOSTRUM5-LOGIN-ACC`: add the same line for it.
- **FELIPE:** at the end the outputs move to the Autosubmit host, in `/data/users/<hpc-user>/AIUQ-outputs`. To choose
  another folder, or to leave them on the HPC, see
  [Output store](https://aiuq.readthedocs.io/en/latest/configuration.html#output-store).

Go to step 5.

### 4b. New platform

Autosubmit downloads the configuration from GitHub, so a new HPC needs your own copy of the repository.

1. Fork [the repository](https://github.com/JGrassi97/AIUQ/fork) on GitHub, then clone the fork on any machine:

   ```bash
   git clone https://github.com/<github-user>/AIUQ.git
   cd AIUQ
   ```

2. Copy [`conf/site-template/`](../conf/site-template) with the name of your HPC. Use capital letters, digits and `_`:

   ```bash
   NAME=MYHPC
   cp -r conf/site-template/jobs conf/jobs/$NAME
   grep -rl MYSITE conf/jobs/$NAME | xargs sed -i.bak "s/MYSITE/$NAME/g"
   find conf/jobs/$NAME -name '*.bak' -delete
   { echo; sed "1,/^PLATFORMS:/d; s/MYSITE/$NAME/g" conf/site-template/platforms.yml; } >> conf/platforms.yml
   ```

3. At the end of `conf/platforms.yml`, replace every value marked `CHANGE`. There are three platforms:

   | Platform | Jobs |
   |---|---|
   | `MYHPC` | On the login node, without Slurm: those that need the internet |
   | `MYHPC-GPU` | The simulations |
   | `MYHPC-CPU` | The other AIFS jobs |

   `SCRATCH_DIR` and `PROJECT` must be the same in all three. Leave `USER` as it is.
4. In `conf/jobs/MYHPC/site.yml`, write the modules that provide `apptainer` or `singularity` (`MODULES`) and `cdo`
   (`MODULES_CDO`, AIFS only). Leave `""` if no module is needed.
5. In `conf/jobs/MYHPC/models/neuralgcm/neuralgcm.yml`, adapt how your HPC asks for a GPU (`CUSTOM_DIRECTIVES`), and
   `MEMORY`, `THREADS` and `WALLCLOCK`. To ask for CPUs use `THREADS`: with `NODES: 1`, Autosubmit 4.1.17 does not
   write `PROCESSORS` in the Slurm header.
6. Save your changes in the fork:

   ```bash
   git add conf
   git commit -m "Add platform $NAME"
   git push
   ```

From now on use the address of your fork where the guide says `<repository>`. All the settings are in
[Running AIUQ at a new site](https://aiuq.readthedocs.io/en/latest/configuration.html#running-aiuq-at-a-new-site).

## 5. Credentials

**The example needs none:** ERA5 is read from a public archive on Google Cloud.

| ICs (`MODEL.ICS`) | Source | Credentials, in your home folder on the HPC |
|---|---|---|
| `era5` | [ARCO ERA5](https://github.com/google-research/arco-era5), Google Cloud | None. Only AIFS ENS 2.0 uses a CDS key, `~/.cdsapirc` ([how to get it](https://cds.climate.copernicus.eu/how-to-api)), for the wave spectra. Without it they are approximated |
| `eerie` | ECMWF MARS | ECMWF Web API key, `~/.ecmwfapirc` ([how to get it](https://www.ecmwf.int/en/computing/software/ecmwf-web-api)) |
| `ecmwf-an` | [ECMWF Open Data](https://www.ecmwf.int/en/forecasts/datasets/open-data) | None |
| `ec-earth3` | [ESGF](https://esgf.llnl.gov/), over OPeNDAP | None |
| `eerie-fesom` | [DKRZ km-scale cloud](https://easy.gems.dkrz.de/simulations/EERIE/eerie_data-access_online.html) | None |

Make a key readable only by you (`chmod 600 ~/.cdsapirc`). Never put it in `main.yml` or in the repository.

## 6. Support folder

The support folder holds the checkpoints, the container images and the constant fields. One command creates it. Work on
the **login node of the HPC**; `<SUPPORT_FOLDER>` is a full path on the shared file system.

```bash
git clone <repository> AIUQ               # https://github.com/JGrassi97/AIUQ.git, or your fork
cd AIUQ
module load <container-module>            # only if a module provides apptainer or singularity
```

**Dry run.** It shows what will be installed and changes nothing:

```bash
python3 remote_set/support_folder.py setup <SUPPORT_FOLDER> --checkpoint deterministic_2_8_deg.pkl --ics era5 --dry-run
```

You should see four files: a checkpoint to `download`, two images to `build`, and `AIUQ-static.nc` to `make`. There must be
no `WARNING`.

**Setup.** The images can take an hour or more, so use `tmux` or `screen` if your connection may drop:

```bash
python3 remote_set/support_folder.py setup <SUPPORT_FOLDER> --checkpoint deterministic_2_8_deg.pkl --ics era5
```

If it stops, run it again: it keeps what is complete and resumes the downloads.

**Check.** It only reads:

```bash
python3 remote_set/support_folder.py check <SUPPORT_FOLDER> --checkpoint deterministic_2_8_deg.pkl --ics era5
```

Go on when it ends with `Everything needed is there (4 files).`

The other options are in `python3 remote_set/support_folder.py setup --help` and in the
[quickstart](https://aiuq.readthedocs.io/en/latest/quickstart.html#support-folder).

## 7. First experiment

On the Autosubmit host, with the environment of step 2 active.

**Create it.** Take `--HPC` from step 4 (`MYHPC` for a new platform):

```bash
cd ~/autosubmit
autosubmit expid \
  --description "AIUQ first forecast" \
  --HPC <HPC> \
  --minimal_configuration \
  --git_as_conf conf/bootstrap/ \
  --git_repo <repository> \
  --git_branch main
```

It prints the id of the experiment, for example `a000`. The warning `YAML file not found: .../conf/bootstrap` is normal
here: the code is downloaded in a later step.

**Configure it.** Write this file as `~/autosubmit/a000/conf/main.yml`, and change the last three values:

```yaml
MODEL:
  NAME: neuralgcm
  CHECKPOINT_NAME: deterministic_2_8_deg.pkl
  ICS: era5

EXPERIMENT:
  RUN_TYPE: hindcast
  MEMBERS: "1"
  DATELIST: 20100101
  CHUNKSIZEUNIT: day
  CHUNKSIZE: 2
  NUMCHUNKS: 1
  CALENDAR: standard
  OUT_VARS: [t, z]
  OUT_FREQ: original
  OUT_RES: "1"
  OUT_LEVS: [850, 500]
  FORCING_VERSION: ESA-CCI-v3.0      # used by AMIP runs only

PATHS:
  SIF_FOLDER: "%PATHS.SUPPORT_FOLDER%/sif"
  SUPPORT_FOLDER: <SUPPORT_FOLDER>   # the folder of step 6

PLATFORM:
  NAME: <PLATFORM.NAME>              # from step 4, or MYHPC
  USER_CODE: <hpc-user>
```

On MareNostrum 5, add the `PLATFORMS` block of step 4a. Every setting is explained in
[Experiment configuration](https://aiuq.readthedocs.io/en/latest/configuration.html).

**Build the workflow and look at it.** Nothing is submitted yet:

```bash
autosubmit create a000
autosubmit inspect a000
grep SBATCH ~/autosubmit/a000/tmp/a000_20100101_1_1_SIM.cmd
```

`create` must end with `Job list created successfully`. In the `#SBATCH` lines, check the account (`-A`), the partition or
the QOS, the GPU request and the paths.

**Run it.** This submits the jobs:

```bash
nohup autosubmit run a000 > a000_run.out 2>&1 &
```

The jobs run in this order:

| Job | Where | What it does |
|---|---|---|
| `SYNCHRONIZE` | Autosubmit host | Copies the code to the HPC |
| `PREPARE_ICS` | Login node | Downloads the initial conditions |
| `SIM` | GPU node | Runs the model and writes the outputs |
| `CLEAN` | Login node | Removes the initial conditions. FELIPE has `STORE` and `ARCHIVE` instead, which move the outputs to the Autosubmit host |

## 8. Did it work?

Follow the run on the Autosubmit host:

```bash
tail -f ~/autosubmit/a000_run.out                       # Ctrl+C stops tail, not the run
autosubmit monitor a000 -o txt --hide                   # writes the state of every job
cat ~/autosubmit/a000/status/a000_*.txt
```

At the end every job is `COMPLETED`. The experiment folder on the HPC is `<SCRATCH_DIR>/<PROJECT>/<hpc-user>/a000`, with the
values of the platform. It holds two output files (on FELIPE, look in the output store of step 4a):

```text
outputs/t/1/out-2010-01-01-2010-01-03-1-t.nc
outputs/z/1/out-2010-01-01-2010-01-03-1-z.nc
```

Each has 12 times (every 6 hours, 1 to 3 January), 2 levels and a 1° grid. `CHUNKSIZE: 2` gives three days because the
end date is included. Look inside with `ncdump -h <file>`, or in Python with
`xarray.open_dataset("<file>")`. The format is described in
[Output format](https://aiuq.readthedocs.io/en/latest/outputs.html).

If a job is `FAILED`, read its log:

| Jobs | Logs |
|---|---|
| On the HPC | `LOG_a000/<job>.cmd.err.0` and `.out.0`, in the experiment folder |
| `SYNCHRONIZE`, `STORE`, `ARCHIVE` | `~/autosubmit/a000/tmp/LOG_a000/` on the Autosubmit host |

Fix the cause, then run the failed jobs again:

```bash
autosubmit setstatus a000 -fs FAILED -t WAITING -s
nohup autosubmit run a000 > a000_run.out 2>&1 &
```

To stop a run and its jobs: `autosubmit stop -c a000`.

## 9. Dashboard (optional)

A web page to follow the experiments and to create new ones. It runs on the Autosubmit host and needs conda and
`systemd`. From a clone of the repository:

```bash
CONDA_SH=<conda-folder>/etc/profile.d/conda.sh bash tools/dashboard/deploy/install.sh
```

Then fill in `~/.config/aiuq-dashboard.env`. With the Autosubmit of step 2, also set
`AIUQ_AS_PYTHON=<home>/autosubmit-env/bin/python` there, as a full path. Restart the service:

```bash
systemctl --user restart aiuq-dashboard
```

The settings, and how to open the page from your laptop, are in the
[dashboard README](../tools/dashboard/README.md).

## 10. Common problems

| Problem | What to do |
|---|---|
| `setup` warns that neither `apptainer` nor `singularity` is in PATH | Load the module that provides it, and run `setup` again |
| An image build fails for lack of space | Set `APPTAINER_TMPDIR` and `APPTAINER_CACHEDIR` (`SINGULARITY_...` for `singularity`) to a large folder ([Apptainer](https://apptainer.org/docs/user/main/build_env.html)) |
| Building images is not allowed, or the login node has no internet | Run `setup` on another Linux machine with the same processor type, and copy the folder to the HPC. `PREPARE_ICS` still needs a node with internet |
| `check` says `INVALID` | Run the same `setup` with `--replace` |
| Autosubmit cannot connect | Repeat the test of step 3 with the `HOST` and the user of the platform |
| `inspect` writes the script of `SYNCHRONIZE` only | `PLATFORM.NAME` must be the name of a folder in `conf/jobs/`, and your changes must be pushed to the fork |
| You changed the fork after creating the experiment | `autosubmit refresh a000`, then `autosubmit create a000`. If the experiment has already run, set `SYNCHRONIZE` to run again: `autosubmit setstatus a000 -ft SYNCHRONIZE -t WAITING -s` |
| `could not load the modules`, or `neither 'singularity' nor 'apptainer' found` in a log | Correct `SITE.MODULES` in `conf/jobs/<PLATFORM.NAME>/site.yml` |
| A file of the support folder is there, but the job does not find it | The container sees only the support folder and the experiment folder. Use real files, not links to other folders |
| `PREPARE_ICS` is killed on the login node | The site limits long processes there. If compute nodes have internet, move the job to `MYHPC-CPU` in `conf/jobs/MYHPC/ics/era5/era5.yml`, and raise `MAX_WALLCLOCK` of that platform |
| `SIM` stops with `oom-kill` or `DUE TO TIME LIMIT` | Raise `MEMORY` or `WALLCLOCK` in `conf/jobs/<PLATFORM.NAME>/models/` |

## Other models and initial conditions

Repeat step 6 with the new `--checkpoint` and `--ics`, then change `MODEL` in `main.yml`. Not every pair is supported:
see [Models and support](https://aiuq.readthedocs.io/en/latest/models.html).

| `MODEL.NAME` | `CHECKPOINT_NAME` | Image | Download | Also needed |
|---|---|---|---|---|
| `neuralgcm` | six, `*.pkl` | `image_neuralgcm.sif` | 45–127 MB each | For AMIP runs, the forcings |
| `aifs` | `aifs-single-mse-1.1.ckpt` | `image_anemoi.sif` | 1.0 GB | `aifs_grid.txt`, CDO |
| `aifs` | `aifs-ens-crps-1.0.ckpt` | `image_anemoi.sif` | 0.9 GB | `aifs_grid.txt`, CDO |
| `aifs` | `aifs-ens-crps-2.0.ckpt` | `image_anemoi-2.sif` | 2.6 GB | `aifs_grid.txt`, CDO; ocean waves (below) |
| `ms-aurora` | `aurora-0.25-pretrained.ckpt`, `aurora-0.25-finetuned.ckpt` | `image_aurora.sif` | 5.0 GB each | `aurora-0.25-static.pickle` |
| `ms-aurora` | `aurora-0.25-v1.5.ckpt`, `aurora-0.25-v1.5-ensemble.ckpt` | `image_aurora.sif` | 5.0 GB each | `aurora-0.25-v1.5-static.pickle` |
| `weathernext` | `WeatherNext2_2025` | `image_weathernext.sif` | 2.9 GB | A GPU with 80 GB: 46 GB are not enough |
| `weathernext` | `WeatherNextCyclones_Mini_2024` | `image_weathernext.sif` | 0.2 GB | |

| `MODEL.ICS` | Image | Files | Credentials |
|---|---|---|---|
| `era5` | `image_era.sif` | `AIUQ-static.nc` | CDS key for AIFS ENS 2.0 (optional) |
| `eerie` | `image_eerie.sif` | `AIUQ-static.nc`, `AIUQ-climatology.nc`; for AIFS ENS 2.0 also `AIUQ-wave-climatology.zarr` | ECMWF Web API key |
| `ecmwf-an`, `ec-earth3` | `image_eerie.sif` | `AIUQ-static.nc`, `AIUQ-climatology.nc` | None |
| `eerie-fesom` | `image_eerie.sif` | `AIUQ-static.nc`, `AIUQ-climatology.nc`; for AIFS ENS 2.0 also `AIUQ-wave-climatology.zarr` | None |

`setup` installs these files, except three that have no public source yet. If you have access to another support folder,
`setup --from <FOLDER>` copies them. Otherwise:

- **`AIUQ-climatology.nc`** and **`AIUQ-wave-climatology.zarr`**: build them once with long jobs. Both builds need
  `image_era.sif` (`--ics era5`). Commands, sizes and times are in
  [ERA5 climatology](https://aiuq.readthedocs.io/en/latest/configuration.html#era5-climatology-of-the-100-m-wind-and-cloud-water)
  and [Ocean waves](https://aiuq.readthedocs.io/en/latest/configuration.html#ocean-waves-for-eerie).
- **AMIP forcings** (`--forcing`): there are no preparation steps yet
  ([issue #60](https://github.com/JGrassi97/AIUQ/issues/60)).
