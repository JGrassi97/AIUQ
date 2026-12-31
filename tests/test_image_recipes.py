"""
The container recipes cover the scripts that run in them: every third-party package imported by the
scripts and by the AIUQst_lib modules they reach (also inside functions) is pinned in the recipe and
imported in its %post, so that an incomplete image does not build.
"""
import ast
import glob
import json
import os
import re
import sys

import pytest

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RUNSCRIPTS = os.path.join(REPO, "runscripts")
LIBRARY = "AIUQst_lib"

RECIPES = {
    "image_era": ["download_era5.py", "build_climatology.py", "build_wave_climatology.py", "build_static.py"],
    "image_neuralgcm": ["sim_neuralgcm.py"],
    "image_eerie": ["download_eerie.py", "download_eerie_fesom.py", "download_ecmwf_an.py", "download_ec_earth3.py",
                    "build_static.py"],
    "image_anemoi": ["warmup_regrid.py", "ics_aifs.py", "sim_aifs.py", "finalize_aifs_output.py"],
}
# Packages used without an import statement: xarray needs zarr for open_zarr/to_zarr and dask for
# chunk() and open_mfdataset, netCDF4 for the OPeNDAP and netCDF files; the GPU plugin of JAX; the AIFS
# checkpoints hold a pickled model, which needs torch, anemoi-models and FlashAttention.
IMPLICIT = {
    "image_era": {"dask", "zarr"},
    "image_neuralgcm": {"dask", "zarr", "scipy", "jax"},
    "image_eerie": {"dask", "zarr", "netCDF4"},
    "image_anemoi": {"dask", "zarr", "scipy", "torch", "flash_attn"},
}
PYPI_NAMES = {"yaml": "pyyaml", "ecmwfapi": "ecmwf-api-client", "earthkit": "earthkit-regrid",
              "anemoi": "anemoi-inference", "flash_attn": "flash-attn"}


def imported_modules(path):
    """Absolute module names imported anywhere in a file, with the names taken from packages."""
    with open(path) as handle:
        tree = ast.parse(handle.read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"relative import in {path}: not followed by this test"
            yield node.module
            yield from (f"{node.module}.{alias.name}" for alias in node.names)


def third_party(script):
    """Top-level third-party packages of a script, following the AIUQst_lib modules and the other
    scripts it imports."""
    found, seen, queue = set(), set(), [os.path.join(RUNSCRIPTS, script)]
    while queue:
        path = queue.pop()
        if path in seen:
            continue
        seen.add(path)
        for module in imported_modules(path):
            top = module.split(".")[0]
            if top == LIBRARY:
                source = os.path.join(RUNSCRIPTS, *module.split(".")) + ".py"
                if os.path.exists(source):      # else a name defined in the module
                    queue.append(source)
            elif os.path.exists(os.path.join(RUNSCRIPTS, f"{top}.py")):
                queue.append(os.path.join(RUNSCRIPTS, f"{top}.py"))
            elif top not in sys.stdlib_module_names:
                found.add(top)
    return found


def read_recipe(name):
    with open(os.path.join(REPO, "remote_set", f"{name}.def")) as handle:
        text = handle.read()
    post = re.search(r"^%post\n(.*?)^%", text, re.M | re.S).group(1)
    return text, re.sub(r"^\s*#.*$", "", post, flags=re.M)


def requirements(post):
    """{package: pin or None} of the quoted requirements of the pip install commands."""
    commands = re.findall(r"pip install (.*?)(?<!\\)\n", post, re.S)
    specs = [spec for command in commands for spec in re.findall(r'"([^"]+)"', command)]
    pins = {}
    for spec in specs:
        name, _, version = spec.partition("==")
        pins[re.sub(r"\[.*\]", "", name).lower().replace("_", "-")] = version or None
    return pins


def smoke_imports(post):
    """Top-level packages imported by the python -c check of %post."""
    code = re.search(r'\$PY -c "(.*?)"', post, re.S).group(1).replace("\\\n", "")
    return {name.split(".")[0]
            for node in ast.walk(ast.parse(code))
            for name in ([alias.name for alias in node.names] if isinstance(node, ast.Import) else
                         [node.module] if isinstance(node, ast.ImportFrom) else [])}


def test_imports_are_followed():
    era = set().union(*(third_party(script) for script in RECIPES["image_era"]))
    # requests, eccodes, scipy: inside functions of AIUQst_lib; numcodecs, dask: of the script itself
    assert {"numpy", "xarray", "gcsfs", "netCDF4", "yaml", "requests", "eccodes", "scipy", "numcodecs", "dask"} <= era
    assert {"neuralgcm", "dinosaur", "netCDF4", "yaml"} <= third_party("sim_neuralgcm.py")
    eerie = set().union(*(third_party(script) for script in RECIPES["image_eerie"]))
    # eccodes, requests, scipy: inside functions
    assert {"cfgrib", "ecmwfapi", "eccodes", "requests", "numcodecs", "scipy"} <= eerie
    # postprocess_aifs is another script, not a package
    assert third_party("sim_aifs.py") == {"anemoi", "earthkit", "netCDF4", "numpy", "xarray", "yaml"}


@pytest.mark.parametrize("name", RECIPES)
def test_recipe_covers_the_scripts(name):
    needed = set().union(*(third_party(script) for script in RECIPES[name])) | IMPLICIT[name]
    _, post = read_recipe(name)
    pins = requirements(post)
    missing = {package for package in needed if not pins.get(PYPI_NAMES.get(package, package).lower())}
    assert not missing, f"not installed with a pinned version in {name}.def: {sorted(missing)}"
    assert not needed - smoke_imports(post), f"not imported in %post of {name}.def"


@pytest.mark.parametrize("name", RECIPES)
def test_recipe_is_pinned_and_says_how_to_build(name):
    text, post = read_recipe(name)
    assert re.search(r"^From: \S+:\d+\.\d+\.\d+\S*$", text, re.M), "base image without a full version"
    assert f"apptainer build {name}.sif {name}.def" in text
    unpinned = [package for package, version in requirements(post).items() if not version]
    assert not unpinned, f"without a version: {unpinned}"


def test_static_script_is_checked_in_all_its_images():
    """support_files.json lets setup run build_static.py in these images."""
    with open(os.path.join(REPO, "remote_set", "support_files.json")) as handle:
        entries = [entry for entry in json.load(handle)["files"] if "images" in entry]
    assert entries
    for entry in entries:
        for image in entry["images"]:
            assert os.path.basename(entry["script"]) in RECIPES[os.path.basename(image)[:-len(".sif")]]


def test_neuralgcm_has_jax_for_the_gpu():
    _, post = read_recipe("image_neuralgcm")
    assert '"jax[cuda12]==' in post


def test_anemoi_1_has_the_versions_of_the_1x_checkpoints():
    text, post = read_recipe("image_anemoi")
    pins = requirements(post)
    assert pins["anemoi-inference"] == pins["anemoi-models"] == "0.6.0"
    # pip must keep the torch of the base image
    assert re.search(r"^From: pytorch/pytorch:([\d.]+)-", text, re.M).group(1) == pins["torch"] == "2.5.0"


def test_git_installs_are_pinned():
    """Packages from a git repository are at a full commit or a version tag, never at a branch."""
    found = 0
    for path in glob.glob(os.path.join(REPO, "remote_set", "*.def")):
        _, post = read_recipe(os.path.basename(path)[:-len(".def")])
        for url in re.findall(r"git\+https://[^\s\"']+", post):
            found += 1
            assert re.search(r"\.git@([0-9a-f]{40}|v\d+\.\d+\.\d+)$", url), f"{os.path.basename(path)}: {url}"
    assert found


def test_aurora_checks_the_classes_of_the_simulation():
    _, post = read_recipe("image_aurora")
    checked = re.search(r"from aurora import (.*?);", post).group(1).split(", ")
    with open(os.path.join(RUNSCRIPTS, "sim_ms-aurora.py")) as handle:
        used = {alias.name for node in ast.walk(ast.parse(handle.read()))
                if isinstance(node, ast.ImportFrom) and node.module == "aurora" for alias in node.names}
    assert {"AuroraV1p5", "AuroraV1p5Ensemble"} <= used <= set(checked)
