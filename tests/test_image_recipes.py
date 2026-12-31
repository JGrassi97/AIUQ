"""
The container recipes cover the scripts that run in them: every third-party package imported by the
scripts and by the AIUQst_lib modules they reach (also inside functions) is pinned in the recipe and
imported in its %post, so that an incomplete image does not build.
"""
import ast
import os
import re
import sys

import pytest

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RUNSCRIPTS = os.path.join(REPO, "runscripts")
LIBRARY = "AIUQst_lib"

RECIPES = {
    "image_era": ["download_era5.py", "build_climatology.py", "build_wave_climatology.py"],
    "image_neuralgcm": ["sim_neuralgcm.py"],
}
# Packages used without an import statement: xarray needs zarr for open_zarr/to_zarr and dask for
# chunk() and open_mfdataset; the GPU plugin of JAX.
IMPLICIT = {
    "image_era": {"dask", "zarr"},
    "image_neuralgcm": {"dask", "zarr", "scipy", "jax"},
}
PYPI_NAMES = {"yaml": "pyyaml"}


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
    """Top-level third-party packages of a script, following the AIUQst_lib modules it imports."""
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


def test_neuralgcm_has_jax_for_the_gpu():
    _, post = read_recipe("image_neuralgcm")
    assert '"jax[cuda12]==' in post
