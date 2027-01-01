"""remote_set/support_folder.py: setup and check of the support folder, on a temporary folder and a local server."""
import copy
import hashlib
import http.server
import importlib.util
import re
import threading
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
GRID = "aifs_grid.txt"
MODEL = "models/neuralgcm/stochastic_1_4_deg.pkl"
STATIC = "static/AIUQ-static.nc"
CONTENT = bytes(range(256)) * 400
CHOICE = ["--checkpoint", "stochastic_1_4_deg.pkl", "--ics", "era5"]


@pytest.fixture
def tool(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("support_folder", ROOT / "remote_set" / "support_folder.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "RETRY_WAIT", 0)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("no_proxy", "*")
    for name in ("ECMWF_API_KEY", "ECMWF_API_URL", "ECMWF_API_EMAIL", "ECMWF_API_RC_FILE", "CDSAPI_KEY", "CDSAPI_RC"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(module, "container_command", lambda: None)
    return module


@pytest.fixture
def server(tool, monkeypatch):
    """Local web server with one checkpoint; `cut` closes the next connections after that many bytes."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            state.requests.append(self.headers.get("Range"))
            if state.status:
                return self.send_error(state.status)
            start = 0
            if self.headers.get("Range") and state.ranges:
                start = int(re.match(r"bytes=(\d+)-", self.headers["Range"]).group(1))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(state.body) - 1}/{len(state.body)}")
            else:
                self.send_response(200)
            body = state.body[start:]
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[:state.cut.pop(0)] if state.cut else body)

        def log_message(self, *args):
            pass

    class State:
        body, ranges, status, cut, requests = CONTENT, True, None, [], []

    state = State()
    state.cut, state.requests = [], []
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    listing = copy.deepcopy(tool.load_list())
    for entry in listing["files"]:
        if "url" in entry:                              # nothing in these tests may reach the real sources
            entry["url"] = f"http://127.0.0.1:{httpd.server_port}/{entry['path']}"
        if entry["path"] == MODEL:
            entry.update(size=len(CONTENT), md5=hashlib.md5(CONTENT).hexdigest())
    state.listing = listing
    monkeypatch.setattr(tool, "load_list", lambda: listing)
    yield state
    httpd.shutdown()
    httpd.server_close()


def snapshot(folder):
    return {str(p.relative_to(folder)): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
            for p in folder.rglob("*")} if folder.exists() else None


def fill(folder, *paths, content=b"x"):
    for name in paths:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(content)


REST = ["sif/image_era.sif", "sif/image_neuralgcm.sif", STATIC]        # what CHOICE needs besides the checkpoint


# The list ---------------------------------------------------------------------------------------------------

def test_every_checkpoint_of_the_matrix_is_in_the_list(tool):
    listing = tool.load_list()
    matrix = yaml.safe_load((ROOT / "docs" / "support-matrix.yml").read_text(encoding="utf-8"))
    assert {m["label"]: {c["label"] for c in m["checkpoints"]} for m in matrix["models"]} == \
        {model: set(names) for model, names in listing["models"].items()}
    for model in matrix["models"]:
        for ck in model["checkpoints"]:
            path = f"models/{model['label']}/{ck['label']}"
            files = [e for e in listing["files"] if e["path"] == path or e["path"].startswith(path + "/")]
            assert files, f"{path} is not in remote_set/support_files.json"
            for entry in files:
                assert entry["needed_by"] == [{"checkpoints": [ck["label"]]}]
                if entry["path"] == path:               # the matrix links WeatherNext to a web page
                    assert entry["url"] == ck["download_url"]


def test_the_list_is_well_formed(tool):
    listing = tool.load_list()
    names = {"models": set(listing["models"]), "ics": set(listing["ics"]), "forcings": set(listing["forcings"]),
             "checkpoints": {c for v in listing["models"].values() for c in v}}
    assert names["ics"] == {p.name.removesuffix("_card.yml") for p in (ROOT / "conf/cards/ics").glob("*_card.yml")} \
        - {"static", "climatology"}
    paths = [e["path"] for e in listing["files"]]
    assert len(paths) == len(set(paths))
    for entry in listing["files"] + listing["credentials"]:
        assert entry["needed_by"]
        for rule in entry["needed_by"]:
            assert rule and all(values and set(values) <= names[key] for key, values in rule.items())
    for entry in listing["files"]:
        assert sum(key in entry for key in ("url", "recipe", "script", "no_source")) == 1, entry["path"]
        if "script" in entry:
            assert (ROOT / entry["script"]).is_file() and entry["about"]
            for image in entry.get("images", ()):       # planned and built before the file
                assert paths.index(image) < paths.index(entry["path"])
        for bad in entry.get("rejected", ()):
            assert bad["size"] > 0 and re.fullmatch("[0-9a-f]{64}", bad["sha256"]) and bad["why"]
        if "url" in entry:
            assert entry["url"].startswith("https://") and entry["size"] > 0
            algorithm, digest = tool.checksum_of(entry)
            assert re.fullmatch("[0-9a-f]{%d}" % {"md5": 32, "sha256": 64}[algorithm], digest)
        if "long_job" in entry:
            assert (ROOT / entry["long_job"]["script"]).is_file()
    for recipe in (ROOT / "remote_set").glob("*.def"):
        assert recipe.name in {e.get("recipe") for e in listing["files"]}


def test_images_match_the_job_templates(tool):
    """The images of the list are those the jobs open for the same model or IC source."""
    listing = tool.load_list()

    def images(**chosen):
        chosen = {key: set(chosen.get(key, ())) for key in tool.CHOICES}
        return {Path(e["path"]).name for e in listing["files"] if "recipe" in e and tool.matches(e["needed_by"], chosen)}

    for model in ("neuralgcm", "ms-aurora", "weathernext"):
        text = (ROOT / "templates" / f"sim_{model}.sh").read_text()
        assert images(models=[model]) == set(re.findall(r"SIF_FOLDER%/(\S+\.sif)", text))
    card = yaml.safe_load((ROOT / "conf/cards/models/aifs_card.yml").read_text())["checkpoints"]
    for name in listing["models"]["aifs"]:
        assert images(models=["aifs"], checkpoints=[name]) == {card[name].get("image", card["default"]["image"])}
    prepare = (ROOT / "templates" / "prepare_ics.sh").read_text()
    for ics in listing["ics"]:
        block = prepare.split(f'"$IC_SOURCE" = "{ics}"')[1]
        assert images(ics=[ics]) == {re.search(r"SIF_FOLDER%/(\S+\.sif)", block).group(1)}


def test_the_static_file_can_be_made_for_every_ic_source(tool):
    """Each source installs an image in which build_static.py runs; the ICs of every source need the file."""
    listing = tool.load_list()
    entries = {e["path"]: e for e in listing["files"]}
    assert set(entries[STATIC]["needed_by"][0]["ics"]) == set(listing["ics"])
    for ics in listing["ics"]:
        chosen = {**{key: set() for key in tool.CHOICES}, "ics": {ics}}
        assert any(tool.matches(entries[image]["needed_by"], chosen) for image in entries[STATIC]["images"])


def test_only_what_the_choices_need(tool, tmp_path, capsys):
    def needed(*choice):
        tool.main(["check", str(tmp_path / "none"), *choice])
        return set(re.findall(r"^  MISSING   (\S+/\S+|aifs_grid.txt)", capsys.readouterr().out, re.M))

    assert needed(*CHOICE) == {MODEL, *REST}
    assert needed("--checkpoint", "aifs-ens-crps-2.0.ckpt", "--ics", "eerie") == {
        "models/aifs/aifs-ens-crps-2.0.ckpt", "sif/image_anemoi-2.sif", "sif/image_eerie.sif", STATIC, "aifs_grid.txt",
        "climatology/AIUQ-climatology.nc", "climatology/AIUQ-wave-climatology.zarr"}
    assert "climatology/AIUQ-wave-climatology.zarr" not in needed("--model", "ms-aurora", "--ics", "eerie")
    assert len([p for p in needed("--model", "neuralgcm") if p.startswith("models/")]) == 6
    assert needed("--forcing", "AIMIP") == {"amip-forcings/AIMIP"}
    with pytest.raises(SystemExit) as stop:
        tool.main(["check", str(tmp_path)])
    assert stop.value.code == 2


# check and dry run ------------------------------------------------------------------------------------------

def test_check_names_every_missing_file_and_only_reads(tool, server, tmp_path, capsys):
    folder = tmp_path / "support"
    assert tool.main(["check", str(folder), *CHOICE]) == 1
    assert not folder.exists()
    fill(folder, MODEL, content=CONTENT)
    fill(folder, *REST[:2])
    before = snapshot(folder)
    capsys.readouterr()
    assert tool.main(["check", str(folder), *CHOICE]) == 1
    out = capsys.readouterr().out
    assert f"MISSING   {STATIC} (setup makes it with runscripts/build_static.py)" in out and f"1 missing or not valid: {STATIC}" in out
    assert snapshot(folder) == before
    fill(folder, STATIC)
    assert tool.main(["check", str(folder), *CHOICE]) == 0
    assert not server.requests


def test_check_finds_damaged_files(tool, server, tmp_path, capsys):
    folder = tmp_path / "support"
    fill(folder, *REST)
    fill(folder, MODEL, content=CONTENT[:-1])
    assert tool.main(["check", str(folder), *CHOICE]) == 1
    assert f"INVALID   {MODEL}" in capsys.readouterr().out
    fill(folder, MODEL, content=b"!" + CONTENT[1:])                     # right size, wrong content
    assert tool.main(["check", str(folder), *CHOICE]) == 0
    assert tool.main(["check", str(folder), *CHOICE, "--checksum"]) == 1
    assert "wrong md5 checksum" in capsys.readouterr().out


def test_folders_must_be_complete(tool, tmp_path):
    store = {"path": "s.zarr", "kind": "zarr"}
    (tmp_path / "s.zarr").mkdir()
    assert tool.inspect(store, str(tmp_path / "s.zarr"))[0] == "INVALID"
    (tmp_path / "s.zarr" / ".zattrs").write_text('{"complete": "false"}')
    assert tool.inspect(store, str(tmp_path / "s.zarr"))[0] == "INVALID"
    (tmp_path / "s.zarr" / ".zattrs").write_text('{"complete": "true"}')
    assert tool.inspect(store, str(tmp_path / "s.zarr"))[0] == "OK"
    forcing = {"path": "f", "kind": "netcdf-folder"}
    (tmp_path / "f").mkdir()
    assert tool.inspect(forcing, str(tmp_path / "f"))[0] == "MISSING"
    (tmp_path / "f" / "sst.nc").write_bytes(b"x")
    assert tool.inspect(forcing, str(tmp_path / "f"))[0] == "OK"


def test_credentials_are_never_printed(tool, tmp_path, capsys, monkeypatch):
    choice = ["--checkpoint", "aifs-ens-crps-2.0.ckpt", "--ics", "eerie", "--ics", "era5"]
    tool.main(["check", str(tmp_path / "s"), *choice])
    out = capsys.readouterr().out
    assert "MISSING   ECMWF Web API key" in out and "OPTIONAL  CDS key" in out
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / ".ecmwfapirc").write_text('{"key": "SECRET-1", "email": "SECRET-2"}')
    monkeypatch.setenv("CDSAPI_KEY", "SECRET-3")
    tool.main(["check", str(tmp_path / "s"), *choice])
    tool.main(["setup", str(tmp_path / "s"), *choice, "--dry-run"])
    captured = capsys.readouterr()
    assert "SECRET" not in captured.out + captured.err
    assert captured.out.count("FOUND     ECMWF Web API key") == 2 and captured.out.count("FOUND     CDS key") == 2


def test_dry_run_changes_nothing(tool, server, tmp_path, capsys):
    folder = tmp_path / "support"
    choice = ["--model", "neuralgcm", "--checkpoint", "aifs-ens-crps-2.0.ckpt", "--ics", "eerie"]
    assert tool.main(["setup", str(folder), *choice, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert not folder.exists() and not server.requests
    assert re.search(r"download  models/aifs/aifs-ens-crps-2.0.ckpt \(2\.6 GB", out)
    assert "build     sif/image_anemoi-2.sif" in out and "ECMWF Web API key" in out
    assert re.search(r"make      static/AIUQ-static.nc \(with runscripts/build_static.py in sif/image_eerie.sif; .*MB", out)
    assert "make      aifs_grid.txt (with runscripts/build_aifs_grid.py;" in out
    assert "build_wave_climatology.sh" in out and "one to a few days" in out


# setup ------------------------------------------------------------------------------------------------------

def test_setup_of_an_empty_folder_and_rerun(tool, server, tmp_path, capsys):
    folder = tmp_path / "support"
    assert tool.main(["setup", str(folder), *CHOICE]) == 1              # no container command: no images, no static file
    assert (folder / MODEL).read_bytes() == CONTENT
    for name in server.listing["folders"]:
        assert (folder / name).is_dir()
    assert [str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()] == [MODEL]
    assert re.search(f"missing or not valid: .*{re.escape(STATIC)}", capsys.readouterr().out)
    before = snapshot(folder)
    tool.main(["setup", str(folder), *CHOICE, "--replace"])             # valid files stay, even with --replace
    assert snapshot(folder) == before and len(server.requests) == 1


def test_interrupted_download_is_resumed(tool, server, tmp_path, monkeypatch):
    folder = tmp_path / "support"
    monkeypatch.setattr(tool, "ATTEMPTS", 1)
    server.cut = [30000]
    assert tool.main(["setup", str(folder), *CHOICE]) == 1
    assert not (folder / MODEL).exists()
    assert (folder / (MODEL + ".part")).read_bytes() == CONTENT[:30000]
    tool.main(["setup", str(folder), *CHOICE])
    assert server.requests == [None, "bytes=30000-"]
    assert (folder / MODEL).read_bytes() == CONTENT and not (folder / (MODEL + ".part")).exists()


def test_lost_connections_are_retried_in_the_same_run(tool, server, tmp_path, monkeypatch):
    monkeypatch.setattr(tool, "ATTEMPTS", 2)
    server.cut = [10000, 10000, 10000]                                  # each one makes progress
    tool.main(["setup", str(tmp_path / "s"), *CHOICE])
    assert (tmp_path / "s" / MODEL).read_bytes() == CONTENT
    assert server.requests == [None, "bytes=10000-", "bytes=20000-", "bytes=30000-"]


@pytest.mark.parametrize("ranges, part", [(False, CONTENT[:500]),       # the server cannot resume
                                          (True, b"!" * 500),           # the partial file is damaged
                                          (True, CONTENT + b"more")])   # or too long
def test_bad_partial_files_restart_cleanly(tool, server, tmp_path, ranges, part):
    folder = tmp_path / "support"
    server.ranges = ranges
    fill(folder, MODEL + ".part", content=part)
    tool.main(["setup", str(folder), *CHOICE])
    assert (folder / MODEL).read_bytes() == CONTENT and not (folder / (MODEL + ".part")).exists()


@pytest.mark.parametrize("change", [{"body": b"!" + CONTENT[1:]}, {"body": CONTENT + b"x"}, {"status": 404}, {"status": 503}])
def test_a_wrong_download_is_not_installed(tool, server, tmp_path, capsys, change):
    for name, value in change.items():
        setattr(server, name, value)
    assert tool.main(["setup", str(tmp_path / "s"), *CHOICE]) == 1
    assert not (tmp_path / "s" / MODEL).exists()
    assert f"FAILED {MODEL}" in capsys.readouterr().out
    assert len(server.requests) == (tool.ATTEMPTS if change.get("status") == 503 else 1)


def test_size_is_verified_when_there_is_no_checksum(tool, server, tmp_path):
    entry = next(e for e in server.listing["files"] if e["path"] == MODEL)
    del entry["md5"]
    server.body = CONTENT[:-1]
    assert tool.main(["setup", str(tmp_path / "s"), *CHOICE]) == 1
    assert not (tmp_path / "s" / MODEL).exists()
    server.body = CONTENT
    tool.main(["setup", str(tmp_path / "s"), *CHOICE])
    assert (tmp_path / "s" / MODEL).read_bytes() == CONTENT


def test_existing_file_is_replaced_only_on_request(tool, server, tmp_path, capsys):
    folder = tmp_path / "support"
    fill(folder, *REST)
    fill(folder, MODEL, content=b"mine")
    assert tool.main(["setup", str(folder), *CHOICE]) == 1
    assert (folder / MODEL).read_bytes() == b"mine" and not server.requests
    assert f"NOT VALID {MODEL}" in capsys.readouterr().out
    server.status = 404                                                 # the old file stays until the new one is ready
    assert tool.main(["setup", str(folder), *CHOICE, "--replace"]) == 1
    assert (folder / MODEL).read_bytes() == b"mine"
    server.status = None
    assert tool.main(["setup", str(folder), *CHOICE, "--replace"]) == 0
    assert (folder / MODEL).read_bytes() == CONTENT and (folder / STATIC).read_bytes() == b"x"


def test_a_file_that_appears_during_the_download_is_kept(tool, server, tmp_path, monkeypatch):
    target = tmp_path / "s" / MODEL
    fetch = tool.fetch
    monkeypatch.setattr(tool, "fetch", lambda entry, part: (fetch(entry, part), target.write_bytes(b"mine")))
    assert tool.main(["setup", str(tmp_path / "s"), *CHOICE]) == 1
    assert target.read_bytes() == b"mine"


def test_local_copy(tool, server, tmp_path, capsys):
    folder, local = tmp_path / "support", tmp_path / "local"
    fill(local, MODEL, content=CONTENT)
    fill(local, *REST)
    assert tool.main(["setup", str(folder), *CHOICE, "--from", str(local)]) == 0
    assert (folder / MODEL).read_bytes() == CONTENT and (folder / STATIC).is_file() and not server.requests
    # a damaged copy is not installed; a file in the folder is not overwritten by the copy
    other = tmp_path / "other"
    fill(other, STATIC, content=b"mine")
    fill(local, MODEL, content=b"!" + CONTENT[1:])
    assert tool.main(["setup", str(other), *CHOICE, "--from", str(local)]) == 1
    assert not (other / MODEL).exists() and (other / STATIC).read_bytes() == b"mine"
    assert not list(other.rglob("*.part"))


def test_incomplete_store_is_backed_up_when_replaced(tool, server, tmp_path):
    name = "climatology/AIUQ-wave-climatology.zarr"
    choice = ["--checkpoint", "aifs-ens-crps-2.0.ckpt", "--ics", "eerie", "--no-images"]
    folder, local = tmp_path / "support", tmp_path / "local"
    fill(folder, name + "/started", MODEL)
    fill(local, name + "/.zattrs", content=b'{"complete": "true"}')
    server.status = 404
    tool.main(["setup", str(folder), *choice, "--from", str(local)])
    assert (folder / name / "started").is_file()
    tool.main(["setup", str(folder), *choice, "--from", str(local), "--replace"])
    assert (folder / name / ".zattrs").is_file() and not (folder / name / "started").exists()
    assert len(list(folder.glob(name + ".before-*.bak/started"))) == 1


def test_images_are_built_from_the_recipes(tool, server, tmp_path, monkeypatch, capsys):
    """With a stand-in for apptainer; an image without a recipe is only reported."""
    command = tmp_path / "bin" / "apptainer"
    fill(tmp_path, "bin/apptainer", content=b'#!/bin/sh\n[ "$1" = build ] && cp "$3" "$2" && exit "${BUILD_STATUS:-0}"\n')
    command.chmod(0o755)
    monkeypatch.setattr(tool, "container_command", lambda: str(command))
    folder = tmp_path / "support"
    image = folder / "sif" / "image_weathernext.sif"
    choice = ["--model", "weathernext", "--ics", "era5"]
    server.status = 404
    monkeypatch.setenv("BUILD_STATUS", "3")
    tool.main(["setup", str(folder), *choice])
    assert not list((folder / "sif").iterdir())
    monkeypatch.setenv("BUILD_STATUS", "0")
    tool.main(["setup", str(folder), *choice, "--no-images"])
    assert not image.exists()
    tool.main(["setup", str(folder), *choice])
    assert image.read_bytes() == (ROOT / "remote_set" / "image_weathernext.def").read_bytes()
    built = image.stat().st_mtime_ns
    tool.main(["setup", str(folder), *choice, "--replace"])
    assert image.stat().st_mtime_ns == built
    if not (ROOT / "remote_set" / "image_era.def").exists():
        assert "MISSING   sif/image_era.sif (no recipe remote_set/image_era.def yet" in capsys.readouterr().out


# Files made by a script -------------------------------------------------------------------------------------

@pytest.fixture
def container(tool, server, tmp_path, monkeypatch):
    """Stand-in for apptainer: build copies the recipe, exec records its arguments and writes the output file."""
    command = tmp_path / "bin" / "apptainer"
    fill(tmp_path, "bin/apptainer", content=b"""#!/bin/sh
echo "$@" >> "$CALLS"
if [ "$1" = build ]; then cp "$3" "$2"; exit "${BUILD_STATUS:-0}"; fi
while [ "$1" != --output ]; do shift; done
[ -n "$MAKE_STATUS" ] && exit "$MAKE_STATUS"
echo made > "$2"
""")
    command.chmod(0o755)
    calls = tmp_path / "calls"
    monkeypatch.setenv("CALLS", str(calls))
    monkeypatch.setattr(tool, "container_command", lambda: str(command))
    return lambda: calls.read_text().splitlines() if calls.exists() else []


def test_static_file_is_made_after_its_image(tool, container, tmp_path):
    folder = tmp_path / "support"
    assert tool.main(["setup", str(folder), *CHOICE]) == 0
    calls = container()
    assert [c.split()[0] for c in calls] == ["build", "build", "exec"]
    target = (folder / STATIC).resolve()
    assert calls[-1].split() == ["exec", "--bind", str(target.parent), "--bind", str(ROOT / "runscripts"),
                                 str(folder / "sif/image_era.sif"), "python3", str(ROOT / "runscripts/build_static.py"),
                                 "--output", str(target)]
    before = snapshot(folder)
    assert tool.main(["setup", str(folder), *CHOICE, "--replace"]) == 0
    assert snapshot(folder) == before and container() == calls


def test_static_file_uses_the_image_that_is_there(tool, container, tmp_path, capsys):
    folder, choice = tmp_path / "support", ["--ics", "eerie-fesom", "--no-images"]
    assert tool.main(["setup", str(folder), *choice]) == 1
    assert not container() and not (folder / STATIC).exists()
    assert f"MISSING   {STATIC} (not made: runscripts/build_static.py needs one of the images" in capsys.readouterr().out
    fill(folder, "sif/image_eerie.sif")
    tool.main(["setup", str(folder), *choice])
    assert len(container()) == 1 and str(folder / "sif/image_eerie.sif") in container()[0]
    assert (folder / STATIC).read_text() == "made\n"


def test_static_file_is_copied_rather_than_made(tool, container, tmp_path):
    local = tmp_path / "local"
    fill(local, STATIC, *REST[:2])
    assert tool.main(["setup", str(tmp_path / "s"), *CHOICE, "--from", str(local)]) == 0
    assert (tmp_path / "s" / STATIC).read_bytes() == b"x" and not container()


@pytest.mark.parametrize("variable, made", [("BUILD_STATUS", 0), ("MAKE_STATUS", 1)])
def test_failure_of_the_image_or_of_the_script(tool, container, tmp_path, monkeypatch, capsys, variable, made):
    monkeypatch.setenv(variable, "3")
    assert tool.main(["setup", str(tmp_path / "s"), *CHOICE]) == 1
    out = capsys.readouterr().out
    assert sum(c.startswith("exec") for c in container()) == made and not (tmp_path / "s" / STATIC).exists()
    assert (tmp_path / "s" / MODEL).read_bytes() == CONTENT             # the other files arrive
    reason = "runscripts/build_static.py failed (exit code 3)" if made else "it needs one of the images"
    assert f"FAILED {STATIC}: {reason}" in out


def test_static_file_without_a_container_command(tool, server, tmp_path, capsys):
    fill(tmp_path / "s", *REST[:2])
    assert tool.main(["setup", str(tmp_path / "s"), *CHOICE]) == 1
    out = capsys.readouterr().out
    assert f"setup cannot make {STATIC}" in out and f"FAILED {STATIC}: neither apptainer nor singularity" in out


def test_known_wrong_version_is_rejected(tool, server, container, tmp_path, capsys):
    """The static file made by hand, with slt upside down: found by check, not copied, rebuilt with --replace."""
    entry = next(e for e in server.listing["files"] if e["path"] == STATIC)
    entry["rejected"] = [{"size": 3, "sha256": hashlib.sha256(b"old").hexdigest(), "why": "slt upside down"}]
    folder, local = tmp_path / "support", tmp_path / "local"
    fill(folder, MODEL, content=CONTENT)
    fill(folder, *REST[:2])
    fill(folder, STATIC, content=b"new")                                # same size, another content
    assert tool.main(["check", str(folder), *CHOICE]) == 0
    fill(folder, STATIC, content=b"old")
    fill(local, STATIC, content=b"old")
    assert tool.main(["check", str(folder), *CHOICE]) == 1
    assert f"INVALID   {STATIC} (slt upside down; setup --replace" in capsys.readouterr().out
    assert tool.main(["setup", str(folder), *CHOICE]) == 1
    assert (folder / STATIC).read_bytes() == b"old" and not container()
    assert tool.main(["setup", str(folder), *CHOICE, "--replace", "--from", str(local)]) == 0
    assert (folder / STATIC).read_bytes() == b"made\n" and container()[0].endswith("--replace")


def test_grid_is_computed_without_images(tool, server, tmp_path, monkeypatch):
    """The real script, with the Python of setup."""
    folder = tmp_path / "support"
    choice = ["--checkpoint", "aifs-ens-crps-2.0.ckpt", "--no-images"]
    server.status = 404
    assert tool.main(["setup", str(folder), *choice, "--dry-run"]) == 0 and not folder.exists()
    tool.main(["setup", str(folder), *choice])
    assert "gridsize = 542080\n" in (folder / GRID).read_text() and not list(folder.rglob("*.part"))
    before = (folder / GRID).stat().st_mtime_ns
    tool.main(["setup", str(folder), *choice, "--replace"])
    assert (folder / GRID).stat().st_mtime_ns == before


def test_get_models_is_not_the_current_method():
    # README.md leaves the installation to the guide (its link: tests/test_installation_guide.py).
    for name in ("README.md", "remote_set/README.md", "docs/source/quickstart.rst"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "get_models.txt" not in text
        assert name == "README.md" or "remote_set/support_folder.py setup" in text
