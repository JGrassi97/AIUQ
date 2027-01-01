"""remote_set/README.md, the installation guide, agrees with the code: commands, files, images, settings and links."""
import importlib.util
import json
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "remote_set/README.md"
TEXT = GUIDE.read_text(encoding="utf-8")
LISTING = json.loads((ROOT / "remote_set/support_files.json").read_text())
DOCS = ("README.md", "docs/source/quickstart.rst", "docs/source/configuration.rst")


def blocks(language):
    return [re.sub(r"^ +", "", b, flags=re.M) if language == "bash" else b
            for b in re.findall(rf"^ *```{language}\n(.*?)^ *```", TEXT, re.M | re.S)]


def table(header):
    """Rows of the table whose first column has this title."""
    lines = TEXT[TEXT.index(f"\n| {header} |") + 1:].split("\n\n")[0].splitlines()
    return [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines[2:]]


def code(cell):
    return re.findall(r"`([^`]+)`", cell)


def files(**chosen):
    """Files and credentials that support_folder.py wants for one choice."""
    spec = importlib.util.spec_from_file_location("support_folder_of_the_guide", ROOT / "remote_set/support_folder.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    chosen = {key: set(chosen.get(key, ())) for key in tool.CHOICES}
    return ([e for e in LISTING["files"] if tool.matches(e["needed_by"], chosen)],
            [c for c in LISTING["credentials"] if tool.matches(c["needed_by"], chosen)])


@pytest.mark.parametrize("name", DOCS)
def test_the_documentation_links_to_the_guide(name):
    assert "remote_set/README.md" in (ROOT / name).read_text(encoding="utf-8")


def test_links_inside_the_repository():
    targets = [t for t in re.findall(r"\]\(([^)\s]+)\)", TEXT) if not t.startswith("http")]
    headings = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in re.findall(r"^#+ (.+)$", TEXT, re.M)}
    assert targets
    for target in targets:
        path, _, anchor = target.partition("#")
        assert (GUIDE.parent / path).exists() if path else anchor in headings, target
    for name in DOCS:                                        # sections of the guide that the other pages name
        for anchor in re.findall(r"remote_set/README\.md#([\w-]+)", (ROOT / name).read_text(encoding="utf-8")):
            assert anchor in headings, f"{name}: #{anchor}"


def test_support_folder_commands():
    """Dry run, setup and check of the example ask for the same files, four as the guide says."""
    commands = [shlex.split(line, comments=True) for block in blocks("bash") for line in block.splitlines()
                if "support_folder.py" in line]
    assert [c[2] for c in commands] == ["setup", "setup", "check"] and commands[0][-1] == "--dry-run"
    assert commands[0][3:-1] == commands[1][3:] == commands[2][3:]
    assert commands[0][4:-1] == ["--checkpoint", "deterministic_2_8_deg.pkl", "--ics", "era5"]
    needed, credentials = files(models=["neuralgcm"], checkpoints=[commands[0][5]], ics=[commands[0][7]])
    assert len(needed) == 4 and "Everything needed is there (4 files)." in TEXT and not credentials


def test_example_configuration():
    main = next(b for b in blocks("yaml") if b.startswith("MODEL:"))
    main = yaml.safe_load(main)
    assert main["MODEL"] == {"NAME": "neuralgcm", "CHECKPOINT_NAME": "deterministic_2_8_deg.pkl", "ICS": "era5"}
    assert main["MODEL"]["CHECKPOINT_NAME"] in LISTING["models"]["neuralgcm"]
    assert set(main["PLATFORM"]) == {"NAME", "USER_CODE"}    # used by conf/bootstrap/include.yml and conf/platforms.yml
    # Every setting that templates/config.yml takes from the experiment is here or has a default in general.yml.
    general = yaml.safe_load((ROOT / "conf/general.yml").read_text())
    for section, key in re.findall(r"%(MODEL|EXPERIMENT|PATHS|PLATFORM)\.([A-Z_]+)[.%]",
                                   (ROOT / "templates/config.yml").read_text()):
        assert key in main[section] or key in general.get(section, {}), f"{section}.{key}"


def test_platforms_of_the_guide():
    platforms = yaml.safe_load((ROOT / "conf/platforms.yml").read_text())["PLATFORMS"]
    for _, hpc, name in table("HPC"):
        assert code(hpc)[0].upper() in platforms and (ROOT / "conf/jobs" / code(name)[0]).is_dir()
    override = next(b for b in blocks("yaml") if b.lstrip().startswith("PLATFORMS:"))
    jobs = "".join((ROOT / "conf/jobs/MARENOSTRUM5" / p).read_text()
                   for p in ("models/neuralgcm/neuralgcm.yml", "ics/era5/era5.yml"))
    assert set(yaml.safe_load(override)["PLATFORMS"]) == set(re.findall(r'PLATFORM: "(.+?)"', jobs)) <= set(platforms)


def test_model_table():
    """Checkpoints, image, download size and other files, as in support_files.json."""
    listed = []
    for model, names, image, size, also in table("`MODEL.NAME`"):
        model = code(model)[0]
        names = LISTING["models"][model] if "six" in names else code(names)
        listed += names
        for name in names:
            needed, _ = files(models=[model], checkpoints=[name])
            paths = [e["path"] for e in needed]
            assert [p for p in paths if p.startswith("sif/")] == ["sif/" + code(image)[0]], name
            total = sum(e["size"] for e in needed if e["path"].startswith("models/"))
            if "MB" in size:
                low, high = map(int, re.match(r"(\d+)–(\d+) MB", size).groups())
                assert low <= round(total / 1e6) <= high, name
            else:
                assert f"{total / 1e9:.1f} GB" in size, name
            for path in paths:
                if not path.startswith(("models/", "sif/")):
                    assert Path(path).name in code(also), f"{name}: {path}"
    assert sorted(listed) == sorted(n for names in LISTING["models"].values() for n in names)


def test_initial_condition_tables():
    rows = {ics: row for row in table("`MODEL.ICS`") for ics in code(row[0])}
    keys = {code(row[0])[0]: row[2] for row in table("ICs (`MODEL.ICS`)")}
    assert set(rows) == set(keys) == set(LISTING["ics"])
    every = [n for names in LISTING["models"].values() for n in names]
    for ics, (_, image, needs, credential) in rows.items():
        needed, _ = files(ics=[ics])
        assert {Path(e["path"]).name for e in needed} == {code(image)[0], *code(needs.split(";")[0])}, ics
        extra = {Path(e["path"]).name for e in files(ics=[ics], checkpoints=every)[0]
                 if e["path"].startswith("climatology/")} - {Path(e["path"]).name for e in needed}
        assert extra == set(code("".join(needs.split(";")[1:]))), ics
        wanted = files(ics=[ics], checkpoints=every)[1]
        assert (credential == "None") == (keys[ics] == "None") == (not wanted), ics
        for item in wanted:
            assert item["name"] in credential and item["file"] in keys[ics]


def test_total_size():
    total = sum(e.get("size", 0) for e in LISTING["files"])
    assert f"| All the checkpoints and Aurora files | {total / 1e9:.1f} GB |" in TEXT


def test_new_platform_commands(tmp_path):
    """The commands of step 4b give a platforms.yml with three more platforms and job files that use them."""
    shutil.copytree(ROOT / "conf", tmp_path / "conf")
    script = next(b for b in blocks("bash") if b.startswith("NAME="))
    subprocess.run(["bash", "-euc", script], cwd=tmp_path, check=True)
    before = yaml.safe_load((ROOT / "conf/platforms.yml").read_text())["PLATFORMS"]
    after = yaml.safe_load((tmp_path / "conf/platforms.yml").read_text())["PLATFORMS"]
    new = {"MYHPC", "MYHPC-GPU", "MYHPC-CPU"}
    assert set(after) == set(before) | new and all(after[name] == before[name] for name in before)
    jobs = [p for p in (tmp_path / "conf/jobs/MYHPC").rglob("*") if p.is_file()]
    assert {p.suffix for p in jobs} == {".yml"}
    used = {name for p in jobs for name in re.findall(r"^ +PLATFORM: (\S+)$", p.read_text(), re.M)}
    assert used == new and not any("MYSITE" in p.read_text() for p in jobs)
