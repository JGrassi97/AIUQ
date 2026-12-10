"""Output listing of the dashboard's HPC probe (tools/dashboard/aiuq_dash/helpers/hpc_probe.py)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("hpc_probe", ROOT / "tools/dashboard/aiuq_dash/helpers/hpc_probe.py")
hpc_probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hpc_probe)


def test_files_of_running_jobs_are_not_listed(tmp_path):
    """AIFS SIM writes *_temp.nc and POSTPROCESS *_grid.nc: they vanish within minutes, so the Data tab must not
    offer them (seen in a02h: 42 of 53 listed files, each opening as 'No such file')."""
    names = ["out-2014-10-07-2014-11-06-1-t.nc", "out-2014-10-27-2014-11-26-1-t_temp.nc",
             "out-2014-10-27-2014-11-26-1-t_grid.nc", "notes.txt"]
    for sub in ("t/1", "checkpoints/1"):
        (tmp_path / sub).mkdir(parents=True)
        for n in names:
            (tmp_path / sub / n).write_bytes(b"x")
    listed = [f[:3] for f in hpc_probe.list_outputs(str(tmp_path))]
    assert listed == [["t", "1", "out-2014-10-07-2014-11-06-1-t.nc"]]
