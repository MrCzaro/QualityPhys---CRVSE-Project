"""The data root: one folder outside the repository, from QUALITYPHYS_DATA_ROOT when it is set,
under every check script's default paths. Each reading runs in its own interpreter, because the
root is read once, when config is first imported."""
import os
import re
import subprocess
import sys
from pathlib import Path

from app.live_vitals import config


def printed(code, root=None):
    """What `code` prints in a fresh interpreter, with the variable set to `root` or unset."""
    env = {key: value for key, value in os.environ.items() if key != "QUALITYPHYS_DATA_ROOT"}
    if root is not None:
        env["QUALITYPHYS_DATA_ROOT"] = str(root)
    return subprocess.run([sys.executable, "-c", code], cwd=config.REPO_ROOT, env=env,
                          capture_output=True, text=True, check=True).stdout.splitlines()


def test_the_data_root_follows_the_environment(tmp_path):
    code = "from app.live_vitals import config; print(config.DATA_ROOT)"
    assert printed(code, tmp_path) == [str(tmp_path)]
    assert printed(code) == [r"D:\QualityPhys"]


def test_a_scripts_default_paths_sit_under_the_data_root(tmp_path):
    code = ("from app.live_vitals.scripts import check_ubfc_regression, check_vv_hrv; "
            "print(check_ubfc_regression.DEFAULT_DATA_DIR); print(check_vv_hrv.DEFAULT_STORE)")
    regression, store = map(Path, printed(code, tmp_path))
    assert regression == tmp_path / "demo_data" / "ubfc_rppg_subset"
    assert store == tmp_path / "phase 3 datasets" / "vitalvideos_phase3_rc_none.h5"


def test_no_script_names_a_drive_of_its_own():
    scripts = Path(config.__file__).resolve().parent / "scripts"
    named = [path.name for path in scripts.glob("*.py")
             if re.search(r"[A-Za-z]:[\\/]+QualityPhys", path.read_text(encoding="utf-8"))]
    assert named == []