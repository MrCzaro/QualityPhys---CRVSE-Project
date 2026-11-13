"""The demo command (python -m app.live_vitals demo): the test suite's synthetic clip read through
the capture path with every model whose weights are in place. Nothing here reads a recording."""
import importlib
import re
import sys

from app.live_vitals import config
from app.live_vitals.capture import session

cli = importlib.import_module("app.live_vitals.__main__")


def demo(monkeypatch, capsys, landmarker):
    """Runs the demo with the suite's detector lent to the capture path; returns its exit code
    and what it printed."""
    monkeypatch.setattr(cli, "crops_from_video", lambda video, torso=None:
                        session.crops_from_video(video, landmarker, torso=torso))
    monkeypatch.setattr(sys, "argv", ["python -m app.live_vitals", "demo"])
    return cli.main(), capsys.readouterr().out


def test_the_demo_reads_the_known_rate_with_each_model_in_place(monkeypatch, capsys, landmarker):
    code, out = demo(monkeypatch, capsys, landmarker)
    assert code == 0
    assert "pulsing at 72 bpm" in out
    pos = re.search(r"hr_spectral +([\d.]+) bpm", out)
    assert pos and abs(float(pos.group(1)) - 72) < 3
    assert cli.DISCLAIMER in out


def test_the_demo_asks_for_the_face_model_when_it_is_missing(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(config, "MP_MODEL", tmp_path / "absent.task")
    monkeypatch.setattr(sys, "argv", ["python -m app.live_vitals", "demo"])
    assert cli.main() == 2
    assert "fetch_assets" in capsys.readouterr().out