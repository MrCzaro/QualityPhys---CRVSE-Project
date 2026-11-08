"""The command line (python -m app.live_vitals): analyze's --rr switch for breathing, on a
synthetic capture. Nothing here reads a recording."""
import importlib
import sys

import pytest

from app.live_vitals.capture import session

cli = importlib.import_module("app.live_vitals.__main__")


@pytest.fixture(scope="module")
def landscape(tmp_path_factory):
    """A minute of a face over a torso breathing at 15 breaths/min, landscape, at 20 fps."""
    from app.live_vitals.tests.test_torso import _landscape_video
    return _landscape_video(tmp_path_factory.mktemp("cli") / "landscape.avi")


def run(monkeypatch, capsys, landmarker, *args):
    """Runs the command line with args and returns what it printed. The suite's detector is
    lent to the capture path, so that no second detector is left for the interpreter's exit."""
    monkeypatch.setattr(cli, "crops_from_video", lambda video, torso=None:
                        session.crops_from_video(video, landmarker, torso=torso))
    monkeypatch.setattr(sys, "argv", ["python -m app.live_vitals", *args])
    cli.main()
    return capsys.readouterr().out


def test_analyze_prints_no_breathing_without_the_switch(monkeypatch, capsys, landmarker,
                                                        landscape):
    out = run(monkeypatch, capsys, landmarker, "analyze", str(landscape), "--model", "hr_spectral")
    assert "breathing" not in out and cli.DISCLAIMER in out


def test_analyze_reads_breathing_with_the_switch(monkeypatch, capsys, landmarker, landscape):
    out = run(monkeypatch, capsys, landmarker, "analyze", str(landscape), "--model", "hr_spectral",
              "--rr")
    line = "breathing    15 br/min   (experimental: torso motion, seated and still)"
    assert line in out and "status       ok" in out
    assert out.index(line) < out.index(cli.DISCLAIMER)  # before the disclaimer, as a reading