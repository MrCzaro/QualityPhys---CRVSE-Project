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


def code_and_output(monkeypatch, capsys, landmarker, *args):
    """Runs the command line with args, the suite's detector lent as in run(); returns its
    exit code and what it printed."""
    monkeypatch.setattr(cli, "crops_from_video", lambda video, torso=None:
                        session.crops_from_video(video, landmarker, torso=torso))
    monkeypatch.setattr(sys, "argv", ["python -m app.live_vitals", *args])
    code = cli.main()
    return code, capsys.readouterr().out


def test_analyze_says_when_the_video_cannot_be_read(monkeypatch, capsys, landmarker, tmp_path):
    missing = tmp_path / "missing.mp4"
    code, out = code_and_output(monkeypatch, capsys, landmarker, "analyze", str(missing),
                                "--model", "hr_spectral")
    assert code == 2 and out.strip() == f"ERROR: no such file: {missing}"
    junk = tmp_path / "not_a_video.mp4"
    junk.write_bytes(b"not a video")
    code, out = code_and_output(monkeypatch, capsys, landmarker, "analyze", str(junk),
                                "--model", "hr_spectral")
    assert code == 2 and out.strip() == f"ERROR: cannot read {junk} as a video"


def test_analyze_reports_no_face_as_a_refusal(monkeypatch, capsys, landmarker, video):
    code, out = code_and_output(monkeypatch, capsys, landmarker, "analyze",
                                str(video("noface_avi")), "--model", "hr_spectral")
    assert code == 1 and "no reading: no face was found in the video" in out
    assert cli.DISCLAIMER in out and "Traceback" not in out


def test_camera_is_a_diagnostic_and_reports_a_camera_it_cannot_open(monkeypatch, capsys,
                                                                    landmarker):
    class Unopenable:
        def __init__(self, index):
            raise RuntimeError(f"could not open camera {index}")

    monkeypatch.setattr(cli, "Camera", Unopenable)
    code, out = code_and_output(monkeypatch, capsys, landmarker, "camera", "--device", "9",
                                "--model", "hr_spectral")
    assert code == 2 and out.startswith("Diagnostic capture")
    assert out.rstrip().endswith("ERROR: could not open camera 9")
    with pytest.raises(SystemExit) as stopped:
        code_and_output(monkeypatch, capsys, landmarker, "--help")
    assert stopped.value.code == 0
    assert "capture from a webcam and estimate (a diagnostic)" in capsys.readouterr().out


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