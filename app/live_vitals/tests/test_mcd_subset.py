"""The MCD-subset evaluation: its clock, its pairing, its refusals and its stops.

Recordings are synthetic. Apart from the last test, which runs the whole path on a generated
capture, the capture path and the estimator are stand-ins, so each fact is checked on its own.
"""
import json
import sys
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.live_vitals.estimators import registry
from app.live_vitals.estimators.base import aggregate_windows
from app.live_vitals.scripts import check_mcd_subset as mcd
from app.live_vitals.tests import synth

N_FRAMES = 480  # five analysis windows
STARTS = [0, 80, 160, 240, 320]
BEAT_FRAMES = 25  # at 30 fps, 72 bpm


def write_files(root, name, beat_frames=BEAT_FRAMES, n=N_FRAMES, fps=30.0):
    """Writes a recording's per-frame reference and .PW; returns the video's path, not written."""
    subject, state = name.split("_")
    folder = Path(root) / subject
    folder.mkdir(parents=True, exist_ok=True)
    ppg = np.sin(2 * np.pi * np.arange(n) / beat_frames)
    # The second column is there because the dataset's files have one; it must not be read.
    (folder / f"{subject}_FullHDwebcam_{state}.txt").write_text(
        "".join(f"{value:.6f} 99999.0\n" for value in ppg), encoding="ascii")
    first = datetime(2023, 11, 27, 10, 25, 37)
    # Bunched, as the real files' are: only the first and the last stamp may set the clock.
    offsets = [0.0, 0.001, n / fps]
    (folder / f"{subject}_{state}.PW").write_text(
        "".join(f"153   {first + timedelta(seconds=s):%Y-%m-%d %H:%M:%S.%f}\n" for s in offsets),
        encoding="ascii")
    return folder / f"{subject}_FullHDwebcam_{state}.avi"


def capture(verdict="ACCEPT", app_fps=30.0, n=N_FRAMES):
    """A crops_from_video stand-in: n blank crops, judged as told, read at the given rate."""
    quality = SimpleNamespace(verdict=verdict, usable=verdict != "REJECT", source_fps=app_fps,
                              reasons=[], gates=dict(framing="ACCEPT", face="ACCEPT", rate="ACCEPT",
                                                     motion=verdict))

    def crops(video, landmarker):
        return np.zeros((n, 72, 72, 3), dtype=np.uint8), app_fps, quality

    return crops


class Stub:
    """An estimator whose reading names its window and, like any spectral readout, scales
    with the rate it is told. It notes the rates it is given."""

    name, vital, unit, checkpoint = "stub", "heart_rate", "bpm", None

    def __init__(self, skip=(), base=70.0):
        self.fps_given, self.skip, self.base = [], skip, base

    def estimate(self, frames, fps):
        self.fps_given.append(fps)
        starts = list(range(0, len(frames) - 160 + 1, 80))
        read = [s for s in starts if s not in self.skip]
        rates = [(self.base + s / 80) * fps / 30.0 for s in read]
        return aggregate_windows("heart_rate", "bpm", rates, [0.9] * len(read), [], fps,
                                 len(starts), window_starts=read)


def run(monkeypatch, root, names, crops, estimator):
    monkeypatch.setattr(mcd, "crops_from_video", crops)
    recordings, windows = mcd.evaluate(root, names, [estimator], {n: "val" for n in names}, None)
    return recordings[estimator.name], windows[estimator.name]


def split_file(path, rows):
    """Writes a split file holding the given (dataset, group, split) rows."""
    lines = ["dataset,subject,store,group,indexed,split"]
    lines += [f"{dataset},{group.split('_')[0]},s.h5,{group},True,{split}"
              for dataset, group, split in rows]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def test_the_clock_is_frame_rows_over_the_ppg_span(tmp_path):
    video = write_files(tmp_path, "1_before", n=300, fps=29.5)
    assert mcd.clock_fps(300, video.parent / "1_before.PW") == pytest.approx(29.5, abs=1e-3)


def test_the_reference_is_the_first_column(tmp_path):
    video = write_files(tmp_path, "1_before")
    values = mcd.read_reference(video.with_suffix(".txt"))
    assert len(values) == N_FRAMES and np.abs(values).max() <= 1.0


def test_finds_both_states_of_each_subject_and_only_subject_folders(tmp_path):
    for name in ("9092_after", "4087_before"):
        write_files(tmp_path, name)
    (tmp_path / ".crop_cache").mkdir()
    assert mcd.find_recordings(tmp_path) == ["4087_before", "4087_after", "9092_before", "9092_after"]


def test_the_split_is_read_for_mcd_only(tmp_path):
    path = split_file(tmp_path / "split.csv", [("MCD", "1_before", "val"), ("DLCN", "1_before", "train"),
                                               ("MCD", "2_after", "train")])
    assert mcd.read_split(path) == {"1_before": "val", "2_after": "train"}


def test_estimator_and_reference_read_the_clock_not_the_claimed_rate(tmp_path, monkeypatch):
    # The container claims 24 fps and the frames were taken at 30, as on three MCD recordings.
    write_files(tmp_path, "1_before", beat_frames=20)  # 1.5 Hz at the clock, 1.2 Hz at the claim
    stub = Stub()
    recordings, windows = run(monkeypatch, tmp_path, ["1_before"], capture(app_fps=24.0), stub)
    row = recordings[0]
    assert stub.fps_given[0] == pytest.approx(30.0, abs=1e-3)
    assert row["clock_fps"] == pytest.approx(30.0, abs=1e-3) and row["app_fps"] == 24.0
    assert row["ref_hr"] == pytest.approx(90.0, abs=0.5)
    assert windows[1]["t_start_s"] == pytest.approx(80 / 30.0, abs=1e-3)


def test_the_claimed_rate_is_read_as_well_only_when_it_is_off_the_clock(tmp_path, monkeypatch):
    write_files(tmp_path, "1_before")
    near, off = Stub(), Stub()
    near_rows, _ = run(monkeypatch, tmp_path, ["1_before"], capture(app_fps=30.5), near)  # 1.7%
    off_rows, _ = run(monkeypatch, tmp_path, ["1_before"], capture(app_fps=30.8), off)  # 2.7%
    assert len(near.fps_given) == 1 and not near_rows[0]["rate_off"]
    assert np.isnan(near_rows[0]["claimed_value"]) and near_rows[0]["claimed_status"] == ""
    assert off.fps_given[0] == pytest.approx(30.0, abs=1e-3) and off.fps_given[1] == 30.8
    assert off_rows[0]["rate_off"] and off_rows[0]["claimed_status"] == off_rows[0]["status"]
    assert off_rows[0]["rate_off_pct"] == pytest.approx(2.67, abs=0.01)


def test_windows_are_paired_by_start_frame(tmp_path, monkeypatch):
    write_files(tmp_path, "1_before")
    _, windows = run(monkeypatch, tmp_path, ["1_before"], capture(), Stub(skip={160}))
    assert [w["start"] for w in windows] == STARTS
    assert np.isnan(windows[2]["pred_hr"])
    # Pairing by position would give the windows after the gap their neighbour's reading.
    assert [w["pred_hr"] for w in windows if w["start"] != 160] == [70.0, 71.0, 73.0, 74.0]


def test_the_primary_set_is_the_windows_the_reference_kept(tmp_path, monkeypatch):
    write_files(tmp_path, "1_before")
    real = mcd.reference_windows

    def drop_two(bvp, fps, starts):
        result, rows = real(bvp, fps, starts)
        rows[80]["ref_kept"] = False
        rows[160].update(ref_hr=float("nan"), ref_kept=False)
        return result, rows

    monkeypatch.setattr(mcd, "reference_windows", drop_two)
    _, windows = run(monkeypatch, tmp_path, ["1_before"], capture(), Stub())
    assert [w["primary"] for w in windows] == [True, False, False, True, True]
    assert [w["sensitivity"] for w in windows] == [True, True, False, True, True]


def test_a_reference_without_a_reading_leaves_the_primary_set_empty(tmp_path, monkeypatch):
    write_files(tmp_path, "1_before")
    real = mcd.reference_windows

    def refuse(bvp, fps, starts):
        result, rows = real(bvp, fps, starts)
        return replace(result, status="insufficient_quality", value=float("nan")), rows

    monkeypatch.setattr(mcd, "reference_windows", refuse)
    recordings, windows = run(monkeypatch, tmp_path, ["1_before"], capture(), Stub())
    assert not recordings[0]["ref_accepted"]
    assert not any(w["primary"] for w in windows) and all(w["sensitivity"] for w in windows)


def test_a_refused_capture_counts_as_not_reporting(tmp_path, monkeypatch):
    for name in ("1_before", "2_before"):
        write_files(tmp_path, name)
    verdicts = {"1": capture("REJECT"), "2": capture()}
    stub = Stub()
    recordings, windows = run(monkeypatch, tmp_path, ["1_before", "2_before"],
                              lambda video, lm: verdicts[Path(video).parent.name](video, lm), stub)
    refused, accepted = recordings
    assert len(stub.fps_given) == 1  # the refused capture was never read
    assert refused["status"] == mcd.REFUSED and np.isnan(refused["value"])
    assert refused["ref_accepted"] and refused["ref_hr"] == pytest.approx(72.0, abs=0.5)
    assert {w["recording"] for w in windows} == {"2_before"}
    group = mcd.summarise_group(recordings, windows)
    assert group["n_recordings"] == 2 and group["n_reporting"] == 1
    assert group["primary"]["coverage"] == 0.5
    assert group["primary"]["n_windows_model_no_peak"] == 0  # not a model that found no peak
    assert group["capture_verdicts"] == {"ACCEPT": 1, "REJECT": 1}


def test_a_refused_capture_off_the_clock_is_refused_at_the_claimed_rate_too(tmp_path, monkeypatch):
    write_files(tmp_path, "1_before")
    stub = Stub()
    recordings, _ = run(monkeypatch, tmp_path, ["1_before"], capture("REJECT", app_fps=24.0), stub)
    assert stub.fps_given == [] and recordings[0]["claimed_status"] == mcd.REFUSED


def test_stops_when_frames_and_reference_rows_differ(tmp_path, monkeypatch):
    write_files(tmp_path, "1_before")
    with pytest.raises(SystemExit, match="479 frames against 480 reference rows"):
        run(monkeypatch, tmp_path, ["1_before"], capture(n=N_FRAMES - 1), Stub())


@pytest.mark.parametrize("fps", [27.9, 31.1])
def test_stops_when_the_clock_is_out_of_range(tmp_path, monkeypatch, fps):
    write_files(tmp_path, "1_before", fps=fps)
    with pytest.raises(SystemExit, match="the PPG clock gives"):
        run(monkeypatch, tmp_path, ["1_before"], capture(), Stub())


def test_stops_when_a_recording_is_not_in_the_split(tmp_path, monkeypatch):
    write_files(tmp_path, "1_before")
    monkeypatch.setattr(mcd, "crops_from_video", capture())
    with pytest.raises(SystemExit, match="not in the split file: 1_before"):
        mcd.evaluate(tmp_path, ["1_before"], [Stub()], {}, None)


def summary_of(monkeypatch, root, splits, crops, stub):
    """Evaluates the recordings in splits, {name: split}, and returns the JSON summary."""
    monkeypatch.setattr(mcd, "crops_from_video", crops)
    recordings, windows = mcd.evaluate(root, list(splits), [stub], splits, None)
    args = SimpleNamespace(root=root, device="cpu", limit=None)
    return mcd.build_summary(stub, recordings["stub"], windows["stub"], args)


def test_groups_follow_the_frozen_split(tmp_path, monkeypatch):
    splits = {"1_before": "val", "1_after": "val", "2_before": "train"}
    for name in splits:
        write_files(tmp_path, name)
    groups = summary_of(monkeypatch, tmp_path, splits, capture(), Stub())["groups"]
    labels = ("all", "outside_v2_training", "inside_v2_training")
    assert [groups[label]["n_recordings"] for label in labels] == [3, 2, 1]
    assert groups["outside_v2_training"]["sensitivity"]["n_windows_eligible"] == 10
    assert groups["inside_v2_training"]["sensitivity"]["n_windows_eligible"] == 5


def test_the_summary_compares_the_two_rates_and_holds_no_reading(tmp_path, monkeypatch):
    splits = {"1_before": "val", "2_before": "train"}
    for name in splits:
        write_files(tmp_path, name)
    summary = summary_of(monkeypatch, tmp_path, splits, capture(app_fps=24.0), Stub(base=81.234))
    claimed = summary["claimed_rate"]
    assert [r["recording"] for r in claimed["rates"]] == ["1_before", "2_before"]
    assert claimed["rates"][0]["claimed_fps"] == 24.0 and claimed["rates"][0]["off_pct"] == -20.0
    assert claimed["at_clock"]["capture"]["n"] == 2
    assert claimed["at_claimed_rate"]["status_counts"] == claimed["at_clock"]["status_counts"]
    # Each capture reads 83.234 at the clock and four fifths of that at the claimed 24 fps,
    # against a reference of 72. The errors belong in the summary; the readings do not.
    assert claimed["at_clock"]["capture"]["bias"] == pytest.approx(83.234 - 72.0, abs=0.6)
    assert claimed["at_claimed_rate"]["capture"]["bias"] == pytest.approx(83.234 * 0.8 - 72.0, abs=0.6)
    text = json.dumps(summary)
    assert not any(reading in text for reading in ("81.234", "83.234", "66.587"))


def test_a_limited_run_writes_under_a_name_that_says_so(tmp_path, monkeypatch, capsys):
    root = tmp_path / "root"
    out = tmp_path / "out"
    for name in ("1_before", "1_after"):
        write_files(root, name)
    split = split_file(tmp_path / "split.csv", [("MCD", "1_before", "val"), ("MCD", "1_after", "val")])
    stub = Stub()
    monkeypatch.setattr(mcd, "crops_from_video", capture())
    monkeypatch.setattr(mcd, "make_estimators", lambda names, device: [stub])
    monkeypatch.setattr(mcd, "make_landmarker", lambda: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(sys, "argv", ["check_mcd_subset", "--root", str(root), "--split", str(split),
                                      "--limit", "1", "--out-dir", str(out)])
    assert mcd.main() == 0
    assert sorted(p.name for p in out.iterdir()) == [
        "recordings_stub_limit1.csv", "summary_stub_limit1.json", "windows_stub_limit1.csv"]
    summary = json.loads((out / "summary_stub_limit1.json").read_text(encoding="utf-8"))
    assert summary["recordings"] == ["1_before"] and summary["provenance"]["weights"] is None
    assert "=== stub ===" in capsys.readouterr().out


def test_the_whole_path_on_a_capture_that_claims_the_wrong_rate(tmp_path, landmarker):
    # A pulse of 20 frames written into a container that claims 24 fps, with a PPG clock of 30:
    # 90 bpm at the clock, and 72 bpm where the app, believing the container, would have read it.
    video = write_files(tmp_path, "1_before", beat_frames=20)
    synth.write_opencv(video, synth.Scene(fps=24.0, bpm=72.0), N_FRAMES)
    pos = registry.get_estimator("hr_spectral")
    recordings, windows = mcd.evaluate(tmp_path, ["1_before"], [pos], {"1_before": "val"}, landmarker)
    row = recordings["hr_spectral"][0]
    assert row["n_frames"] == N_FRAMES and [w["start"] for w in windows["hr_spectral"]] == STARTS
    assert row["app_fps"] == pytest.approx(24.0, abs=0.1)
    assert row["clock_fps"] == pytest.approx(30.0, abs=1e-3)
    assert row["capture_verdict"] == "WARN" and row["gate_rate"] == "WARN"
    assert row["ref_hr"] == pytest.approx(90.0, abs=1.0)
    assert row["value"] == pytest.approx(90.0, abs=2.0)
    assert row["claimed_value"] == pytest.approx(72.0, abs=2.0)