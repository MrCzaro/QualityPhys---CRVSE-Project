"""The summaries the two MCD-subset HRV checks write: their figures, their names, and what
they say about how the run was made. The pulses are synthetic; no model runs."""
import json
from datetime import datetime, timedelta

import numpy as np

from app.live_vitals.scripts import check_hrv_from_video as video
from app.live_vitals.scripts import check_hrv_sampling_ceiling as ceiling


def beats(swing=0.03):
    """Beat times whose intervals alternate about 0.8 s: a swing of 30 ms gives an RMSSD near
    60 ms, as a resting pulse might show."""
    intervals = 0.8 + swing * (-1.0) ** np.arange(48)
    return 0.5 + np.concatenate([[0.0], np.cumsum(intervals)])


BEATS = beats()


def pulse(beats, fs, seconds=40.0):
    t = np.arange(0.0, seconds, 1.0 / fs)
    return sum(np.exp(-0.5 * ((t - b) / 0.06) ** 2) for b in beats)


def write_pw(folder, name, fs=100.0, swing=0.03):
    """A .PW file as MCD-rPPG ships them: one value and one time stamp per line."""
    folder.mkdir(parents=True, exist_ok=True)
    first = datetime(2023, 11, 27, 10, 25, 37)
    wave = pulse(beats(swing), fs)
    (folder / f"{name}.PW").write_text(
        "".join(f"{value:.6f}  {first + timedelta(seconds=i / fs):%Y-%m-%d %H:%M:%S.%f}\n"
                for i, value in enumerate(wave)), encoding="ascii")


def test_the_sampling_ceiling_writes_its_costs_under_a_name_listing_other_rates(tmp_path):
    # Swings of 20, 30 and 60 ms: RMSSDs near 40, 60 and 120 ms, whose median is not their mean.
    for (subject, state), swing in zip([("4087", "before"), ("4087", "after"),
                                        ("4874", "before")], (0.02, 0.03, 0.06)):
        write_pw(tmp_path / "data" / subject, f"{subject}_{state}", swing=swing)
    out = tmp_path / "out"
    assert ceiling.main(["--data-dir", str(tmp_path / "data"), "--out-dir", str(out),
                         "--rates", "100", "30"]) == 0
    summary = json.loads((out / "summary_sampling_ceiling_rates100-30.json")
                         .read_text(encoding="utf-8"))
    assert (summary["recordings"], summary["with_ecg"], summary["ecg"]) == (3, 0, None)
    assert abs(summary["reference"]["rmssd_ms"] - 60.0) < 5.0  # the band-pass smooths it a little
    # At the reference's own rate nothing is resampled, so nothing is lost.
    assert summary["beat_times"]["sub_sample"]["100"]["rmssd_error_ms"] < 1e-6
    nearest, refined = (summary["beat_times"][k]["30"] for k in ("nearest_sample", "sub_sample"))
    assert refined["rmssd_error_ms"] < nearest["rmssd_error_ms"]
    assert nearest["rmssd_error_share"] == (nearest["rmssd_error_ms"]
                                            / summary["reference"]["rmssd_ms"])
    assert "predicted_error_ms" in nearest and "predicted_error_ms" not in refined
    assert summary["provenance"]["weights"] is None


def test_only_the_default_rates_write_the_committed_name(tmp_path):
    write_pw(tmp_path / "data" / "4087", "4087_before")
    out = tmp_path / "out"
    assert ceiling.main(["--data-dir", str(tmp_path / "data"), "--out-dir", str(out)]) == 0
    summary = json.loads((out / "summary_sampling_ceiling.json").read_text(encoding="utf-8"))
    assert list(summary["beat_times"]["sub_sample"]) == [f"{r:g}" for r in ceiling.DEFAULT_RATES]


def test_the_sampling_ceiling_writes_nothing_without_recordings(tmp_path):
    out = tmp_path / "out"
    assert ceiling.main(["--data-dir", str(tmp_path), "--out-dir", str(out)]) == 2
    assert not out.exists()


def write_cache(folder, name, pos_jitter_s=0.02, fps=30.0):
    """A crop cache and its reconstructions: the model's trace is the reference itself, and
    POS's beats are jittered with every third missing, which the beat gap counts and the
    timing does not."""
    folder.mkdir(parents=True, exist_ok=True)
    reference = pulse(BEATS, fps)
    rng = np.random.default_rng(len(name))
    jittered = BEATS + rng.uniform(-pos_jitter_s, pos_jitter_s, BEATS.size)
    pos = pulse(np.delete(jittered, np.s_[2::3]), fps)
    np.savez(folder / f"{name}.npz", clip=np.zeros((1, 1, 1, 3), np.uint8), ppg=reference,
             fps=fps)
    np.savez(folder / f"{name}_bvp.npz", physnet=reference, pos=pos, reference=reference, fps=fps)


def read_video_summary(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_beat_timing_summary_holds_each_method_and_the_reference_control(tmp_path):
    for name in ("4087_before", "4087_after"):
        write_cache(tmp_path / "cache", name)
    out = tmp_path / "out"
    assert video.main(["--cache-dir", str(tmp_path / "cache"), "--out-dir", str(out)]) == 0
    summary = read_video_summary(out / "summary_from_video.json")
    assert summary["recordings"] == ["4087_after", "4087_before"]
    assert summary["reconstructions"] == dict(reused=2, computed=0)
    methods = summary["methods"]
    for name in ("physnet", "reference"):
        assert (methods[name]["match_rate"], methods[name]["timing_ms"]) == (1.0, 0.0)
    assert 1.0 < methods["pos"]["timing_ms"] < methods["pos"]["gap_ms"]
    assert methods["pos"]["match_rate"] < 0.7
    assert summary["settings"]["match_tolerance_s"] == video.MATCH_TOLERANCE_S


def test_a_run_over_some_recordings_says_so_in_its_name(tmp_path):
    for name in ("4087_before", "4087_after"):
        write_cache(tmp_path / "cache", name)
    out = tmp_path / "out"
    assert video.main(["--cache-dir", str(tmp_path / "cache"), "--out-dir", str(out),
                       "--recordings", "4087_before"]) == 0
    assert [p.name for p in out.iterdir()] == ["summary_from_video_recordings1.json"]
    summary = read_video_summary(out / "summary_from_video_recordings1.json")
    assert summary["recordings"] == ["4087_before"]
    assert summary["methods"]["physnet"]["recordings"] == 1


def test_reconstructions_made_afresh_are_not_counted_as_reused(tmp_path, monkeypatch):
    write_cache(tmp_path / "cache", "4087_before")
    cached = video.reconstructions
    # The model is not run here: the stand-in reads the cache whatever it is told.
    monkeypatch.setattr(video, "reconstructions", lambda path, cache=True: cached(path))
    out = tmp_path / "out"
    assert video.main(["--cache-dir", str(tmp_path / "cache"), "--out-dir", str(out),
                       "--no-cache"]) == 0
    summary = read_video_summary(out / "summary_from_video.json")
    assert summary["reconstructions"] == dict(reused=0, computed=1)