"""The UBFC-rPPG regression check's verdicts: what a run is compared on and with what tolerance,
which recorded conditions fail it and which only add a note. Runs and baselines are synthetic;
no recording is read."""
import hashlib
import json
import math
from types import SimpleNamespace

import pytest

from app.live_vitals import config
from app.live_vitals.scripts import check_ubfc_regression as check

CONDITIONS = dict(config={"CLIP_LEN": 160, "TRAIN_ASPECT_RANGE": [1.2, 1.9]},
                  face_model_sha256="f" * 64, weights_sha256="w" * 64,
                  capture_code_sha256="c" * 64, versions={"python": "3.14.7", "torch": "2.14.0"})
SUBJECT = dict(mae=1.2, value=72.0, usable_fraction=0.9, status="ok", n_frames=1800,
               effective_fps=30.0, motion_px=0.4, verdict="ok")


def run(subjects=None, conditions=None):
    subjects = subjects or {"11": dict(SUBJECT), "13": dict(SUBJECT)}
    return dict(estimator="hr_physnet_v2", subjects=subjects,
                mean_mae=sum(row["mae"] for row in subjects.values()) / len(subjects),
                conditions=json.loads(json.dumps(conditions or CONDITIONS)))


def baseline(tmp_path, record=None, **changes):
    stored = dict(record or run(), format=check.BASELINE_FORMAT)
    stored.update(changes)
    path = tmp_path / "ubfc_baseline_hr_physnet_v2.json"
    path.write_text(json.dumps(stored), encoding="utf-8")
    return path


def test_no_baseline_and_another_models_baseline_are_not_comparable(tmp_path, capsys):
    assert check.compare(run(), tmp_path / "absent.json") == 2
    assert "NO BASELINE" in capsys.readouterr().out
    assert check.compare(run(), baseline(tmp_path, estimator="hr_spectral")) == 2
    assert "NOT COMPARABLE" in capsys.readouterr().out


def test_a_run_equal_to_its_baseline_passes(tmp_path, capsys):
    assert check.compare(run(), baseline(tmp_path)) == 0
    assert "PASS" in capsys.readouterr().out


@pytest.mark.parametrize("field, tolerance", [
    ("mae", check.TOLERANCE_BPM), ("value", check.TOLERANCE_BPM),
    ("usable_fraction", check.TOLERANCE_FRACTION), ("effective_fps", check.TOLERANCE_FPS),
    ("motion_px", check.TOLERANCE_MOTION_PX)])
def test_a_value_passes_within_its_tolerance_and_fails_beyond_it(tmp_path, field, tolerance):
    stored = baseline(tmp_path)
    near, far = run(), run()
    near["subjects"]["11"][field] += 0.9 * tolerance
    far["subjects"]["11"][field] += 1.5 * tolerance
    assert check.compare(near, stored) == 0
    assert check.compare(far, stored) == 1


@pytest.mark.parametrize("field, changed", [("status", "unstable"), ("n_frames", 1799),
                                            ("verdict", "warn")])
def test_a_field_compared_exactly_fails_on_any_change(tmp_path, field, changed):
    moved = run()
    moved["subjects"]["13"][field] = changed
    assert check.compare(moved, baseline(tmp_path)) == 1


def test_nan_matches_only_nan(tmp_path):
    record = run()
    record["subjects"]["11"]["value"] = math.nan
    stored = baseline(tmp_path, record=record)
    assert check.compare(record, stored) == 0
    assert check.compare(run(), stored) == 1


def test_a_field_the_baseline_lacks_is_not_compared(tmp_path):
    older = run()
    for row in older["subjects"].values():
        del row["motion_px"]
    moved = run()
    moved["subjects"]["11"]["motion_px"] = 9.9
    assert check.compare(moved, baseline(tmp_path, record=older)) == 0


@pytest.mark.parametrize("key, value", [
    ("config", {"CLIP_LEN": 128, "TRAIN_ASPECT_RANGE": [1.2, 1.9]}),
    ("face_model_sha256", "e" * 64), ("weights_sha256", "v" * 64)])
def test_a_certified_condition_that_changed_fails_the_check(tmp_path, capsys, key, value):
    assert check.compare(run(conditions=dict(CONDITIONS, **{key: value})), baseline(tmp_path)) == 1
    assert "CHANGED SINCE THE BASELINE" in capsys.readouterr().out


@pytest.mark.parametrize("key, value", [
    ("versions", {"python": "3.14.8", "torch": "2.14.0"}), ("capture_code_sha256", "d" * 64)])
def test_a_change_with_no_effect_on_the_figures_only_adds_a_note(tmp_path, capsys, key, value):
    assert check.compare(run(conditions=dict(CONDITIONS, **{key: value})), baseline(tmp_path)) == 0
    out = capsys.readouterr().out
    assert "PASS" in out and "note" in out


def test_a_subject_the_baseline_lacks_makes_the_run_not_comparable(tmp_path, capsys):
    extra = run()
    extra["subjects"]["47"] = dict(SUBJECT)
    assert check.compare(extra, baseline(tmp_path)) == 2
    assert "baseline has no subject47" in capsys.readouterr().out


def test_a_subset_is_compared_subject_by_subject(tmp_path, capsys):
    assert check.compare(run(subjects={"11": dict(SUBJECT)}), baseline(tmp_path)) == 0
    assert "comparing per subject only" in capsys.readouterr().out


def test_an_older_baseline_is_not_comparable_and_its_conditions_are_not_read(tmp_path, capsys):
    assert check.compare(run(), baseline(tmp_path, format=1, conditions={})) == 2
    assert "predates the capture-path fields" in capsys.readouterr().out


def test_conditions_record_the_settings_and_hash_the_files_behind_a_reading(tmp_path,
                                                                            monkeypatch):
    face, weights = tmp_path / "face.task", tmp_path / "weights.zip"
    face.write_bytes(b"face model")
    weights.write_bytes(b"weights")
    monkeypatch.setattr(config, "MP_MODEL", face)
    recorded = check.conditions(SimpleNamespace(checkpoint=weights))
    assert recorded["face_model_sha256"] == hashlib.sha256(b"face model").hexdigest()
    assert recorded["weights_sha256"] == hashlib.sha256(b"weights").hexdigest()
    settings = recorded["config"]
    # Paths differ between machines, and runtime-only settings never reach a reading.
    assert "MP_MODEL" not in settings and "PHYSNET_CKPT" not in settings
    assert not set(check.RUNTIME_ONLY) & set(settings)
    assert settings["CLIP_LEN"] == config.CLIP_LEN
    assert settings["TRAIN_ASPECT_RANGE"] == list(config.TRAIN_ASPECT_RANGE)
    assert len(recorded["capture_code_sha256"]) == 64


def test_no_weights_are_recorded_for_an_estimator_without_a_checkpoint(tmp_path, monkeypatch):
    face = tmp_path / "face.task"
    face.write_bytes(b"face model")
    monkeypatch.setattr(config, "MP_MODEL", face)
    assert check.conditions(SimpleNamespace())["weights_sha256"] is None


def test_condition_changes_name_each_nested_difference():
    was = {"config": {"A": 1, "B": 2}, "face_model_sha256": "a" * 64}
    now = {"config": {"A": 1, "B": 3, "C": 4}, "face_model_sha256": "b" * 64}
    assert check.condition_changes(was, now) == [
        "config.B: 2 -> 3", "config.C: None -> 4",
        f"face_model_sha256: {'a' * 12}... -> {'b' * 12}..."]