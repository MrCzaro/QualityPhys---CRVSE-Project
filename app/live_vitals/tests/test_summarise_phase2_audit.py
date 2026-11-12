"""The aggregate of the Phase-2 audit's window file: which windows count, which subjects a
correction is fitted on, and what is written. The rows are synthetic."""
import csv
import json

import pytest

from app.live_vitals.scripts import summarise_phase2_audit as audit
from app.live_vitals.scripts.bench_outputs import file_sha256

COLUMNS = ("dataset", "split", "subject_id", "recording_id", "start_s", "preprocessing_mode",
           "simulated_fps", "preprocessing_status", "model_hr", "target_hr_mean")
STORED, SIM_20 = "stored_reference", "training_buffer_sim_20fps"


def window(subject, start, mode, model, target, dataset="mcd_rppg", split="test", status="ok"):
    return dict(dataset=dataset, split=split, subject_id=subject, recording_id="before",
                start_s=str(start), preprocessing_mode=mode,
                simulated_fps="20" if mode == SIM_20 else "", preprocessing_status=status,
                model_hr=str(model), target_hr_mean=str(target))


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_a_window_counts_only_where_every_mode_read_it(tmp_path):
    # b/0 failed at 20 Hz, so it leaves the stored mode's figures too.
    path = write(tmp_path / "windows.csv", [
        window("a", 0, STORED, 70, 60), window("a", 8, STORED, 90, 80),
        window("b", 0, STORED, 200, 70),
        window("a", 0, SIM_20, 75, 60), window("a", 8, SIM_20, 85, 80),
        window("b", 0, SIM_20, 70, 70, status="failed")])
    block = audit.tracking(path, "test", None)
    assert block["windows"] == 2
    assert sorted(block["modes"]) == [STORED, f"{SIM_20} @ 20 Hz"]
    stored, sim = block["modes"][STORED], block["modes"][f"{SIM_20} @ 20 Hz"]
    assert (stored["n"], stored["slope"], stored["model_mae"]) == (2, pytest.approx(1.0), 10.0)
    assert (sim["slope"], sim["model_mae"]) == (pytest.approx(0.5), 10.0)
    assert stored["pearson_r"] == pytest.approx(1.0)


def test_the_still_scope_leaves_ecg_fitness_out_and_a_split_keeps_its_own_windows(tmp_path):
    path = write(tmp_path / "windows.csv", [
        window("a", 0, STORED, 70, 60), window("a", 8, STORED, 90, 80),
        window("e", 0, STORED, 100, 150, dataset="ecg_fitness"),
        window("t", 0, STORED, 80, 85, split="train")])
    assert audit.tracking(path, "test", None)["windows"] == 3
    assert audit.tracking(path, "test", audit.STILL)["windows"] == 2
    assert audit.tracking(path, "all", audit.STILL)["windows"] == 3
    assert audit.tracking(path, "all", None)["windows"] == 4


def test_a_correction_is_fitted_on_the_still_training_subjects_only(tmp_path):
    # Training predictions lie on 50 + 0.5 x reference, 10 bpm high on average; ECG-Fitness's
    # training window would pull the line if it were used.
    path = write(tmp_path / "windows.csv", [
        window("t1", 0, SIM_20, 80, 60, split="train"),
        window("t2", 0, SIM_20, 90, 80, split="train"),
        window("t3", 0, SIM_20, 100, 100, split="train"),
        window("e", 0, SIM_20, 60, 150, dataset="ecg_fitness", split="train"),
        window("a", 0, SIM_20, 85, 70), window("b", 0, SIM_20, 95, 90)])
    block = audit.calibration(path, SIM_20)
    assert block["fit"]["intercept"] == pytest.approx(50.0)
    assert block["fit"]["slope"] == pytest.approx(0.5)
    assert block["fit"]["bias"] == pytest.approx(10.0)
    assert sorted(block["splits"]) == ["test", "train"]
    test = block["splits"]["test"]
    assert (test["none"]["mae"], test["none"]["bias"]) == (pytest.approx(10.0), pytest.approx(10.0))
    assert (test["offset"]["mae"], test["offset"]["bias"]) == (pytest.approx(5.0),
                                                              pytest.approx(0.0))
    assert test["linear"]["mae"] == pytest.approx(0.0)
    assert test["linear"]["slope"] == pytest.approx(1.0)
    assert audit.calibration(path, "training_buffer_source_fps") is None


def test_the_summary_is_written_with_its_source_and_names_it(tmp_path):
    source = write(tmp_path / "windows.csv", [
        window("a", 0, STORED, 70, 60), window("a", 8, STORED, 90, 80),
        window("t", 0, SIM_20, 80, 60, split="train"),
        window("u", 0, SIM_20, 90, 80, split="train")])
    assert audit.main(["--input-csv", str(source), "--out-dir", str(tmp_path / "out")]) == 0
    summary = json.loads((tmp_path / "out" / "summary_audit.json").read_text(encoding="utf-8"))
    assert summary["source"] == dict(file="windows.csv", rows=4, sha256=file_sha256(source))
    assert summary["tracking"]["test"]["still"]["windows"] == 2
    assert summary["calibration"][SIM_20]["fit"]["n"] == 2
    assert summary["provenance"]["weights"] is None


def test_nothing_is_written_without_the_window_file(tmp_path):
    assert audit.main(["--input-csv", str(tmp_path / "absent.csv"),
                       "--out-dir", str(tmp_path / "out")]) == 2
    assert not (tmp_path / "out").exists()