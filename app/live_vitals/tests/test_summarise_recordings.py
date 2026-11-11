"""The aggregates of the evaluations' per-recording and per-window files: what is counted, what
is averaged, and which files are read. The rows are synthetic."""
import csv
import json
import math

import pytest

from app.live_vitals.scripts import summarise_recordings as sr
from app.live_vitals.scripts.bench_outputs import file_sha256


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def vv(status, error="", fitzpatrick="2", site="MOL/RING"):
    return dict(recording="r", status=status, error_vs_reference=error, fitzpatrick=fitzpatrick,
                site_group=site)


def ecg(activity, status="capture_rejected", reported="False", primary="True", hr="80.0",
        **verdicts):
    gates = {f"{gate}_verdict": verdicts.get(gate, "ACCEPT") for gate in sr.GATES}
    return dict(recording="r", activity=activity, primary=primary, reported=reported,
                status=status, ref_hr_median=hr, **gates)


def test_only_reported_readings_with_a_reference_enter_the_mean_error():
    row = sr.reporting([vv("ok", "1.0"), vv("ok", "-3.0"), vv("ok", ""),
                        vv("insufficient_quality", "9.0")])
    assert (row["recordings"], row["reported"], row["with_reference"]) == (4, 3, 2)
    assert row["reported_share"] == 0.75
    assert row["mean_abs_error"] == 2.0


def test_a_group_without_a_reported_reading_has_no_mean_error():
    row = sr.reporting([vv("insufficient_quality")])
    assert row["reported"] == 0 and math.isnan(row["mean_abs_error"])


def test_vitalvideos_is_grouped_by_status_skin_type_and_site():
    rows = [vv("ok", "0.5", "1", "MOL/RING"), vv("ok", "1.5", "6", "CH*"),
            vv("insufficient_quality", "", "6", "CH*")]
    summary = sr.summarise_vitalvideos(rows)
    assert summary["by_status"]["ok"]["mean_abs_error"] == 1.0
    assert summary["by_fitzpatrick"]["6"]["reported_share"] == 0.5
    assert summary["by_site"]["CH*"]["recordings"] == 2
    assert summary["by_site"]["MOL/RING"]["reported"] == 1


def test_a_recording_two_gates_refused_counts_under_both():
    summary = sr.summarise_ecg_fitness([ecg("05", motion="REJECT", face="REJECT"),
                                        ecg("06", motion="REJECT")])
    group = summary["by_activity_group"]["05/06"]
    assert group["refused_by"] == dict(framing=0, rate=0, motion=2, face=1)
    assert group["statuses"] == {"capture_rejected": 2}


def test_only_the_primary_set_is_counted():
    summary = sr.summarise_ecg_fitness([ecg("02", motion="REJECT"),
                                        ecg("02", motion="REJECT", primary="False")])
    assert summary["recordings"] == 1
    assert summary["by_activity_group"]["02/04"]["refused_by"]["motion"] == 1


def test_the_fast_set_lies_strictly_above_the_threshold_and_names_every_activity():
    rows = [ecg("04", hr="120.0"), ecg("05", hr="120.5", motion="REJECT"),
            ecg("01", hr="135.0", status="insufficient_quality"), ecg("03", hr="")]
    fast = sr.summarise_ecg_fitness(rows)["above"]
    assert fast["recordings"] == 2
    assert fast["by_activity"] == {"01": 1, "03": 0, "04": 0, "05": 1}
    assert fast["statuses"] == {"capture_rejected": 1, "insufficient_quality": 1}


def test_the_summary_is_written_beside_its_source_and_names_it(tmp_path):
    source = write_rows(tmp_path / "recordings_hr_physnet_v2.csv",
                        [vv("ok", "0.25"), vv("unstable", "2.0", "5")])
    assert sr.main(["vitalvideos", "--eval-dir", str(tmp_path)]) == 0
    summary = json.loads((tmp_path / "summary_reporting_hr_physnet_v2.json")
                         .read_text(encoding="utf-8"))
    assert summary["source"] == dict(file=source.name, rows=2, sha256=file_sha256(source))
    assert summary["by_fitzpatrick"]["5"]["mean_abs_error"] == 2.0
    assert summary["provenance"]["weights"] is None


def test_a_subset_runs_rows_are_never_aggregated(tmp_path):
    write_rows(tmp_path / "recordings_hr_physnet_v2_limit3.csv", [ecg("01")])
    assert sr.main(["ecg-fitness", "--eval-dir", str(tmp_path)]) == 2
    assert not list(tmp_path.glob("summary_*"))


def window(recording, start, pred, task="T1", primary="True", ref=70.0):
    return dict(recording=recording, task=task, start=str(start), ref_hr=str(ref),
                pred_hr=str(pred), primary=primary)


def test_a_shared_miss_is_both_estimators_close_together_and_far_off():
    # Errors against 70 bpm: a/0 25 and 28 and a/160 26 and 29, shared misses in one recording;
    # a/80 25 and 40, too far apart; b/0 25 and 2, POS right; b/80 2 and 1; d/0 22 and 18, close
    # but POS within 20. b/160 has no POS reading, and c is not T1 primary.
    model = [window("a", 0, 95), window("a", 80, 95), window("a", 160, 96), window("b", 0, 95),
             window("b", 80, 72), window("b", 160, 75), window("d", 0, 92),
             window("c", 0, 95, task="T2"), window("c", 80, 95, primary="False")]
    cross = [window("a", 0, 98), window("a", 80, 110), window("a", 160, 99), window("b", 0, 72),
             window("b", 80, 71), window("b", 160, "nan"), window("d", 0, 88),
             window("c", 0, 98, task="T2"), window("c", 80, 98, primary="False")]
    summary = sr.summarise_shared_misses(model, cross)
    assert summary["windows"] == 6
    assert summary["shared_misses"] == dict(windows=2, share=pytest.approx(2 / 6), recordings=1)
    estimator = summary["estimators"]["estimator"]
    cross_check = summary["estimators"]["cross_check"]
    assert estimator["error_in_shared_misses"] == 25.5
    assert cross_check["error_in_shared_misses"] == 28.5
    assert estimator["bias"] == pytest.approx(125 / 6)
    assert estimator["bias_without_shared_misses"] == pytest.approx(74 / 4)
    assert cross_check["bias_without_shared_misses"] == pytest.approx(61 / 4)


def test_the_shared_misses_summary_names_both_files(tmp_path):
    files = [write_rows(tmp_path / "windows_hr_physnet_v2.csv",
                        [window("a", 0, 95), window("a", 80, 72)]),
             write_rows(tmp_path / "windows_hr_spectral.csv",
                        [window("a", 0, 97), window("a", 80, 71)])]
    assert sr.main(["ubfc-phys", "--eval-dir", str(tmp_path)]) == 0
    summary = json.loads((tmp_path / "summary_shared_misses_hr_physnet_v2.json")
                         .read_text(encoding="utf-8"))
    assert summary["sources"] == [dict(file=path.name, rows=2, sha256=file_sha256(path))
                                  for path in files]
    assert "source" not in summary and summary["shared_misses"]["windows"] == 1


def test_no_shared_misses_without_the_cross_checks_windows(tmp_path):
    write_rows(tmp_path / "windows_hr_physnet_v2.csv", [window("a", 0, 95)])
    assert sr.main(["ubfc-phys", "--eval-dir", str(tmp_path)]) == 2
    assert not list(tmp_path.glob("summary_*"))