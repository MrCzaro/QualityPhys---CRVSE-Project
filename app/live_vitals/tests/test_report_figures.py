"""The report's chart script: the values it reads, the checks on them, and the SVG it writes.
The summaries are synthetic, except in the last test, which reads the committed ones."""
import json
import re

import pytest

from app.live_vitals.scripts import report_figures as figures


def write_json(root, relative, data):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def outcome(reported, wrong):
    return dict(n_reported=reported, n_off_by_more_than_10=wrong,
                n_ok_status_off_by_more_than_10=0)


def synthetic(root, rowing_reported=1, rowing_statuses=None):
    """A repository holding the four summaries the charts read, with made-up figures."""
    for offset, path in enumerate(figures.VITALVIDEOS.values()):
        write_json(root, path, {"by_fitzpatrick": {
            str(skin): dict(recordings=10 * skin, reported=10 * skin - skin,
                            reported_share=0.9 - 0.1 * offset, with_reference=9 * skin,
                            mean_abs_error=0.1 * skin + offset)
            for skin in (6, 1, 5, 2, 4, 3)}})
    write_json(root, figures.ECG_FITNESS_REFUSALS, {"by_activity_group": {
        "01/03": dict(recordings=10, reported=5, statuses=dict(
            capture_rejected=2, insufficient_quality=3, degraded_capture=1, ok=4)),
        "02/04": dict(recordings=6, reported=rowing_reported, statuses=rowing_statuses or dict(
            capture_rejected=4, insufficient_quality=1, ok=1)),
        "05/06": dict(recordings=7, reported=0, statuses=dict(capture_rejected=7))}})
    write_json(root, figures.ECG_FITNESS, {"supplementary_not_preregistered": {
        "recordings_reported_off_by_more_than_10_bpm": {
            "01": outcome(3, 1), "02": outcome(1, 1), "03": outcome(2, 0),
            "04": outcome(0, 0), "05": outcome(0, 0), "06": outcome(0, 0)}}})
    return root


def test_skin_type_values_are_read_per_estimator_and_type_in_order(tmp_path):
    values = figures.skin_type_values(synthetic(tmp_path))
    assert list(values) == ["PhysNet v2", "POS"]
    assert list(values["POS"]) == ["1", "2", "3", "4", "5", "6"]
    assert values["POS"]["6"] == dict(recordings=60, reported_share=pytest.approx(0.8),
                                      with_reference=54, mean_abs_error=pytest.approx(1.6))


def test_ecg_fitness_outcomes_are_counted_per_activity_pair(tmp_path):
    values = figures.ecg_fitness_values(synthetic(tmp_path))
    assert values == {
        "01/03": dict(recordings=10, refused_at_capture=2, withheld=3, reported_within_10=4,
                      reported_off_by_more_than_10=1),
        "02/04": dict(recordings=6, refused_at_capture=4, withheld=1, reported_within_10=0,
                      reported_off_by_more_than_10=1),
        "05/06": dict(recordings=7, refused_at_capture=7, withheld=0, reported_within_10=0,
                      reported_off_by_more_than_10=0)}


def test_summaries_that_disagree_on_the_recordings_reported_are_refused(tmp_path):
    with pytest.raises(ValueError, match="disagree"):
        figures.ecg_fitness_values(synthetic(tmp_path, rowing_reported=2))


def test_outcomes_that_miss_a_recording_are_refused(tmp_path):
    statuses = dict(capture_rejected=3, insufficient_quality=1, ok=1)
    with pytest.raises(ValueError, match="add up"):
        figures.ecg_fitness_values(synthetic(tmp_path, rowing_statuses=statuses))


def test_the_digest_follows_every_value_and_ignores_key_order(tmp_path):
    values = figures.skin_type_values(synthetic(tmp_path))
    reordered = {name: {skin: dict(reversed(list(fields.items())))
                        for skin, fields in reversed(list(types.items()))}
                 for name, types in values.items()}
    assert figures.digest(reordered) == figures.digest(values)
    values["POS"]["6"]["mean_abs_error"] += 0.001
    assert figures.digest(values) != figures.digest(reordered)


@pytest.mark.parametrize("name", list(figures.FIGURES))
def test_a_chart_records_the_digest_of_its_values_on_a_white_ground(tmp_path, name):
    repo = synthetic(tmp_path / "repo")
    (tmp_path / "out").mkdir()
    svg = figures.write(name, tmp_path / "out", repo=repo).read_text(encoding="utf-8")
    _, values_of, _ = figures.FIGURES[name]
    assert figures.recorded_digest(svg) == figures.digest(values_of(repo))
    assert re.search(r'<g id="patch_1">\s*<path d="[^"]*" style="fill: #ffffff"/>', svg)


@pytest.mark.parametrize("name", list(figures.FIGURES))
def test_a_chart_is_written_byte_for_byte_alike_each_time(tmp_path, name):
    repo = synthetic(tmp_path / "repo")
    runs = []
    for run in ("a", "b"):
        (tmp_path / run).mkdir()
        runs.append(figures.write(name, tmp_path / run, repo=repo).read_bytes())
    assert runs[0] == runs[1]


def test_recorded_digest_wants_exactly_one_source():
    source = "<dc:source>sha256:" + "a" * 64 + "</dc:source>"
    assert figures.recorded_digest(source) == "a" * 64
    assert figures.recorded_digest("<svg></svg>") is None
    assert figures.recorded_digest(source * 2) is None


def test_main_draws_both_charts_from_the_committed_summaries(tmp_path):
    assert figures.main(["--out-dir", str(tmp_path)]) == 0
    for name, (_, values_of, _) in figures.FIGURES.items():
        svg = (tmp_path / name).read_text(encoding="utf-8")
        assert figures.recorded_digest(svg) == figures.digest(values_of())