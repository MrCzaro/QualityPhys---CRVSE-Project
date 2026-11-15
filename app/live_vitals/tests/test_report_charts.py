"""The technical report's committed charts, held to the committed summaries they are drawn from.

Each chart records the SHA-256 of the values it was drawn from. When a summary changes, these
tests fail until app/live_vitals/scripts/report_figures.py has drawn the chart again.
"""
import pytest

from app.live_vitals.scripts import report_figures as figures


@pytest.mark.parametrize("name", list(figures.FIGURES))
def test_each_committed_chart_is_drawn_from_the_current_summaries(name):
    path = figures.OUT_DIR / name
    assert path.is_file(), f"{name} is missing from {figures.OUT_DIR}"
    _, values_of, _ = figures.FIGURES[name]
    recorded = figures.recorded_digest(path.read_text(encoding="utf-8"))
    assert recorded == figures.digest(values_of()), f"{name} was drawn from other values"