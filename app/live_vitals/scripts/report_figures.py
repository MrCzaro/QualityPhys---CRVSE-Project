"""The technical report's two charts, drawn from committed summaries only.

docs/technical_report.md shows two charts, written here as SVG to docs/images/report/:

  vitalvideos_skin_type.svg  VitalVideos-WW by Fitzpatrick skin type: the share of recordings
                             PhysNet v2 and POS report, and the mean absolute error of the
                             reported readings that have a reference
  ecg_fitness_activity.svg   ECG-Fitness's primary set by activity: recordings refused at capture,
                             withheld for too few clean windows, and reported within 10 bpm of the
                             ECG reference or more than 10 bpm off

Each chart records, as its Dublin Core source, the SHA-256 of the values it was drawn from, so a
test can tell when a chart has fallen behind the committed summaries. With the same matplotlib,
every run writes the same bytes.

Usage:
    python -m app.live_vitals.scripts.report_figures [--out-dir DIR]
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import matplotlib
from matplotlib.figure import Figure
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as Outline

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = REPO_ROOT / "docs" / "images" / "report"

VITALVIDEOS = {"PhysNet v2": "Data/vitalvideos_eval/summary_reporting_hr_physnet_v2.json",
               "POS": "Data/vitalvideos_eval/summary_reporting_hr_spectral.json"}
ECG_FITNESS = "Data/ecg_fitness_eval/summary_hr_physnet_v2.json"
ECG_FITNESS_REFUSALS = "Data/ecg_fitness_eval/summary_refusals_hr_physnet_v2.json"
# ECG-Fitness's activities in pairs, without and with a halogen lamp for speaking and rowing.
ACTIVITIES = {"01/03": "Speaking", "02/04": "Rowing", "05/06": "Bike and elliptical"}
OUTCOMES = {"refused_at_capture": "Refused at capture",
            "withheld": "Withheld: too few clean windows",
            "reported_within_10": "Reported, within 10 bpm",
            "reported_off_by_more_than_10": "Reported, more than 10 bpm off"}

# Categorical slots in fixed order, validated on a white ground: the four pass the adjacent CVD
# and normal-vision checks; the third and fourth sit below 3:1 contrast, so every chart that uses
# them labels its marks and the report gives their values in text.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
ON_SERIES = ("#ffffff", "#ffffff", "#ffffff", "#0b0b0b")
INK, INK_SECONDARY, INK_MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE, GROUND = "#e1e0d9", "#c3c2b7", "#ffffff"
RADIUS, GAP, BAR = 3.0, 2.0, 18.0   # points: a mark's rounded data end, the gap between touching
                                    # marks, and a bar's thickness
STYLE = {"svg.hashsalt": "crvse-report", "font.family": "DejaVu Sans", "font.size": 8.5}
DIGIT = 0.64                         # a digit's width in DejaVu Sans, in ems
K = 0.5523                           # control-point factor: a quarter circle as one cubic Bezier


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def skin_type_values(repo=REPO_ROOT):
    """Per estimator and Fitzpatrick type: recordings, the share reported, the reported readings
    with a reference, and their mean absolute error."""
    values = {}
    for estimator, path in VITALVIDEOS.items():
        types = read(Path(repo) / path)["by_fitzpatrick"]
        values[estimator] = {
            skin: {key: types[skin][key]
                   for key in ("recordings", "reported_share", "with_reference", "mean_abs_error")}
            for skin in sorted(types, key=int)}
    return values


def ecg_fitness_values(repo=REPO_ROOT):
    """Per activity pair of the primary set: the recordings, and how many end in each outcome."""
    groups = read(Path(repo) / ECG_FITNESS_REFUSALS)["by_activity_group"]
    off = read(Path(repo) / ECG_FITNESS)["supplementary_not_preregistered"][
        "recordings_reported_off_by_more_than_10_bpm"]
    values = {}
    for pair in ACTIVITIES:
        group, codes = groups[pair], pair.split("/")
        reported = sum(off[code]["n_reported"] for code in codes)
        wrong = sum(off[code]["n_off_by_more_than_10"] for code in codes)
        if reported != group["reported"]:
            raise ValueError(f"{pair}: the two summaries disagree on the recordings reported "
                             f"({reported} against {group['reported']})")
        counts = dict(refused_at_capture=group["statuses"].get("capture_rejected", 0),
                      withheld=group["statuses"].get("insufficient_quality", 0),
                      reported_within_10=reported - wrong,
                      reported_off_by_more_than_10=wrong)
        if sum(counts.values()) != group["recordings"]:
            raise ValueError(f"{pair}: the outcomes add up to {sum(counts.values())}, not "
                             f"{group['recordings']} recordings")
        values[pair] = dict(recordings=group["recordings"], **counts)
    return values


def digest(values):
    """The SHA-256 a chart records of the values it was drawn from."""
    text = json.dumps(values, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def recorded_digest(svg):
    """The digest an SVG chart records as its source, or None."""
    found = re.findall(r"<dc:source>sha256:([0-9a-f]{64})</dc:source>", svg)
    return found[0] if len(found) == 1 else None


def points_per_unit(ax):
    """Points per data unit along x and y, from the axes' fixed place and limits."""
    width, height = ax.figure.get_size_inches()
    box = ax.get_position()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    return box.width * width * 72 / abs(x1 - x0), box.height * height * 72 / abs(y1 - y0)


def fits(width_pt, text):
    """Whether a label fits inside a mark this wide, with padding on both sides."""
    return width_pt >= len(text) * DIGIT * STYLE["font.size"] + 6


def column(ax, left, right, top, colour):
    """A column from the baseline up to `top`, its top corners rounded."""
    if top <= 0:
        return
    px, py = points_per_unit(ax)
    rx, ry = min(RADIUS / px, (right - left) / 2), min(RADIUS / py, top)
    vertices = [(left, 0), (left, top - ry), (left, top - ry + K * ry), (left + rx - K * rx, top),
                (left + rx, top), (right - rx, top), (right - rx + K * rx, top),
                (right, top - ry + K * ry), (right, top - ry), (right, 0), (left, 0)]
    codes = [Outline.MOVETO, Outline.LINETO, Outline.CURVE4, Outline.CURVE4, Outline.CURVE4,
             Outline.LINETO, Outline.CURVE4, Outline.CURVE4, Outline.CURVE4, Outline.LINETO,
             Outline.CLOSEPOLY]
    ax.add_patch(PathPatch(Outline(vertices, codes), facecolor=colour, edgecolor="none", lw=0))


def segment(ax, left, right, row, colour, data_end):
    """One part of a horizontal stacked bar; the bar's last part has its right end rounded."""
    px, py = points_per_unit(ax)
    half = BAR / py / 2
    bottom, top = row - half, row + half
    if not data_end:
        vertices = [(left, bottom), (right, bottom), (right, top), (left, top), (left, bottom)]
        codes = [Outline.MOVETO, Outline.LINETO, Outline.LINETO, Outline.LINETO, Outline.CLOSEPOLY]
    else:
        rx, ry = min(RADIUS / px, right - left), min(RADIUS / py, half)
        vertices = [(left, bottom), (right - rx, bottom), (right - rx + K * rx, bottom),
                    (right, bottom + ry - K * ry), (right, bottom + ry), (right, top - ry),
                    (right, top - ry + K * ry), (right - rx + K * rx, top), (right - rx, top),
                    (left, top), (left, bottom)]
        codes = [Outline.MOVETO, Outline.LINETO, Outline.CURVE4, Outline.CURVE4, Outline.CURVE4,
                 Outline.LINETO, Outline.CURVE4, Outline.CURVE4, Outline.CURVE4, Outline.LINETO,
                 Outline.CLOSEPOLY]
    ax.add_patch(PathPatch(Outline(vertices, codes), facecolor=colour, edgecolor="none", lw=0))


def plain_axes(ax, grid_axis):
    """A hairline grid behind the marks, no frame, and tick labels without tick marks."""
    ax.set_facecolor(GROUND)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    getattr(ax, f"{grid_axis}axis").grid(True, color=GRID, linewidth=0.75)
    ax.tick_params(length=0, labelsize=STYLE["font.size"])


def legend(fig, labels, colours, left, columns):
    """Square swatches and their names along the top of the chart, in secondary ink."""
    handles = [Patch(facecolor=colour, edgecolor="none") for colour in colours]
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(left, 0.985), ncol=columns,
               frameon=False, handlelength=1.0, handleheight=1.0, handletextpad=0.5,
               columnspacing=1.8, fontsize=9, labelcolor=INK_SECONDARY, borderaxespad=0)


def draw_skin_type(values):
    estimators = list(values)
    types = list(values[estimators[0]])
    fig = Figure(figsize=(8.0, 3.1), facecolor=GROUND)
    panels = (("reported_share", 100, "Recordings reported", (0, 105), (0, 25, 50, 75, 100),
               "{:.0f}%"),
              ("mean_abs_error", 1, "Mean absolute error, bpm",
               (0, 2.5), (0, 0.5, 1.0, 1.5, 2.0, 2.5), "{:.1f}"))
    for place, (key, scale, title, limits, ticks, form) in enumerate(panels):
        ax = fig.add_axes([0.075 + 0.495 * place, 0.2, 0.40, 0.56])
        plain_axes(ax, "y")
        ax.set_xlim(0.4, len(types) + 0.6)
        ax.set_ylim(*limits)
        ax.axhline(0, color=BASELINE, linewidth=0.75, zorder=0.6)
        px, _ = points_per_unit(ax)
        width, gap = 0.34, GAP / px
        for place_x, skin in enumerate(types, start=1):
            for side, (estimator, colour) in enumerate(zip(estimators, SERIES)):
                left = place_x - gap / 2 - width if side == 0 else place_x + gap / 2
                height = values[estimator][skin][key] * scale
                column(ax, left, left + width, height, colour)
                if skin == types[-1]:
                    ax.text(left + width / 2, height + (limits[1] - limits[0]) * 0.025,
                            form.format(height), ha="center", va="bottom", color=INK,
                            fontsize=STYLE["font.size"])
        ax.set_yticks(ticks)
        ax.set_yticklabels([form.format(tick) for tick in ticks], color=INK_MUTED)
        ax.set_xticks(range(1, len(types) + 1))
        ax.set_xticklabels([f"{skin} ({values[estimators[0]][skin]['recordings']})"
                            for skin in types], color=INK_SECONDARY)
        ax.set_xlabel("Fitzpatrick skin type (recordings)", color=INK_SECONDARY, labelpad=6)
        ax.set_title(title, loc="left", color=INK, fontsize=9.5, pad=8)
    legend(fig, estimators, SERIES[:len(estimators)], 0.075, len(estimators))
    return fig


def draw_ecg_fitness(values):
    pairs = list(values)
    fig = Figure(figsize=(8.0, 2.5), facecolor=GROUND)
    ax = fig.add_axes([0.205, 0.2, 0.755, 0.52])
    plain_axes(ax, "x")
    ax.set_xlim(0, 35)
    ax.set_ylim(len(pairs) - 0.5, -0.5)
    ax.axvline(0, color=BASELINE, linewidth=0.75, zorder=0.6)
    px, _ = points_per_unit(ax)
    gap = GAP / px
    for row, pair in enumerate(pairs):
        parts = [(index, values[pair][key]) for index, key in enumerate(OUTCOMES)
                 if values[pair][key] > 0]
        start = 0
        for order, (index, count) in enumerate(parts):
            last = order == len(parts) - 1
            left = start + (gap / 2 if order > 0 else 0)
            right = start + count - (0 if last else gap / 2)
            segment(ax, left, right, row, SERIES[index], data_end=last)
            label = str(count)
            if fits((right - left) * px, label):
                ax.text((left + right) / 2, row, label, ha="center", va="center",
                        color=ON_SERIES[index], fontsize=STYLE["font.size"])
            elif last:
                ax.text(right + 4 / px, row, label, ha="left", va="center", color=INK,
                        fontsize=STYLE["font.size"])
            start += count
    ax.set_yticks(range(len(pairs)))
    ax.set_yticklabels([f"{ACTIVITIES[pair]} ({values[pair]['recordings']})" for pair in pairs],
                       color=INK_SECONDARY)
    ax.set_xticks((0, 10, 20, 30))
    ax.set_xticklabels(("0", "10", "20", "30"), color=INK_MUTED)
    ax.set_xlabel("Recordings", color=INK_SECONDARY, labelpad=6)
    legend(fig, list(OUTCOMES.values()), SERIES, 0.205, 2)
    return fig


FIGURES = {
    "vitalvideos_skin_type.svg": ("VitalVideos-WW by Fitzpatrick skin type", skin_type_values,
                                  draw_skin_type),
    "ecg_fitness_activity.svg": ("ECG-Fitness by activity", ecg_fitness_values,
                                 draw_ecg_fitness),
}


def write(name, out_dir, repo=REPO_ROOT):
    """Draws one chart from the summaries in `repo` and writes it to `out_dir` as SVG."""
    title, values_of, draw = FIGURES[name]
    values = values_of(repo)
    path = Path(out_dir) / name
    with matplotlib.rc_context(STYLE):
        fig = draw(values)
        fig.savefig(path, format="svg", facecolor=GROUND,
                    metadata={"Title": title, "Source": f"sha256:{digest(values)}", "Date": None,
                              "Description": "Drawn by app/live_vitals/scripts/report_figures.py"})
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in FIGURES:
        path = write(name, args.out_dir)
        recorded = recorded_digest(path.read_text(encoding="utf-8"))
        print(f"written: {path} (values sha256 {recorded})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())