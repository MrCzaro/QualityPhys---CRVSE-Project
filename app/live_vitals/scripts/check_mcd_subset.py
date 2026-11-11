"""Heart-rate estimators on the local MCD-rPPG subset, through the app's capture path.

Each video goes through crops_from_video and its gates, then through the registered
estimators, and per-window heart rate is scored against the dataset's per-frame PPG read
out over the same windows, paired by start frame.

The frame rate is the PPG clock's average: frame rows over the span of the recording's
.PW file. The AVI timestamps only repeat the rate the container claims, which is 24 fps on
three recordings filmed at about 29.7, so the rate the app measures from them cannot be
used. The estimators and the reference both read the clock; the capture gates keep the
app's own view. Where the claimed rate is more than 2% from the clock, each estimator also
runs at the claimed rate, which is what the app would have read.

A capture the gates refuse counts as not reporting: no estimator runs on it and it adds
no windows. The two analysis sets are the ones check_ubfc_phys.py fixed, both decided by
the reference alone:

- primary: windows kept by the reference's own gating, within recordings whose reference
  yields a reading;
- sensitivity: every window with a finite reference reading.

The run stops if a video's frames differ from the rows of its reference, or if a clock
falls outside 28-31 fps: the pairing or the time base would not be what the figures assume.

Usage:
    python -m app.live_vitals.scripts.check_mcd_subset [--estimator NAME ...]
        [--root PATH] [--split FILE] [--device cpu|cuda] [--limit N] [--out-dir DIR]

No frames are rendered or written, and the recordings are read-only. The summaries hold
aggregates only; the per-recording and per-window tables are for local inspection.
"""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.live_vitals import config
from app.live_vitals.capture.session import crops_from_video
from app.live_vitals.estimators import registry
from app.live_vitals.estimators.base import EstimatorResult
from app.live_vitals.preprocess.face_box import make_landmarker
from app.live_vitals.scripts.bench_outputs import provenance, subset_suffix, unique
from app.live_vitals.scripts.check_hrv_sampling_ceiling import load_ppg
from app.live_vitals.scripts.check_ubfc_phys import (REPORTED, _write_csv, agreement,
                                                     make_estimators, predicted_windows,
                                                     reference_windows, summarise_task)
from app.live_vitals.scripts.check_ubfc_regression import window_starts

DEFAULT_ROOT = Path(r"D:\QualityPhys\demo_data\mcd_rppg_subset")
DEFAULT_SPLIT = _REPO_ROOT / "Data" / "phase3_split.csv"
DEFAULT_OUT_DIR = _REPO_ROOT / "Data" / "mcd_subset_eval"
DEFAULT_ESTIMATORS = ("hr_physnet_v2", "hr_spectral")
DATASET = "MCD"
STATES = ("before", "after")
CLOCK_FPS_RANGE = (28.0, 31.0)
RATE_DRIFT_PCT = 2.0  # the drift the capture path itself calls out
REFUSED = "capture_refused"
GATES = ("framing", "face", "rate", "motion")
# Group name and the split it holds in the frozen file; None holds every recording.
GROUPS = (("all", None), ("outside_v2_training", "val"), ("inside_v2_training", "train"))
CAVEATS = [
    "the six subjects were chosen for the highest cardiac signal quality: this is not a "
    "sample of MCD-rPPG",
    "v2 trained on three of the subjects and validated on the other three (the groups), "
    "so none of its figures here is a held-out result",
    "the reference is the dataset's finger PPG, resampled to one sample per frame",
    "the capture gates read the AVI timestamps, which repeat the rate the container claims",
    "the PPG clock gives each recording's average frame rate; one that lost frames runs "
    "faster between the losses, so its readings can sit slightly low, in the estimators "
    "and the reference alike",
]


# ---------------------------------------------------------------------- files --

def find_recordings(root):
    """Returns the recording names under root, 'subject_state', in subject order."""
    subjects = sorted(p.name for p in Path(root).iterdir() if p.is_dir() and p.name.isdigit())
    return [f"{subject}_{state}" for subject in subjects for state in STATES]


def recording_files(root, name):
    """Returns the (video, per-frame reference, .PW) paths of a recording."""
    subject, state = name.split("_")
    stem = Path(root) / subject / f"{subject}_FullHDwebcam_{state}"
    return stem.with_suffix(".avi"), stem.with_suffix(".txt"), stem.with_name(f"{subject}_{state}.PW")


def read_reference(path):
    """Returns the per-frame PPG: the first column of a recording's .txt."""
    with open(path) as handle:
        return np.array([float(line.split()[0]) for line in handle if line.strip()], dtype=float)


def clock_fps(n_rows, pw_path):
    """Returns the frame rate the PPG clock implies: frame rows over the .PW file's span."""
    _, seconds = load_ppg(pw_path)
    span = float(seconds[-1] - seconds[0])
    return n_rows / span if span > 0 else float("nan")


def read_split(path):
    """Returns the frozen split of each MCD recording, 'train' or 'val'."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    table = table[table["dataset"] == DATASET]
    return dict(zip(table["group"], table["split"]))


# ------------------------------------------------------------------------ run --

def read_capture(estimator, clip, fps, quality):
    """Runs an estimator on a capture, unless the gates refused it: the app reads nothing then."""
    if not quality.usable:
        return EstimatorResult(estimator.vital, float("nan"), estimator.unit, 0.0, REFUSED)
    return estimator.estimate(clip, fps)


def evaluate(root, names, estimators, split_of, landmarker):
    """Runs every estimator over the recordings; returns per-estimator recording and window rows."""
    missing = [name for name in names if name not in split_of]
    if missing:
        raise SystemExit(f"ERROR: not in the split file: {', '.join(missing)}")
    recordings = {e.name: [] for e in estimators}
    windows = {e.name: [] for e in estimators}
    t0 = time.perf_counter()
    for i, name in enumerate(names, 1):
        subject, state = name.split("_")
        video, txt, pw = recording_files(root, name)
        bvp = read_reference(txt)
        fps = clock_fps(len(bvp), pw)
        # Written so that a NaN clock stops the run as well.
        if not CLOCK_FPS_RANGE[0] <= fps <= CLOCK_FPS_RANGE[1]:
            raise SystemExit(f"ERROR: {name}: the PPG clock gives {fps:.2f} fps, outside "
                             f"{CLOCK_FPS_RANGE[0]:.0f}-{CLOCK_FPS_RANGE[1]:.0f}")
        clip, app_fps, quality = crops_from_video(video, landmarker)
        # Frames and reference rows are paired by position, so a dropped frame would slide
        # every later window against its reference without changing any figure's look.
        if len(clip) != len(bvp):
            raise SystemExit(f"ERROR: {name}: {len(clip)} frames against {len(bvp)} reference rows")

        starts = list(window_starts(len(clip)))
        ref_result, ref_rows = reference_windows(bvp, fps, starts)
        ref_accepted = ref_result.status in REPORTED
        finite_ref = [row["ref_hr"] for row in ref_rows.values() if np.isfinite(row["ref_hr"])]
        ref_hr_all = float(np.median(finite_ref)) if finite_ref else float("nan")
        rate_off_pct = 100.0 * (float(app_fps) - fps) / fps
        rate_off = abs(rate_off_pct) > RATE_DRIFT_PCT

        for estimator in estimators:
            result = read_capture(estimator, clip, fps, quality)
            claimed = read_capture(estimator, clip, app_fps, quality) if rate_off else None
            detail = result.detail or {}
            if quality.usable:
                pred_rows = predicted_windows(result)
                for s in starts:
                    ref = ref_rows[s]
                    pred = pred_rows.get(s, dict(pred_hr=float("nan"), pred_confidence=float("nan"),
                                                 pred_kept=False))
                    finite = np.isfinite(ref["ref_hr"])
                    windows[estimator.name].append(dict(
                        recording=name, subject=subject, state=state, start=s, t_start_s=s / fps,
                        **ref, **pred,
                        primary=bool(ref_accepted and ref["ref_kept"] and finite),
                        sensitivity=bool(finite)))
            recordings[estimator.name].append(dict(
                recording=name, subject=subject, state=state, split=split_of[name],
                n_frames=len(clip), n_windows=len(starts),
                clock_fps=fps, app_fps=float(app_fps), source_fps=float(quality.source_fps),
                rate_off_pct=rate_off_pct, rate_off=rate_off,
                capture_verdict=quality.verdict,
                **{f"gate_{gate}": quality.gates[gate] for gate in GATES},
                capture_reasons=" | ".join(quality.reasons),
                ref_status=ref_result.status, ref_accepted=ref_accepted,
                ref_hr=float(ref_result.value), ref_hr_all=ref_hr_all,
                ref_usable_fraction=float(ref_result.detail.get("usable_fraction", 0.0)),
                n_ref_refused=len(starts) - sum(r["ref_kept"] for r in ref_rows.values()),
                value=float(result.value), status=result.status,
                confidence=float(result.confidence),
                usable_fraction=float(detail.get("usable_fraction", 0.0)),
                n_no_peak=int(detail.get("n_no_peak", len(starts))),
                error_vs_reference=float(result.value - ref_result.value),
                claimed_value=float(claimed.value) if claimed else float("nan"),
                claimed_status=claimed.status if claimed else ""))
        print(f"  {i}/{len(names)} {name}: clock {fps:.2f} fps, app {app_fps:.2f} fps, capture "
              f"{quality.verdict} | {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    return recordings, windows


# -------------------------------------------------------------------- summary --

def _counts(values):
    """Returns how many times each value occurs, in sorted order."""
    return dict(sorted(collections.Counter(values).items()))


def summarise_group(recordings, windows):
    """Computes one group's figures: the two analysis sets and how its captures came out."""
    return dict(
        n_recordings=len(recordings),
        n_reference_accepted=sum(r["ref_accepted"] for r in recordings),
        n_reporting=sum(r["status"] in REPORTED for r in recordings),
        status_counts=_counts(r["status"] for r in recordings),
        capture_verdicts=_counts(r["capture_verdict"] for r in recordings),
        capture_gates={gate: _counts(r[f"gate_{gate}"] for r in recordings) for gate in GATES},
        **summarise_task(recordings, windows))


def claimed_rate_summary(recordings):
    """Compares readings at the clock and at the claimed rate, where the two differ.

    A capture's error is its reading against the reference read at the clock, the one time
    base the reference has; only recordings whose reference is accepted can be scored.
    """
    off = [r for r in recordings if r["rate_off"]]
    scored = [r for r in off if r["ref_accepted"]]

    def reading(value, status):
        reported = [r for r in scored if r[status] in REPORTED]
        return dict(status_counts=_counts(r[status] for r in off),
                    capture=agreement([r[value] for r in reported], [r["ref_hr"] for r in reported]))

    return dict(rates=[dict(recording=r["recording"], claimed_fps=round(r["app_fps"], 3),
                            clock_fps=round(r["clock_fps"], 3), off_pct=round(r["rate_off_pct"], 1))
                       for r in off],
                n_reference_accepted=len(scored),
                at_clock=reading("value", "status"),
                at_claimed_rate=reading("claimed_value", "claimed_status"))


def build_summary(estimator, recordings, windows, args):
    """Assembles the JSON summary for one estimator: aggregates and frame rates, no readings."""
    clock = [r["clock_fps"] for r in recordings]
    groups = {}
    for label, split in GROUPS:
        rows = [r for r in recordings if split in (None, r["split"])]
        names = {r["recording"] for r in rows}
        groups[label] = summarise_group(rows, [w for w in windows if w["recording"] in names])
    return dict(
        estimator=estimator.name, root=str(args.root), device=args.device, limit=args.limit,
        recordings=[r["recording"] for r in recordings],
        settings=dict(clip_len=config.CLIP_LEN, window_stride=config.WINDOW_STRIDE,
                      min_confidence=config.MIN_CONFIDENCE,
                      time_base="PPG clock: frame rows over the .PW file's span",
                      clock_fps=[round(min(clock), 3), round(max(clock), 3)],
                      window_seconds=[round(config.CLIP_LEN / max(clock), 2),
                                      round(config.CLIP_LEN / min(clock), 2)],
                      training_window_seconds=round(config.CLIP_LEN / config.TARGET_FPS, 2)),
        caveats=CAVEATS,
        analysis_sets=dict(
            primary="windows kept by the reference's own gating, in recordings whose "
                    "reference yields a reading",
            sensitivity="every window with a finite reference reading"),
        refused_captures="count as not reporting and add no windows",
        groups=groups,
        claimed_rate=claimed_rate_summary(recordings))


def print_summary(summary):
    """Prints the headline figures for one estimator."""
    s = summary["settings"]
    print(f"\n=== {summary['estimator']} ===")
    print(f"PPG clock {s['clock_fps'][0]}-{s['clock_fps'][1]} fps -> windows "
          f"{s['window_seconds'][0]}-{s['window_seconds'][1]} s "
          f"(training {s['training_window_seconds']} s)")
    print(f"\n{'group':20} {'set':11} {'rec':>4} {'win':>5} {'nopk':>4} {'MAE':>6} {'RMSE':>6} "
          f"{'bias':>6} {'LoA':>15} {'r':>5} | {'cover':>5} {'recMAE':>6}")
    for label, group in summary["groups"].items():
        for name in ("primary", "sensitivity"):
            m = group[name]
            w, rec = m["window"], m["recording"]
            if w.get("n", 0):
                loa = f"{w['loa_low']:+.1f}..{w['loa_high']:+.1f}"
                line = f"{w['mae']:6.2f} {w['rmse']:6.2f} {w['bias']:+6.2f} {loa:>15} {w['r']:5.2f}"
            else:
                line = f"{'-':>6} {'-':>6} {'-':>6} {'-':>15} {'-':>5}"
            rec_mae = f"{rec['mae']:6.2f}" if rec.get("n", 0) else f"{'-':>6}"
            print(f"{label:20} {name:11} {m['n_recordings']:4d} {w.get('n', 0):5d} "
                  f"{m['n_windows_model_no_peak']:4d} {line} | {m['coverage']:5.2f} {rec_mae}")
    print()
    for label, group in summary["groups"].items():
        print(f"{label}: {group['n_reporting']}/{group['n_recordings']} reporting, reference "
              f"accepted on {group['n_reference_accepted']} | statuses {group['status_counts']} | "
              f"captures {group['capture_verdicts']} | gates {group['capture_gates']}")
    claimed = summary["claimed_rate"]
    if claimed["rates"]:
        print(f"\nmore than {RATE_DRIFT_PCT:.0f}% from the clock: "
              + ", ".join(f"{r['recording']} ({r['claimed_fps']} claimed, {r['clock_fps']} clock)"
                          for r in claimed["rates"]))
        for key, label in (("at_clock", "at the clock"), ("at_claimed_rate", "at the claimed rate")):
            m = claimed[key]["capture"]
            figures = (f"capture MAE {m['mae']:.2f}, bias {m['bias']:+.2f}" if m.get("n", 0)
                       else "no capture scored")
            print(f"  {label}: {figures} ({m.get('n', 0)} scored) | "
                  f"statuses {claimed[key]['status_counts']}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--estimator", action="append", choices=registry.available(),
                        help="registered estimator name; repeat for several "
                             f"(default: {', '.join(DEFAULT_ESTIMATORS)})")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--device", default="cpu", help="torch device for learned estimators")
    parser.add_argument("--limit", type=int, default=None,
                        help="evaluate only the first N recordings (smoke test)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    if not args.root.is_dir():
        raise SystemExit(f"ERROR: {args.root} not found")
    if not args.split.is_file():
        raise SystemExit(f"ERROR: {args.split} not found")
    names = find_recordings(args.root)
    if args.limit:
        names = names[:args.limit]
    if not names:
        raise SystemExit(f"ERROR: no recordings under {args.root}")
    suffix = subset_suffix(("limit", args.limit or None, None))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"root: {args.root}\nrecordings: {len(names)} | device: {args.device}"
          + (f" | limit {args.limit}" if args.limit else ""))
    estimators = make_estimators(unique(args.estimator or DEFAULT_ESTIMATORS), args.device)
    landmarker = make_landmarker()
    try:
        recordings, windows = evaluate(args.root, names, estimators, read_split(args.split),
                                       landmarker)
    finally:
        landmarker.close()

    for estimator in estimators:
        name = estimator.name
        summary = build_summary(estimator, recordings[name], windows[name], args)
        summary["provenance"] = provenance(estimator)
        _write_csv(args.out_dir / f"windows_{name}{suffix}.csv", windows[name])
        _write_csv(args.out_dir / f"recordings_{name}{suffix}.csv", recordings[name])
        (args.out_dir / f"summary_{name}{suffix}.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8")
        print_summary(summary)

    print(f"\noutputs: {args.out_dir}" + (f" (subset run: names end in {suffix})" if suffix else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())