"""Aggregates of the per-recording files two evaluations write but never commit.

check_vitalvideos.py and check_ecg_fitness.py write one row per recording beside their
summaries. The rows stay local: VitalVideos-WW's carry each participant's skin type, age and
sex, and neither dataset may be redistributed. A few figures the README quotes are counts and
means over those rows that the evaluations' own summaries do not hold, so this script writes
them as aggregates, beside the summaries:

  vitalvideos   how often each status, Fitzpatrick type and site was reported, and the mean
                error of the reported readings: summary_reporting_<estimator>.json
  ecg-fitness   which capture gates refused the primary set's recordings, by activity, and
                what became of its recordings above 120 bpm: summary_refusals_<estimator>.json

Usage:
    python -m app.live_vitals.scripts.summarise_recordings {vitalvideos,ecg-fitness}
        [--estimator hr_physnet_v2] [--eval-dir DIR]

Only the per-recording file is read; no frame, model or dataset is touched.
"""
import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.live_vitals.scripts.bench_outputs import file_sha256, provenance  # noqa: E402
from app.live_vitals.scripts.check_ubfc_phys import REPORTED  # noqa: E402

GATES = ("framing", "rate", "motion", "face")
# ECG-Fitness pairs its activities, the second of each pair under halogen light: speaking,
# rowing, and the bike and the elliptical.
ACTIVITY_GROUPS = {"01/03": ("01", "03"), "02/04": ("02", "04"), "05/06": ("05", "06")}
FAST_BPM = 120.0


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def number(text):
    """A CSV cell as a float; NaN for an empty or non-numeric cell."""
    try:
        return float(text)
    except (TypeError, ValueError):
        return math.nan


def flag(text):
    return str(text).strip().lower() in ("true", "1")


def reporting(rows):
    """How many recordings there are, how many carry a value, and the mean absolute error of
    those whose reference gives one to compare with."""
    reported = [r for r in rows if r["status"] in REPORTED]
    errors = [abs(e) for e in (number(r["error_vs_reference"]) for r in reported)
              if not math.isnan(e)]
    return dict(recordings=len(rows), reported=len(reported),
                reported_share=len(reported) / len(rows) if rows else math.nan,
                with_reference=len(errors),
                mean_abs_error=sum(errors) / len(errors) if errors else math.nan)


def summarise_vitalvideos(rows):
    def by(column):
        return {key: reporting([r for r in rows if r[column] == key])
                for key in sorted({r[column] for r in rows})}

    return dict(dataset="VitalVideos-WW", recordings=len(rows), reported_statuses=list(REPORTED),
                by_status=by("status"), by_fitzpatrick=by("fitzpatrick"), by_site=by("site_group"))


def refusals(rows):
    """How many recordings there are, how many were reported, how many each capture gate
    refused - a recording two gates refused counts under both - and their statuses."""
    return dict(recordings=len(rows), reported=sum(flag(r["reported"]) for r in rows),
                refused_by={gate: sum(r[f"{gate}_verdict"] == "REJECT" for r in rows)
                            for gate in GATES},
                statuses=dict(sorted(Counter(r["status"] for r in rows).items())))


def summarise_ecg_fitness(rows):
    primary = [r for r in rows if flag(r["primary"])]
    fast = [r for r in primary if number(r["ref_hr_median"]) > FAST_BPM]
    return dict(
        dataset="ECG-Fitness", set="primary", recordings=len(primary),
        by_activity_group={label: refusals([r for r in primary if r["activity"] in codes])
                           for label, codes in ACTIVITY_GROUPS.items()},
        above_bpm=FAST_BPM,
        above=dict(refusals(fast),
                   by_activity={a: sum(r["activity"] == a for r in fast)
                                for a in sorted({r["activity"] for r in rows})}))


# dataset: (its folder under Data/, the script that writes its rows, the summary's name, how)
TASKS = {"vitalvideos": ("vitalvideos_eval", "check_vitalvideos.py", "summary_reporting",
                         summarise_vitalvideos),
         "ecg-fitness": ("ecg_fitness_eval", "check_ecg_fitness.py", "summary_refusals",
                         summarise_ecg_fitness)}


def print_summary(summary):
    print(f"{summary['dataset']}, {summary['source']['file']}: {summary['recordings']} recordings")
    if "by_status" in summary:
        print(f"  {'':<28} {'recordings':>10} {'reported':>9} {'with ref':>9} {'mean |err|':>11}")
        for title in ("by_status", "by_fitzpatrick", "by_site"):
            for key, row in summary[title].items():
                print(f"  {title[3:] + ' ' + key:<28} {row['recordings']:>10} {row['reported']:>9} "
                      f"{row['with_reference']:>9} {row['mean_abs_error']:>11.2f}")
    else:
        groups = dict(summary["by_activity_group"],
                      **{f"above {summary['above_bpm']:g} bpm": summary["above"]})
        print(f"  {'':<16} {'recordings':>10} {'reported':>9} "
              + " ".join(f"{gate:>8}" for gate in GATES))
        for label, row in groups.items():
            print(f"  {label:<16} {row['recordings']:>10} {row['reported']:>9} "
                  + " ".join(f"{row['refused_by'][gate]:>8}" for gate in GATES))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=sorted(TASKS))
    parser.add_argument("--estimator", default="hr_physnet_v2")
    parser.add_argument("--eval-dir", type=Path, default=None,
                        help="the folder holding the per-recording file; by default the "
                             "dataset's own under Data/")
    args = parser.parse_args(argv)

    folder_name, producer, prefix, summarise = TASKS[args.dataset]
    folder = args.eval_dir or _REPO_ROOT / "Data" / folder_name
    # Only the full run's file: a subset run's rows carry a suffix and are never aggregated.
    source = folder / f"recordings_{args.estimator}.csv"
    if not source.is_file():
        print(f"No per-recording file at {source}; {producer} writes it.")
        return 2
    rows = read_rows(source)
    summary = summarise(rows)
    summary["source"] = dict(file=source.name, rows=len(rows), sha256=file_sha256(source))
    summary["provenance"] = provenance(None)
    out = folder / f"{prefix}_{args.estimator}.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_summary(summary)
    print(f"\nwritten: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())