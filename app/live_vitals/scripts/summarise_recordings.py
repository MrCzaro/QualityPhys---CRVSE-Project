"""Aggregates of the per-recording and per-window files the evaluations write but never commit.

check_vitalvideos.py, check_ecg_fitness.py and check_ubfc_phys.py write one row per recording,
or per window, beside their summaries. The rows stay local: VitalVideos-WW's carry each
participant's skin type, age and sex, and none of these datasets may be redistributed. A few
figures the documents quote are counts and means over those rows that the evaluations' own
summaries do not hold, so this script writes them as aggregates, beside the summaries:

  vitalvideos   how often each status, Fitzpatrick type and site was reported, and the mean
                error of the reported readings: summary_reporting_<estimator>.json
  ecg-fitness   which capture gates refused the primary set's recordings, by activity, and
                what became of its recordings above 120 bpm: summary_refusals_<estimator>.json
  ubfc-phys     the rest windows where the estimator and the classical cross-check agree with
                each other while both miss the reference, and each one's bias with and without
                them: summary_shared_misses_<estimator>.json

Usage:
    python -m app.live_vitals.scripts.summarise_recordings {vitalvideos,ecg-fitness,ubfc-phys}
        [--estimator hr_physnet_v2] [--eval-dir DIR]

Only those files are read; no frame, model or dataset is touched.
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
# A miss two estimators share, as NB_P3_26 defined it: within AGREE_BPM of each other, each
# more than MISS_BPM from the reference.
CROSS_CHECK = "hr_spectral"
AGREE_BPM, MISS_BPM = 5.0, 20.0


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


def scored(rows, task="T1"):
    """A task's primary windows that carry a reading, keyed by recording and start."""
    return {(r["recording"], r["start"]): r for r in rows
            if r["task"] == task and flag(r["primary"]) and not math.isnan(number(r["pred_hr"]))}


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else math.nan


def summarise_shared_misses(model_rows, cross_rows):
    model, cross = scored(model_rows), scored(cross_rows)
    both = sorted(set(model) & set(cross))

    def error(row):
        return number(row["pred_hr"]) - number(row["ref_hr"])

    shared = {key for key in both
              if abs(number(model[key]["pred_hr"]) - number(cross[key]["pred_hr"])) <= AGREE_BPM
              and abs(error(model[key])) > MISS_BPM and abs(error(cross[key])) > MISS_BPM}
    rest = [key for key in both if key not in shared]
    return dict(
        dataset="UBFC-Phys", task="T1", set="primary", cross_check=CROSS_CHECK,
        rule=f"within {AGREE_BPM:g} bpm of each other, each more than {MISS_BPM:g} bpm off",
        windows=len(both),
        shared_misses=dict(windows=len(shared), share=len(shared) / len(both) if both else math.nan,
                           recordings=len({key[0] for key in shared})),
        estimators={role: dict(bias=mean(error(rows[key]) for key in both),
                               bias_without_shared_misses=mean(error(rows[key]) for key in rest),
                               error_in_shared_misses=mean(error(rows[key]) for key in shared))
                    for role, rows in (("estimator", model), ("cross_check", cross))})


# dataset: (its folder under Data/, the script that writes its rows, the files an estimator's
# summary reads, the summary's name, how)
TASKS = {"vitalvideos": ("vitalvideos_eval", "check_vitalvideos.py",
                         lambda estimator: [f"recordings_{estimator}.csv"], "summary_reporting",
                         summarise_vitalvideos),
         "ecg-fitness": ("ecg_fitness_eval", "check_ecg_fitness.py",
                         lambda estimator: [f"recordings_{estimator}.csv"], "summary_refusals",
                         summarise_ecg_fitness),
         "ubfc-phys": ("ubfc_phys_eval", "check_ubfc_phys.py",
                       lambda estimator: [f"windows_{estimator}.csv", f"windows_{CROSS_CHECK}.csv"],
                       "summary_shared_misses", summarise_shared_misses)}


def print_summary(summary):
    files = [summary["source"]] if "source" in summary else summary["sources"]
    counted = (f"{summary['recordings']} recordings" if "recordings" in summary
               else f"{summary['windows']} windows")
    print(f"{summary['dataset']}, {' and '.join(f['file'] for f in files)}: {counted}")
    if "shared_misses" in summary:
        misses = summary["shared_misses"]
        print(f"  shared misses: {misses['windows']} ({misses['share']:.1%}) in "
              f"{misses['recordings']} recordings")
        for role, row in summary["estimators"].items():
            print(f"  {role:<12} bias {row['bias']:+.2f}, without them "
                  f"{row['bias_without_shared_misses']:+.2f}, in them "
                  f"{row['error_in_shared_misses']:+.2f}")
    elif "by_status" in summary:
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
                        help="the folder holding the files read; by default the dataset's own "
                             "under Data/")
    args = parser.parse_args(argv)

    folder_name, producer, files, prefix, summarise = TASKS[args.dataset]
    folder = args.eval_dir or _REPO_ROOT / "Data" / folder_name
    # Only the full run's files: a subset run's rows carry a suffix and are never aggregated.
    sources = [folder / name for name in files(args.estimator)]
    missing = [source for source in sources if not source.is_file()]
    if missing:
        print(f"No {missing[0].name} in {folder}; {producer} writes it.")
        return 2
    tables = [read_rows(source) for source in sources]
    summary = summarise(*tables)
    described = [dict(file=source.name, rows=len(rows), sha256=file_sha256(source))
                 for source, rows in zip(sources, tables)]
    if len(described) == 1:
        summary["source"] = described[0]
    else:
        summary["sources"] = described
    summary["provenance"] = provenance(None)
    out = folder / f"{prefix}_{args.estimator}.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_summary(summary)
    print(f"\nwritten: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())