"""Aggregates of the Phase-2 model's audit, from the per-window file it writes but never commits.

app/live_hr_demo/scripts/audit_live_compatible_window_table.py writes one row per window and
preprocessing mode to Data/audit_live_compatible_window_table.csv. The rows stay local: they carry
the datasets' subject IDs and reference heart rates, and none of these datasets may be
redistributed. Model card 1 quotes figures that two committed audit scripts work out from those
rows, so this script runs those scripts' own functions on the file and writes the figures as an
aggregate, Data/phase2_audit/summary_audit.json:

  tracking      for the test split and for all splits, over every dataset and over the three
                still ones: each preprocessing mode's slope, Pearson r and MAE, over the windows
                every mode read (audit_model_prediction_variance.py)
  calibration   at the source rate and at 20 Hz, over the three still datasets: the line fitted
                on training subjects, and each split's error with no correction, an offset and a
                linear one (audit_model_calibration.py)

Usage:
    python -m app.live_vitals.scripts.summarise_phase2_audit [--input-csv PATH] [--out-dir DIR]

Only that file is read. The Phase-2 app is frozen: its audit scripts are loaded, never changed.
"""
import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.live_vitals.scripts.bench_outputs import file_sha256, provenance  # noqa: E402

WINDOWS = _REPO_ROOT / "Data" / "audit_live_compatible_window_table.csv"
OUT_DIR = _REPO_ROOT / "Data" / "phase2_audit"
PRODUCER = "app/live_hr_demo/scripts/audit_live_compatible_window_table.py"
# The recordings the Phase-2 demo was meant for: still and seated, so ECG-Fitness is left out.
STILL = ("mcd_rppg", "ubfc_phys", "ubfc_rppg")
SCOPES = {"all": None, "still": STILL}
SPLITS = ("test", "all")
CALIBRATED = ("training_buffer_source_fps", "training_buffer_sim_20fps")
CORRECTIONS = ("none", "offset", "linear")


def _audit(name):
    """One of the Phase-2 app's audit scripts, loaded from its file: its folder is no package."""
    spec = importlib.util.spec_from_file_location(
        name, _REPO_ROOT / "app" / "live_hr_demo" / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VARIANCE = _audit("audit_model_prediction_variance")
CALIBRATION = _audit("audit_model_calibration")


def tracking(path, split, datasets):
    """Each mode's statistics over the windows every mode read, as the variance audit prints
    them; `split` may be 'all'."""
    rows = VARIANCE.load_usable_rows(csv_path=path, split=split,
                                     datasets=set(datasets) if datasets else None)
    rows, windows = VARIANCE.restrict_to_common_windows(rows)
    return dict(windows=windows,
                modes={mode: VARIANCE.summarize_mode([r for r in rows if r["_mode"] == mode])
                       for mode in sorted({row["_mode"] for row in rows})})


def calibration(path, mode):
    """The line fitted on the still datasets' training subjects, and each split's error under
    each correction, as the calibration audit prints them; None without training windows."""
    by_split = CALIBRATION.load_rows(csv_path=path, mode=mode, datasets=set(STILL))
    if "train" not in by_split:
        return None
    fit = CALIBRATION.fit_correction(by_split["train"])
    return dict(fit=fit, splits={
        split: {correction: CALIBRATION.evaluate(pairs=by_split[split], correction=correction,
                                                 fit=fit)
                for correction in CORRECTIONS}
        for split in ("train", "validation", "test") if split in by_split})


def summarise(path):
    return dict(
        dataset="Phase-2 audit windows", still_datasets=list(STILL),
        tracking={split: {scope: tracking(path, split, datasets)
                          for scope, datasets in SCOPES.items()}
                  for split in SPLITS},
        calibration={mode: calibration(path, mode) for mode in CALIBRATED})


def print_summary(summary):
    for split, scopes in summary["tracking"].items():
        for scope, block in scopes.items():
            print(f"tracking, split {split}, {scope} datasets: {block['windows']} windows")
            for mode, row in block["modes"].items():
                print(f"  {mode:<36} slope {row['slope']:.3f}  r {row['pearson_r']:.3f}  "
                      f"MAE {row['model_mae']:.2f}")
    for mode, block in summary["calibration"].items():
        if block is None:
            print(f"calibration, {mode}: no training windows")
            continue
        fit = block["fit"]
        print(f"calibration, {mode}: fitted on {int(fit['n'])} training windows, intercept "
              f"{fit['intercept']:.3f}, slope {fit['slope']:.4f}")
        for split, corrections in block["splits"].items():
            for correction, row in corrections.items():
                print(f"  {split:<10} {correction:<7} n {int(row['n']):>4}  MAE {row['mae']:.2f}  "
                      f"bias {row['bias']:+.2f}  p90 {row['p90']:.2f}  slope {row['slope']:.3f}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-csv", type=Path, default=WINDOWS)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)

    if not args.input_csv.is_file():
        print(f"No {args.input_csv.name} in {args.input_csv.parent}; {PRODUCER} writes it.")
        return 2
    summary = summarise(args.input_csv)
    with open(args.input_csv, newline="", encoding="utf-8") as handle:
        rows = sum(1 for _ in csv.DictReader(handle))
    summary["source"] = dict(file=args.input_csv.name, rows=rows,
                             sha256=file_sha256(args.input_csv))
    summary["provenance"] = provenance(None)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "summary_audit.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_summary(summary)
    print(f"\nwritten: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())