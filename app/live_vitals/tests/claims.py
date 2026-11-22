"""The figures the project's documents state, each pinned to the committed file it comes from.
test_claims.py holds every figure to its source.

A claim quotes a stretch of a document exactly as written, with each figure it checks in braces,
and names one source per braced figure, in order:

- summary(path, *keys): a value in a committed JSON file;
- printed(notebook, pattern, group): a number a committed notebook printed, the pattern's first
  group or the one `group` names, matching exactly once in the notebook's outputs;
- constant(module, name, *keys): a constant of the app's code, such as a gate's threshold;
- counted(path, where, distinct): the rows of a committed CSV that match, or their distinct values;
- computed(function): a value a function works out from the committed files;
- derived(function, *sources): a value worked out from other sources;
- defined(reason): a number the document defines rather than measures, which is not checked.

A percentage is braced with its sign, as in {9%}, and `scale` turns a fraction into it. An
exemption names a stretch of a document whose numbers are not figures, with the reason.
"""
import csv
import json
import math
import random
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    kind: str
    args: tuple
    scale: float = 1.0


def summary(path, *keys, scale=1.0):
    return Source("summary", (path, *keys), scale)


def printed(notebook, pattern, scale=1.0, group=1):
    return Source("printed", (notebook, pattern, group), scale)


def constant(module, name, *keys, scale=1.0):
    return Source("constant", (module, name, *keys), scale)


def setting(name, *keys, scale=1.0):
    """A constant of app/live_vitals/config.py."""
    return constant("app.live_vitals.config", name, *keys, scale=scale)


def counted(path, where, distinct=None):
    """Rows of a CSV whose columns match `where` (a tuple of values means any of them), or the
    distinct values of a column, or of a tuple of columns, among them."""
    return Source("counted", (path, tuple(where.items()), distinct))


def computed(function, scale=1.0):
    """A value `function(repo)` works out from the repository's committed files."""
    return Source("computed", (function,), scale)


def derived(function, *sources):
    return Source("derived", (function, *sources))


def defined(reason):
    return Source("defined", (reason,))


@dataclass(frozen=True)
class Claim:
    doc: str
    quote: str
    sources: tuple


def claim(doc, quote, *sources):
    return Claim(doc, quote, sources)


@dataclass(frozen=True)
class Exempt:
    doc: str
    quote: str
    reason: str


def exempt(doc, quote, reason):
    return Exempt(doc, quote, reason)


README = "README.md"
CARD = "docs/model_card.md"
REPORT = "docs/technical_report.md"

# The stretches the coverage scan reads: (document, first heading, the heading after the last).
# The technical report is read whole but for its References, whose numbers are bibliographic;
# test_report_citations.py holds its dataset references to data_sources.md instead. The
# report's own claims and exemptions are in claims_report.py.
SCANNED = [(README, None, None), (CARD, None, None),
           (REPORT, None, "## References"), (REPORT, "## Appendix A", None)]

# Committed results.
UBFC_PHYS = "Data/ubfc_phys_eval/summary_hr_physnet_v2.json"
UBFC_PHYS_POS = "Data/ubfc_phys_eval/summary_hr_spectral.json"
VITALVIDEOS = "Data/vitalvideos_eval/summary_hr_physnet_v2.json"
VITALVIDEOS_HELD_OUT = "Data/vitalvideos_eval/summary_hr_physnet_v2_split-val.json"
UBFC_REGRESSION = "app/live_vitals/scripts/ubfc_baseline_hr_physnet_v2.json"
MCD_SUBSET = "Data/mcd_subset_eval/summary_hr_physnet_v2.json"
MCD_SUBSET_POS = "Data/mcd_subset_eval/summary_hr_spectral.json"
RICE = "Data/rice_hrv_eval/summary_hr_physnet_v2_crop-frames_clamped.json"
VARIABILITY = "Data/vv_hrv_eval/summary_stage2.json"
BREATHING = "Data/rr_eval/summary_confirm.json"
BREATHING_DEV = "Data/rr_eval/summary_dev.json"
LOW_HR = "Data/hr_robustness/summary_low_hr.json"
REENCODE = "Data/hr_robustness/summary_reencode.json"
FRAME_RATE = "Data/hr_robustness/summary_frame_rate.json"
ECG_FITNESS = "Data/ecg_fitness_eval/summary_hr_physnet_v2.json"
# Aggregates of the per-recording files, which are not committed.
VITALVIDEOS_REPORTING = "Data/vitalvideos_eval/summary_reporting_hr_physnet_v2.json"
VITALVIDEOS_REPORTING_POS = "Data/vitalvideos_eval/summary_reporting_hr_spectral.json"
SHARED_MISSES = "Data/ubfc_phys_eval/summary_shared_misses_hr_physnet_v2.json"
ECG_FITNESS_REFUSALS = "Data/ecg_fitness_eval/summary_refusals_hr_physnet_v2.json"
FROM_VIDEO = "Data/mcd_hrv_eval/summary_from_video.json"
SAMPLING_CEILING = "Data/mcd_hrv_eval/summary_sampling_ceiling.json"
SPLIT = "Data/phase3_split.csv"
VITALVIDEOS_SPLIT = "Data/vitalvideos_split.csv"
RESPIRATION = "app.live_vitals.signal.respiration"
TORSO = "app.live_vitals.capture.torso"

# Notebooks.
V2 = "NB_P3_18_HR_PhysNet_v2.ipynb"
PHYSFORMER_V2 = "NB_P3_20_HR_PhysFormer_v2.ipynb"
RHYTHMMAMBA_V2 = "NB_P3_21_HR_RhythmMamba_v2.ipynb"
RHYTHMFORMER = "NB_P3_22_HR_RhythmFormer.ipynb"
PHASENET = "NB_P3_23_HR_PhaseNet.ipynb"
PACED = "NB_P3_41_RR_App_Path.ipynb"
BREATHING_SCREEN = "NB_P3_39_RR_Exploration.ipynb"
UBFC_PHYS_REVIEW = "NB_P3_26_UBFC-Phys_evaluation_review.ipynb"
SCREEN_PHYSNET = "NB_P3_08_HR_PhysNet_Training.ipynb"
SCREEN_PHYSFORMER = "NB_P3_09_HR_PhysFormer_Training.ipynb"
SCREEN_RHYTHMMAMBA = "NB_P3_10_HR_RhythmMamba_Training.ipynb"
SCREEN_EFFICIENTPHYS = "NB_P3_11_HR_EfficientPhys_Training.ipynb"
SCREEN_TYRPPG = "NB_P3_12_HR_TYrPPG_Training.ipynb"

# The frozen Phase-2 app: its model spec and the model in it Card 1 describes, the aggregate of
# its audit's window file, and the notebook that evaluated the model on its test set.
PHASE2_SPEC = "app/live_hr_demo/configs/model_specs.yaml"
PHASE2_MODEL = "crvse_physformer_multichannel_v1"
PHASE2_AUDIT = "Data/phase2_audit/summary_audit.json"
ROUND_4 = ("CRVSE Phase B - Ensemble rPPG - CRVSETransformer family (Round 4) part 2 - "
           "multichannel (3ch).ipynb")


def best_shared(notebook, run=None):
    """The best shared validation MAE a retrain printed on its DONE line; `run` names the run
    in a notebook that trained more than one."""
    label = rf"\[ ?{run} ?\] " if run else ""
    return printed(notebook, label + r"DONE \| best shared MAE ([\d.]+)")


def best_on(notebook, corpus, run=None):
    """One corpus's validation MAE from the same DONE line."""
    label = rf"\[ ?{run} ?\] " if run else ""
    return printed(notebook, label + rf"DONE \| best shared MAE .*?'{corpus}': ([\d.]+)")


def screen_best(notebook):
    """The best validation MAE a screen notebook printed on its DONE line."""
    return printed(notebook, r"DONE \| best val HR MAE: ([\d.]+)")


V2_COLUMNS = ("n", "MAE", "RMSE", "bias", "LoA_low", "LoA_high", "Pearson_r")


def v2_validation(corpus, column):
    """A column of v2's validation table in NB_P3_18: the run whose zero-shot set is PhysDrive,
    not the run that trained on it."""
    skip = r"(?:[-\d.]+\s+)" * V2_COLUMNS.index(column)
    return printed(V2, rf"zero-shot: \['PhysDrive'\][^=]*?\n{corpus}\s+{skip}([-\d.]+)")


def paced(pace):
    """Readout A at one pace, from NB_P3_41's table of the paced captures."""
    return printed(PACED, rf"(?m)^ *{pace} +\d+ +ok +([\d.]+)")


def total(*sources):
    return derived(lambda *values: sum(values), *sources)


def same(*sources):
    """One value that several sources must all give, such as two models scoring identically."""
    return derived(lambda *values: values[0] if len(set(values)) == 1 else math.nan, *sources)


def stage(*keys, scale=1.0):
    """A result of the pre-registered pulse-rate variability run, for v2."""
    return summary(VARIABILITY, "camera", "columns", "v2", *keys, scale=scale)


def stationary(*keys, scale=1.0):
    """A result of Rice iPPG's still recordings."""
    return summary(RICE, "by_activity", "stationary", *keys, scale=scale)


def readout_a(*keys, scale=1.0):
    """A result of the held-out breathing run, for readout A."""
    return summary(BREATHING, "held_out", "readouts", "A pixel components", *keys, scale=scale)


def readout_b(*keys, scale=1.0):
    """A result of the held-out breathing run, for readout B."""
    return summary(BREATHING, "held_out", "readouts", "B vertical shift, described", *keys,
                   scale=scale)


def developed(readout, *keys, scale=1.0):
    """A result of the breathing readouts on the training split (NB_P3_39, rerun by check_rr)."""
    name = {"A": "A pixel components", "B": "B vertical shift, described"}[readout]
    return summary(BREATHING_DEV, "readouts", name, *keys, scale=scale)


def band(index, key):
    """Readout A on the held-out split, in one of the development's concentration bands."""
    return summary(BREATHING, "held_out", "concentration", "bands", index, key)


def off_pace(pace):
    """How far readout A read from one pace, from NB_P3_41's table of the paced captures."""
    return printed(PACED, rf"(?m)^ *{pace} +\d+ +ok +[\d.]+ +[\d.]+ +\d+ +([\d.]+)")


def torso(name, *keys, scale=1.0):
    return constant(TORSO, name, *keys, scale=scale)


def smallest_torso():
    """The smallest torso region development read, as a percentage of the frame's height."""
    return derived(lambda rows, height: 100 * rows / height,
                   printed(PACED, r"torso regions (\d+)-\d+ rows of \d+"),
                   printed(PACED, r"torso regions \d+-\d+ rows of (\d+)"))


def respiration(name, *keys, scale=1.0):
    return constant(RESPIRATION, name, *keys, scale=scale)


def constant_share():
    """The held-out share a constant at the training median put within 2 breaths/min."""
    return derived(lambda hits, n: 100 * hits / n,
                   summary(BREATHING, "held_out", "baseline_within_2"),
                   summary(BREATHING, "held_out", "scored"))


def slow(estimator, *keys, scale=1.0):
    """A result of the slow-pulse check on VitalVideos-WW."""
    return summary(LOW_HR, "sets", "VitalVideos-WW", "estimators", estimator, *keys, scale=scale)


def skin(fitzpatrick):
    return summary(VITALVIDEOS, "strata", "fitzpatrick", str(fitzpatrick), "mae")


def rung(name, estimator, key):
    return summary(REENCODE, "rungs", name, estimator, key)


def activity(code):
    return summary(ECG_FITNESS, "sets", "primary_by_activity", code)


def wrong_readings(key):
    """ECG-Fitness recordings reported more than 10 bpm off, over all its activities."""
    return total(*(summary(ECG_FITNESS, "supplementary_not_preregistered",
                           "recordings_reported_off_by_more_than_10_bpm", code, key)
                   for code in ("01", "02", "03", "04", "05", "06")))


def reporting(group, key, field, scale=1.0, path=VITALVIDEOS_REPORTING):
    """VitalVideos-WW's reporting by status, Fitzpatrick type or site."""
    return summary(path, group, key, field, scale=scale)


def shared_misses(role, key):
    """UBFC-Phys rest windows where an estimator and the cross-check agree while both miss."""
    return summary(SHARED_MISSES, "estimators", role, key)


def refused(*keys):
    """ECG-Fitness's refusals, from the aggregate of its primary set."""
    return summary(ECG_FITNESS_REFUSALS, *keys)


def rhythmformer_parameters():
    return printed(RHYTHMFORMER, r"RhythmFormer params: ([\d.]+) M")


def screen_parameters(notebook, model):
    return printed(notebook, rf"{model} params: ([\d.]+) M")


SCREEN_EPOCH = (r"\[val\] MAE (?P<mae>[\d.]+) \| RMSE [\d.]+ \| r (?P<r>[-\d.]+) \| n \d+\n +"
                r"per-dataset MAE: \{'DLCN': (?P<DLCN>[\d.]+), 'MCD': (?P<MCD>[\d.]+), "
                r"'UBFC-rPPG': (?P<UBFC>[\d.]+)\}(?=(?s:.*)DONE \| best val HR MAE: (?P=mae)\b)")


def screen_epoch(notebook, field):
    """A figure of the screen epoch whose validation MAE the notebook's DONE line names as its
    best: r, or one corpus's MAE."""
    return printed(notebook, SCREEN_EPOCH, group=field)


COMPARISON_COLUMNS = ("v1_screen", "baseline", "plus_physdrive", "delta_+physdrive")


def comparison(row, column):
    """A cell of NB_P3_18's table setting v2 against the screen's PhysNet and against the variant
    that trained on PhysDrive."""
    skip = r"(?:[-\w.]+ +)" * COMPARISON_COLUMNS.index(column)
    return printed(V2, r"v1_screen +baseline +plus_physdrive[^=]*?\n" + re.escape(row) + " +"
                   + skip + r"([-\d.]+)")


def change(row):
    """v2's figure less the screen's, in that table."""
    return derived(lambda before, after: after - before, comparison(row, "v1_screen"),
                   comparison(row, "baseline"))


def training_set(run, pattern):
    """A figure NB_P3_18 printed about one run's training set."""
    return printed(V2, rf"\[{run}\] train recs " + pattern)


def baseline_epoch(epoch):
    """UBFC-rPPG's validation MAE at one epoch of the shipped run."""
    return printed(V2, r"\[baseline\] ep" + str(epoch) + r"/30 \|[^\n]*'UBFC-rPPG': ([\d.]+)")


def three_values_from():
    """The first epoch from which the shipped run's UBFC-rPPG figure takes three values at most."""
    return derived(lambda *values: next(epoch for epoch in range(1, 31)
                                        if len(set(values[epoch - 1:])) <= 3),
                   *(baseline_epoch(epoch) for epoch in range(1, 31)))


def baseline_values(position):
    """One of the UBFC-rPPG figures the shipped run printed from epoch 8 to 30, smallest first;
    NaN unless there are exactly three."""
    return derived(lambda *values: sorted(set(values))[position] if len(set(values)) == 3
                   else math.nan, *(baseline_epoch(epoch) for epoch in range(8, 31)))


def regression(subject, key):
    """One subject of the UBFC-rPPG regression set, from the committed baseline."""
    return summary(UBFC_REGRESSION, "subjects", subject, key)


def subset(group, *keys, path=MCD_SUBSET):
    """The MCD-rPPG subset's results for a group of its recordings."""
    return summary(path, "groups", group, *keys)


def phys(task, *keys, path=UBFC_PHYS):
    """UBFC-Phys's primary results for one task."""
    return summary(path, "tasks", task, "primary", *keys)


def thinned(estimator, rate, *keys):
    """A result of the frame-rate check at one rate."""
    def pick(repo):
        node = next(entry for entry in _json(repo, FRAME_RATE)["estimators"][estimator]["rates"]
                    if entry["rate"] == rate)
        for key in keys:
            node = node[key]
        return node
    return computed(pick)


def spec(*keys):
    """A value of the Phase-2 model's spec, the YAML its frozen app loads."""
    def pick(repo):
        import yaml

        models = yaml.safe_load((repo / PHASE2_SPEC).read_text(encoding="utf-8"))["models"]
        node = next(model for model in models if model["name"] == PHASE2_MODEL)
        for key in keys:
            node = node[key]
        return node
    return computed(pick)


def round_4(pattern):
    """A figure of CRVSEPhysFormer's full evaluation on the test set, as the Round 4 notebook
    printed it; the pattern picks it out of that evaluation's lines."""
    return printed(ROUND_4, r"FULL EVALUATION - CRVSEPhysFormer - multichannel"
                   r"(?:(?!FULL EVALUATION)[\s\S])*?" + pattern)


STORED, SOURCE_RATE = "stored_reference", "training_buffer_source_fps"
AT_30, AT_20 = "training_buffer_sim_30fps @ 30 Hz", "training_buffer_sim_20fps @ 20 Hz"


def audited(*keys):
    """A figure of the Phase-2 audit's aggregate."""
    return summary(PHASE2_AUDIT, *keys)


def tracked(scope, mode, key, split="test"):
    """How closely one mode tracked the reference in the Phase-2 audit, over the windows every
    mode read: 'all' four datasets, or the three 'still' ones."""
    return audited("tracking", split, scope, "modes", mode, key)


def corrected(correction, key):
    """The error on held-out test subjects at 20 Hz under one correction."""
    return audited("calibration", "training_buffer_sim_20fps", "splits", "test", correction, key)


def worse(key):
    """How much larger, in percent, the linear correction leaves an error than no correction."""
    return derived(lambda linear, none: 100 * (linear / none - 1), corrected("linear", key),
                   corrected("none", key))


def slope_error():
    """The standard error of the still test windows' slope, from their r and their count."""
    return derived(lambda slope, r, n: slope * math.sqrt((1 / r ** 2 - 1) / (n - 2)),
                   tracked("still", STORED, "slope"), tracked("still", STORED, "pearson_r"),
                   tracked("still", STORED, "n"))


def unbiased(mode):
    """The heart rate at which the line fitted on training subjects meets the reference."""
    return derived(lambda intercept, slope: intercept / (1 - slope),
                   audited("calibration", mode, "fit", "intercept"),
                   audited("calibration", mode, "fit", "slope"))


def error_at(mode, heart_rate=65):
    """The fitted line's systematic error at one true heart rate."""
    return derived(lambda intercept, slope: intercept + (slope - 1) * heart_rate,
                   audited("calibration", mode, "fit", "intercept"),
                   audited("calibration", mode, "fit", "slope"))


def _json(repo, path):
    return json.loads((repo / path).read_text(encoding="utf-8"))


def _rows(repo, path):
    with open(repo / path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _trained(repo, corpus):
    return {row["subject"] for row in _rows(repo, SPLIT)
            if row["dataset"] == corpus and row["split"] == "train"}


def screen_subjects(repo):
    """The screen's subjects in its shuffled order, replayed from the committed processing logs
    with NB_P3_07's filters and seed-42 shuffle, over the three corpora indexed before NB_P3_18
    added PhysDrive."""
    def kept(row, frames):
        return (row["usable"] == "True" and float(row["cardiac_sqi"] or "nan") >= 0.05
                and (not frames or float(row["n_frames"]) >= 160))

    index = {"MCD/" + row["subject_id"]
             for row in _rows(repo, "Data/processing_log_mcd_phase3.csv") if kept(row, True)}
    # The DLCN log has no frame count, and every UBFC-rPPG recording was indexed.
    index |= {"DLCN/" + row["subject_id"]
              for row in _rows(repo, "Data/processing_log_dlcn_phase3.csv") if kept(row, False)}
    index |= {"UBFC-rPPG/" + row["subject_id"]
              for row in _rows(repo, "Data/processing_log_ubfc_rppg.csv")}
    subjects = sorted(index)
    random.Random(42).shuffle(subjects)
    return subjects


def screen_validation(repo):
    """The screen's validation subjects: the first fifth of its shuffle."""
    subjects = screen_subjects(repo)
    return set(subjects[:max(1, round(0.2 * len(subjects)))])


def in_both_validation_sets(repo):
    """Subjects in the screen's validation set and in v2's."""
    v2 = {row["dataset"] + "/" + row["subject"] for row in _rows(repo, SPLIT)
          if row["split"] == "val" and row["dataset"] in ("MCD", "DLCN", "UBFC-rPPG")}
    return len(screen_validation(repo) & v2)


def ubfc_regression(repo):
    """The UBFC-rPPG regression set's subjects."""
    return set(_json(repo, UBFC_REGRESSION)["subjects"])


def mcd_subset(repo):
    """The MCD-rPPG subset's subjects; each has a recording before and one after exercise."""
    return {name.split("_")[0] for name in _json(repo, MCD_SUBSET)["recordings"]}


def subjects(group):
    return computed(lambda repo: len(group(repo)))


def trained(group, corpus):
    """How many of a group's subjects are in v2's training split."""
    return computed(lambda repo: len(group(repo) & _trained(repo, corpus)))


def physnet_parameters(repo):
    from app.live_vitals.models.architectures.physnet import PhysNet

    return sum(parameter.numel() for parameter in PhysNet().parameters())


def physnet_state_tensors(repo):
    from app.live_vitals.models.architectures.physnet import PhysNet

    return len(PhysNet().state_dict())


def regression_references(repo):
    """The reference heart rates of the UBFC-rPPG regression set's subjects."""
    return [entry["reference_hr"] for entry in _json(repo, UBFC_REGRESSION)["subjects"].values()]


CRITERION = "the agreement criterion, fixed before the run"
LEVEL = "the confidence level of the interval"

README_CLAIMS = [
    # The opening: the evidence ladder, rung by rung.
    claim(README, "| Lab video | cross-subject validation in training: {5.22} bpm shared MAE | "
                  "developed on VitalVideos-WW's training split ({197} of {208} within {2} "
                  "breaths/min), confirmed on its held-out split under a rule fixed before the "
                  "run ({54} of {56}) | Rice iPPG, one laboratory camera, gates bypassed: SDNN "
                  "within {10%} in {8} of {12} |",
          best_shared(V2, "baseline"), developed("A", "within_2"), developed("A", "scored"),
          defined(CRITERION), readout_a("within_2"), summary(BREATHING, "held_out", "scored"),
          defined(CRITERION),
          derived(lambda share, n: share * n, stationary("whole", "sdnn", "within_10"),
                  stationary("whole", "n_spans")),
          stationary("whole", "n_spans")),
    claim(README, "| The app's own code | held-out lab video: UBFC-Phys at rest {6.97} bpm, "
                  "VitalVideos-WW {3.12} bpm window MAE | the app's path reads the {12} raw "
                  "held-out recordings within {0.01} breaths/min of the confirming run | "
                  "VitalVideos-WW, a rule fixed before the run: {9.3%} within {10%} of a contact "
                  "PPG - not confirmed |",
          phys("T1", "window", "mae"), summary(VITALVIDEOS, "sets", "primary", "window", "mae"),
          same(printed(PACED, r"read at R0 (\d+) of"), printed(PACED, r"read at R0 \d+ of (\d+)")),
          printed(PACED, r"largest ([\d.]+) breaths/min -> PASSES"),
          stage("ppg", "sdnn", "within_10", scale=100),
          summary(VARIABILITY, "settings", "tolerance", scale=100)),
    claim(README, "| Device testing | none committed | five paced captures of the developer, each "
                  "within {1} breath/min of the pace |",
          derived(lambda *off: math.ceil(max(off)),
                  *(off_pace(pace) for pace in (8, 12, 16, 20, 24)))),

    # Evidence at a glance.
    claim(README, "Six of the\n{8} UBFC-rPPG subjects and {3} of the {6} MCD-rPPG subjects below",
          subjects(ubfc_regression), trained(mcd_subset, "MCD"), subjects(mcd_subset)),
    claim(README, "| UBFC-Phys, {168} recordings, never trained on | rest (T1): **{6.97} bpm** "
                  "window MAE, {3.93} recording MAE |",
          total(*(summary(UBFC_PHYS, "reference_accepted", task, "total")
                  for task in ("T1", "T2", "T3"))),
          summary(UBFC_PHYS, "tasks", "T1", "primary", "window", "mae"),
          summary(UBFC_PHYS, "tasks", "T1", "primary", "recording", "mae")),
    claim(README, "| VitalVideos-WW, {300} recordings, zero-shot | **{3.12} bpm** window MAE; `ok` "
                  "recordings **{0.37} bpm** ({249} of the {252} with a reference reading) |",
          summary(VITALVIDEOS, "n_recordings"),
          summary(VITALVIDEOS, "sets", "primary", "window", "mae"),
          reporting("by_status", "ok", "mean_abs_error"),
          summary(VITALVIDEOS, "sets", "primary", "status_counts", "ok"),
          summary(VITALVIDEOS, "sets", "sensitivity", "status_counts", "ok")),
    claim(README, "| UBFC-rPPG regression set, {8} subjects ({6} in training) | {1.24} bpm mean "
                  "window MAE, {−0.78} signed |",
          subjects(ubfc_regression), trained(ubfc_regression, "UBFC-rPPG"),
          summary(UBFC_REGRESSION, "mean_mae"), summary(UBFC_REGRESSION, "mean_error")),
    claim(README, "| MCD-rPPG subset, {6} subjects / {12} recordings ({3} in training) | {1.34} "
                  "bpm window MAE, {3.20} RMSE, {12}/{12} reporting |",
          subjects(mcd_subset), summary(MCD_SUBSET, "groups", "all", "n_recordings"),
          trained(mcd_subset, "MCD"),
          summary(MCD_SUBSET, "groups", "all", "primary", "window", "mae"),
          summary(MCD_SUBSET, "groups", "all", "primary", "window", "rmse"),
          summary(MCD_SUBSET, "groups", "all", "n_reporting"),
          summary(MCD_SUBSET, "groups", "all", "n_recordings")),
    claim(README, "| Cross-subject validation during training | **{5.22} bpm** shared MAE (DLCN "
                  "{3.08}, MCD {6.84}, UBFC {3.13}) |",
          best_shared(V2, "baseline"), best_on(V2, "DLCN", "baseline"),
          best_on(V2, "MCD", "baseline"), best_on(V2, "UBFC-rPPG", "baseline")),
    claim(README, "Rice iPPG: {12} still subjects", stationary("n_recordings")),
    claim(README, "beats timed to **{8} ms**; SDNN within {10%} of a finger oximeter in **{8} of "
                  "{12}**, RMSSD in {5} of {12} |",
          stationary("beats", "timing_ms", "median"), defined(CRITERION),
          derived(lambda share, n: share * n, stationary("whole", "sdnn", "within_10"),
                  stationary("whole", "n_spans")),
          stationary("whole", "n_spans"),
          derived(lambda share, n: share * n, stationary("whole", "rmssd", "within_10"),
                  stationary("whole", "n_spans")),
          stationary("whole", "n_spans")),
    claim(README, "VitalVideos-WW: {236} recordings the app's gates accept",
          summary(VARIABILITY, "funnel", "primary")),
    claim(README, "beats timed to **{15} ms**; {60} s SDNN within {10%} of a contact PPG in "
                  "**{9%}** ({95%} {6}–{14%}) - **not confirmed**; RMSSD {3%} |",
          stage("timing", "timing_ms", "median"), summary(VARIABILITY, "settings", "span_s"),
          summary(VARIABILITY, "settings", "tolerance", scale=100),
          stage("ppg", "sdnn", "within_10", scale=100), defined(LEVEL),
          stage("ppg", "sdnn", "within_10_low", scale=100),
          stage("ppg", "sdnn", "within_10_high", scale=100),
          stage("ppg", "rmssd", "within_10", scale=100)),
    claim(README, "VitalVideos-WW: {56} held-out recordings with a confirmed waist belt",
          summary(BREATHING, "held_out", "scored")),
    claim(README, "**{54} of {56}** within {2} breaths/min of the belt ({95%} {88}–{99%}), "
                  "against {39%} for a constant",
          readout_a("within_2"), summary(BREATHING, "held_out", "scored"), defined(CRITERION),
          defined(LEVEL), readout_a("wilson_95", 0, scale=100),
          readout_a("wilson_95", 1, scale=100), constant_share()),
    claim(README, "readout A {8.2} / {11.9} / {15.6} / {19.7} / {23.0} breaths/min |",
          paced(8), paced(12), paced(16), paced(20), paced(24)),

    # It refuses to answer.
    claim(README, "| Confidence | Windows below {0.65} spectral concentration discarded |",
          setting("MIN_CONFIDENCE")),
    claim(README, "| MAD outliers | Windows beyond {3} MADs from the median discarded |",
          setting("MAD_OUTLIER_K")),
    claim(README, "| Usable windows | Fewer than {3} survivors is not a reading |",
          setting("MIN_USABLE_WINDOWS")),
    claim(README, "| Usable fraction | Below {0.25} surviving, no value is reported |",
          setting("MIN_REPORTABLE_FRACTION")),
    claim(README, "| Acquisition rate | Below {20} fps refused outright; below {27} fps flagged; "
                  "above {33} fps flagged",
          setting("MIN_FPS_WARN"), setting("MIN_FPS_ACCEPT"), setting("MAX_FPS_ACCEPT")),
    claim(README, "| Framing | A face box clamped by more than {2%} of its side is refused |",
          setting("MAX_BOX_SIDE_LOST", scale=100)),
    claim(README, "| Face found | The face is looked for in {12} frames spread over the capture: "
                  "found in {9} or fewer, the capture is refused; in {10} or {11}, flagged. The "
                  "command line's `camera`, a diagnostic, looks only at {12} frames before it "
                  "starts |",
          setting("N_DETECT_FRAMES"),
          derived(lambda share, n: math.ceil(share * n) - 1, setting("FACE_SAMPLES_REJECT"),
                  setting("N_DETECT_FRAMES")),
          derived(lambda share, n: math.ceil(share * n), setting("FACE_SAMPLES_REJECT"),
                  setting("N_DETECT_FRAMES")),
          derived(lambda share, n: math.ceil(share * n) - 1, setting("FACE_SAMPLES_WARN"),
                  setting("N_DETECT_FRAMES")),
          setting("N_DETECT_FRAMES")),
    claim(README, "more than {5%} of it outside is flagged",
          setting("FACE_OUTSIDE_WARN", scale=100)),
    claim(README, "| Frame aspect | A frame outside {1.20}-{1.90} width to height",
          setting("TRAIN_ASPECT_RANGE", 0), setting("TRAIN_ASPECT_RANGE", 1)),
    claim(README, "moves {1.7} px or more per window, or {0.9} px or more with a regular rhythm",
          setting("MOTION_REJECT_PX"), setting("MOTION_PERIODIC_PX")),

    # Respiratory rate, behind a switch.
    claim(README, "shorter side {120} px, averaged to about {10} fps",
          constant(TORSO, "SHORT_SIDE_PX"), constant(TORSO, "BLOCK_RATE_HZ")),
    claim(README, "so does a capture\nunder {55} s, one with less than {8%} of the frame's height "
                  "below the face box, or one with no\nrhythm between {6} and {42} breaths/min",
          constant(TORSO, "MIN_SECONDS"), constant(TORSO, "MIN_TORSO_SHARE", scale=100),
          constant(RESPIRATION, "RESP_LOW_HZ", scale=60),
          constant(RESPIRATION, "RESP_HIGH_HZ", scale=60)),
    claim(README, "(NB_P3_40: {54} of {56} held-out\nrecordings within {2} breaths/min",
          readout_a("within_2"), summary(BREATHING, "held_out", "scored"), defined(CRITERION)),

    # The model.
    claim(README, "parameters:  {768,577} ({3.11} MB)",
          computed(physnet_parameters),
          summary(LOW_HR, "provenance", "weights", "bytes", scale=1e-6)),
    claim(README, "{160} frames of a {72}×{72} face crop at {30} fps",
          setting("CLIP_LEN"), setting("TARGET_SIZE"), setting("TARGET_SIZE"),
          setting("TARGET_FPS")),
    claim(README, "retrained on v2's corpora with {240} VitalVideos subjects added",
          counted(VITALVIDEOS_SPLIT, {"split": "train"})),
    claim(README, "| RhythmFormer | **{4.26}** | {2.14} | {5.77} | {4.68} | {3.33} M |",
          best_shared(RHYTHMFORMER), best_on(RHYTHMFORMER, "DLCN"),
          best_on(RHYTHMFORMER, "MCD"), best_on(RHYTHMFORMER, "UBFC-rPPG"),
          rhythmformer_parameters()),
    claim(README, "| **PhysNet v2** | **{5.22}** | {3.08} | {6.84} | {3.13} | **{0.77} M** |",
          best_shared(V2, "baseline"), best_on(V2, "DLCN", "baseline"),
          best_on(V2, "MCD", "baseline"), best_on(V2, "UBFC-rPPG", "baseline"),
          computed(physnet_parameters, scale=1e-6)),
    claim(README, "| PhysFormer v2 | {5.63} | {2.88} | {7.70} | {3.12} | — |",
          best_shared(PHYSFORMER_V2), best_on(PHYSFORMER_V2, "DLCN"),
          best_on(PHYSFORMER_V2, "MCD"), best_on(PHYSFORMER_V2, "UBFC-rPPG")),
    claim(README, "| PhaseNet (SNR) | {6.15} | {2.88} | {8.56} | {4.68} | — |",
          best_shared(PHASENET, "snr"), best_on(PHASENET, "DLCN", "snr"),
          best_on(PHASENET, "MCD", "snr"), best_on(PHASENET, "UBFC-rPPG", "snr")),
    claim(README, "| RhythmMamba v2 | {7.50} | {6.56} | {8.30} | {3.12} | — |",
          best_shared(RHYTHMMAMBA_V2), best_on(RHYTHMMAMBA_V2, "DLCN"),
          best_on(RHYTHMMAMBA_V2, "MCD"), best_on(RHYTHMMAMBA_V2, "UBFC-rPPG")),
    claim(README, "The UBFC-rPPG column rests on {7} validation subjects and barely depends on "
                  "the model: two\npairs of models score identically ({3.12} and {4.68}), and from "
                  "epoch {8} on v2's own figure was\nalways {3.118}, {3.134} or {4.685}.",
          counted(SPLIT, {"dataset": "UBFC-rPPG", "split": "val"}, distinct="subject"),
          same(best_on(PHYSFORMER_V2, "UBFC-rPPG"), best_on(RHYTHMMAMBA_V2, "UBFC-rPPG")),
          same(best_on(RHYTHMFORMER, "UBFC-rPPG"), best_on(PHASENET, "UBFC-rPPG", "snr")),
          three_values_from(), baseline_values(0), baseline_values(1), baseline_values(2)),
    claim(README, "TYrPPG and EfficientPhys were dropped at the screen stage - {10.77} and {12.71} "
                  "shared MAE",
          screen_best(SCREEN_TYRPPG), screen_best(SCREEN_EFFICIENTPHYS)),
    claim(README, "used: it has {4.3}× the parameters",
          derived(lambda larger, smaller: larger / smaller, rhythmformer_parameters(),
                  computed(physnet_parameters, scale=1e-6))),
    claim(README, "PhysNet gives up {0.96} bpm for that.",
          derived(lambda chosen, best: chosen - best, best_shared(V2, "baseline"),
                  best_shared(RHYTHMFORMER))),
    claim(README, "| PhysNet | {7.31} | **{5.22}** |",
          screen_best(SCREEN_PHYSNET), best_shared(V2, "baseline")),
    claim(README, "| PhysFormer | {9.71} | **{5.63}** |",
          screen_best(SCREEN_PHYSFORMER), best_shared(PHYSFORMER_V2)),
    claim(README, "| PhaseNet | {10.32} | **{6.15}** |",
          best_shared(PHASENET, "native"), best_shared(PHASENET, "snr")),
    claim(README, "| RhythmMamba | {6.83} | {7.50} |",
          screen_best(SCREEN_RHYTHMMAMBA), best_shared(RHYTHMMAMBA_V2)),
    claim(README, "screen's {148} subjects against the SNR runs' {157}, with {66} in both",
          same(printed(SCREEN_PHYSNET, r"val subjects: (\d+)"),
               computed(lambda repo: len(screen_validation(repo)))),
          counted(SPLIT, {"split": "val", "dataset": ("DLCN", "MCD", "UBFC-rPPG", "PhysDrive")},
                  distinct=("dataset", "subject")),
          computed(in_both_validation_sets)),

    # What it cannot do.
    claim(README, "On the {236}\n> of {300} VitalVideos-WW recordings",
          summary(VARIABILITY, "funnel", "primary"), summary(VARIABILITY, "n_recordings")),
    claim(README, "SDNN: within {10%} of a contact PPG in {9%} of recordings ({95%} interval "
                  "{6}-{14%}; within {20%}:\n> {18%}).",
          summary(VARIABILITY, "settings", "tolerance", scale=100),
          stage("ppg", "sdnn", "within_10", scale=100), defined(LEVEL),
          stage("ppg", "sdnn", "within_10_low", scale=100),
          stage("ppg", "sdnn", "within_10_high", scale=100),
          summary(VARIABILITY, "settings", "tolerance_reported", scale=100),
          stage("ppg", "sdnn", "within_20", scale=100)),
    claim(README, "strata, RMSSD at {3%} - is in the",
          stage("ppg", "rmssd", "within_10", scale=100)),
    claim(README, "subset ({90%} of beats found, {46.5} ms of\njitter against {20}–{27} ms of "
                  "RMSSD)",
          summary(FROM_VIDEO, "methods", "physnet", "match_rate", scale=100),
          summary(FROM_VIDEO, "methods", "physnet", "timing_ms"),
          summary(SAMPLING_CEILING, "ecg", "rmssd_ms", "median"),
          summary(SAMPLING_CEILING, "reference", "rmssd_ms")),
    claim(README, "to 30 Hz costs {3%} of RMSSD when",
          summary(SAMPLING_CEILING, "beat_times", "sub_sample", "30", "rmssd_error_share",
                  scale=100)),
    claim(README, "a median {15} ms, while the variability at rest is small (median\nECG SDNN "
                  "{24} ms)",
          stage("timing", "timing_ms", "median"),
          summary(VARIABILITY, "floor", "reference_sdnn_ms", "median")),
    claim(README, "PhysNet v2 had timed beats to a median {8} ms and landed SDNN within {10%} of "
                  "a\nfinger oximeter's in {8} of {12} stationary recordings",
          stationary("beats", "timing_ms", "median"), defined(CRITERION),
          derived(lambda share, n: share * n, stationary("whole", "sdnn", "within_10"),
                  stationary("whole", "n_spans")),
          stationary("whole", "n_spans")),
    claim(README, "it put {54} of {56}\nheld-out VitalVideos-WW recordings within {2} "
                  "breaths/min of a waist belt ({95%} interval\n{88}–{99%}; a constant at the "
                  "training median: {39%})",
          readout_a("within_2"), summary(BREATHING, "held_out", "scored"), defined(CRITERION),
          defined(LEVEL), readout_a("wilson_95", 0, scale=100),
          readout_a("wilson_95", 1, scale=100), constant_share()),
    claim(README, "only {7} of the {56} breathe at {8} or fewer or {25} or more breaths/min",
          total(summary(BREATHING, "held_out", "strata", "a", "belt rate", "<=8", "n"),
                summary(BREATHING, "held_out", "strata", "a", "belt rate", ">=25", "n")),
          summary(BREATHING, "held_out", "scored"),
          defined("a stratum's bound"), defined("a stratum's bound")),
    claim(README, "Zero-shot on PhysDrive: {27.79} bpm MAE, {+24.82} bias,\nr = {0.11}",
          v2_validation("PhysDrive", "MAE"), v2_validation("PhysDrive", "bias"),
          v2_validation("PhysDrive", "Pearson_r")),
    claim(README, "recordings reported at Fitzpatrick 1-6 were "
                  "{100}/{100}/{100}/{100}/{96}/{61%}, and reported\nvalues were {0.3}-{0.6} bpm "
                  "off on average at types 1-5 and {2.1} bpm at type 6",
          *(reporting("by_fitzpatrick", str(k), "reported_share", scale=100) for k in range(1, 7)),
          derived(min, *(reporting("by_fitzpatrick", str(k), "mean_abs_error")
                         for k in range(1, 6))),
          derived(max, *(reporting("by_fitzpatrick", str(k), "mean_abs_error")
                         for k in range(1, 6))),
          reporting("by_fitzpatrick", "6", "mean_abs_error")),
    claim(README, "at type 6 is {10.5} bpm against {0.5}-{1.0} at types 1-4",
          skin(6), derived(min, *(skin(k) for k in (1, 2, 3, 4))),
          derived(max, *(skin(k) for k in (1, 2, 3, 4)))),
    claim(README, "the one outdoor site ({79%} reported there,\n{98}-{99%} indoors)",
          reporting("by_site", "CH*", "reported_share", scale=100),
          derived(min, *(reporting("by_site", site, "reported_share", scale=100)
                         for site in ("CRC/SCH/BET", "MOL/RING"))),
          derived(max, *(reporting("by_site", site, "reported_share", scale=100)
                         for site in ("CRC/SCH/BET", "MOL/RING")))),
    claim(README, "references stay below 120 bpm ({13} of {296} above 100)",
          summary(VITALVIDEOS, "reference_hr", "above_100"),
          summary(VITALVIDEOS, "reference_hr", "n")),
    claim(README, "ECG-Fitness has {18} recordings above {120} bpm in its primary set,\nbut {15} "
                  "are during exercise, and the app now reports none of them: the motion gate\n"
                  "refuses {14} and the quality gates the other {4}.",
          refused("above", "recordings"), refused("above_bpm"),
          total(*(refused("above", "by_activity", code) for code in ("02", "04", "05", "06"))),
          refused("above", "refused_by", "motion"),
          refused("above", "statuses", "insufficient_quality")),
    claim(README, "the regression set ({90}-{123} bpm) reads low on\naverage ({−0.78} bpm)",
          computed(lambda repo: min(regression_references(repo))),
          computed(lambda repo: max(regression_references(repo))),
          summary(UBFC_REGRESSION, "mean_error")),
    claim(README, "Below\n{60} bpm PhysNet v2 kept a reading within {10%} of the reference in "
                  "{64%} of windows, against {86%}\nat {65}-{90} bpm: inconclusive against the "
                  "{10}-point bar",
          summary(LOW_HR, "settings", "classes", "low_below"),
          summary(LOW_HR, "settings", "tolerance", scale=100),
          summary(LOW_HR, "sets", "VitalVideos-WW", "estimators", "hr_physnet_v2", "classes",
                  "low", "share_good", scale=100),
          summary(LOW_HR, "sets", "VitalVideos-WW", "estimators", "hr_physnet_v2", "classes",
                  "typical", "share_good", scale=100),
          summary(LOW_HR, "settings", "classes", "typical", 0),
          summary(LOW_HR, "settings", "classes", "typical", 1),
          derived(abs, summary(LOW_HR, "settings", "bar_points"))),
    claim(README, "{9} of {10} recordings kept their reading within {0.72} bpm",
          derived(lambda base, lost: base - lost, rung("R2", "hr_physnet_v2", "base_reported"),
                  rung("R2", "hr_physnet_v2", "lost")),
          rung("R2", "hr_physnet_v2", "base_reported"),
          rung("R2", "hr_physnet_v2", "max_move")),
    claim(README, "POS lost {6} of {10}",
          rung("R2", "hr_spectral", "lost"), rung("R2", "hr_spectral", "base_reported")),
    claim(README, "from {60} fps crops and told the true rate, v2 holds down to {24} fps, below "
                  "the {27} fps warning;",
          summary(FRAME_RATE, "settings", "native_fps"),
          summary(FRAME_RATE, "verdict", "lowest_holding_rate"),
          setting("MIN_FPS_ACCEPT")),
    claim(README, "refuses {27} of {28} bike and\nelliptical recordings and {12} of {19} rowing "
                  "ones",
          refused("by_activity_group", "05/06", "refused_by", "motion"),
          total(activity("05"), activity("06")),
          refused("by_activity_group", "02/04", "refused_by", "motion"),
          total(activity("02"), activity("04"))),

    # Verification.
    claim(README, "`{0.00} / {100%} / {0.0} ms`",
          defined("a reference compared with itself: no error, full agreement"),
          defined("a reference compared with itself: no error, full agreement"),
          defined("a reference compared with itself: no error, full agreement")),
    claim(README, "reproduces NB_P3_39's {240} readings exactly",
          summary(BREATHING_DEV, "recordings")),

    # Research arc.
    claim(README, "a correct slope at {38%} worse MAE", worse("mae")),
    claim(README, "validation bias is {+0.40} bpm on DLCN and {+0.45} on\nMCD-rPPG",
          v2_validation("DLCN", "bias"), v2_validation("MCD", "bias")),

    # Data sources.
    claim(README, "a {6}-subject subset checked through the app, {3} of them trained on",
          subjects(mcd_subset), trained(mcd_subset, "MCD")),
    claim(README, "an {8}-subject regression set, {6} of them trained on",
          subjects(ubfc_regression), trained(ubfc_regression, "UBFC-rPPG")),
    claim(README, "frozen {240}/{60} split",
          counted(VITALVIDEOS_SPLIT, {"split": "train"}),
          counted(VITALVIDEOS_SPLIT, {"split": "val"})),
]

CARD_1 = [
    # Input contract, architecture and training reference: the frozen app's model spec.
    claim(CARD, "input shape: {3} x {240}\nchannels: POS, CHROM, GREEN\nwindow: {8} seconds\n"
                "normalization: per-window z-score\ntarget_frames: {240}\noutput clamp: {40} to "
                "{180} bpm",
          spec("input", "in_channels"), spec("input", "target_frames"),
          spec("input", "window_seconds"), spec("input", "target_frames"),
          spec("output", "clamp_min"), spec("output", "clamp_max")),
    claim(CARD, "bandpass filtering from {0.7} Hz to {3.5} Hz\n- latest {8}-second model window "
                "resampled to {240} frames",
          spec("preprocessing", "bandpass_low_hz"), spec("preprocessing", "bandpass_high_hz"),
          spec("input", "window_seconds"), spec("input", "target_frames")),
    claim(CARD, "cnn_channels: {16}\nfreq_channels: {64}\nd_model: {80}\nn_heads: {4}\n"
                "n_layers: {4}\ndim_feedforward: {256}\ndropout: {0.11331939348791525}\n"
                "hr_min: {40.0}\nhr_max: {180.0}\nmax_positional_length: {300}",
          *(spec("architecture_params", key) for key in (
              "cnn_channels", "freq_channels", "d_model", "n_heads", "n_layers",
              "dim_feedforward", "dropout", "hr_min", "hr_max", "max_positional_length"))),
    claim(CARD, "best_n_epochs: {50}\nbest_val_mae: {6.900240182876587}",
          spec("training_reference", "best_n_epochs"),
          spec("training_reference", "best_val_mae")),

    # Evaluation summary: the Round 4 notebook's test set.
    claim(CARD, "| Window MAE | {6.68} bpm |\n| Subject MAE | {3.37} bpm |",
          round_4(r"Window-level \(n=\d+ windows\):\nMAE : ([\d.]+)"),
          round_4(r"Subject-level metrics \(n=\d+ subjects\):\nMAE : ([\d.]+)")),
    claim(CARD, "| MCD-rPPG | {4.35} bpm |\n| UBFC-rPPG | {3.20} bpm |\n"
                "| UBFC-Phys | {8.70} bpm |\n| ECG-Fitness | {20.33} bpm |",
          *(round_4(rf"\n{name} +\d+ +([\d.]+)")
            for name in ("mcd_rppg", "ubfc_rppg", "ubfc_phys", "ecg_fitness"))),

    # Tracking evidence and acquisition rate: the Phase-2 audit.
    claim(CARD, "A slope near {1.0} means the model\nfollows the reference",
          defined("what a slope of one means")),
    claim(CARD, "| All four datasets | {96} | {0.419} | {0.506} | {12.91} bpm |\n"
                "| App-relevant three | {48} | {0.904} | {0.906} | {5.08} bpm |",
          audited("tracking", "test", "all", "windows"),
          *(tracked("all", STORED, key) for key in ("slope", "pearson_r", "model_mae")),
          audited("tracking", "test", "still", "windows"),
          *(tracked("still", STORED, key) for key in ("slope", "pearson_r", "model_mae"))),
    claim(CARD, "the app-relevant test split here is {48} windows, so the slope estimate carries "
                "a\n  standard error of roughly {0.06}",
          audited("tracking", "test", "still", "windows"), slope_error()),
    claim(CARD, "a larger all-splits run of {360} windows",
          audited("tracking", "all", "still", "windows")),
    claim(CARD, "| Source FPS (~30 Hz) | {0.870} | {0.900} | {5.25} bpm |\n"
                "| 30 Hz | {0.868} | {0.899} | {5.13} bpm |\n"
                "| 20 Hz | {0.635} | {0.749} | {8.40} bpm |",
          *(tracked("still", mode, key) for mode in (SOURCE_RATE, AT_30, AT_20)
            for key in ("slope", "pearson_r", "model_mae"))),
    claim(CARD, "Tracking falls between 30 Hz and 20 Hz (slope {0.868} to {0.635})",
          tracked("still", AT_30, "slope"), tracked("still", AT_20, "slope")),

    # Limitations.
    claim(CARD, "low sampling rates are incompatible with the {0.7}-{3.5} Hz bandpass contract",
          spec("preprocessing", "bandpass_low_hz"), spec("preprocessing", "bandpass_high_hz")),
    claim(CARD, "output clamping to {40}-{180} bpm does not make the model clinically safe",
          spec("output", "clamp_min"), spec("output", "clamp_max")),
    claim(CARD, "At an acquisition rate near 20 Hz the measured slope is about {0.635}.",
          tracked("still", AT_20, "slope")),
    claim(CARD, "measured slope at 20 Hz is {0.635}, not 0", tracked("still", AT_20, "slope")),
    claim(CARD, "| none | {8.40} | {+4.38} | {19.05} | {0.635} |\n"
                "| offset | {8.21} | {-0.02} | {16.33} | {0.635} |\n"
                "| linear | {11.57} | {-0.52} | {26.61} | {1.080} |",
          *(corrected(correction, key) for correction in ("none", "offset", "linear")
            for key in ("mae", "bias", "p90", "slope"))),
    claim(CARD, "costs roughly {38} percent more\nMAE and {40} percent worse p90",
          worse("mae"), worse("p90")),
    claim(CARD, "the model is unbiased near {92} to {98} bpm",
          unbiased("training_buffer_source_fps"), unbiased("training_buffer_sim_20fps")),
    claim(CARD, "For a user with a true HR of\n{65} bpm the systematic error is about {+5.9} bpm "
                "at source FPS and {+13.6} bpm at\n20 Hz.",
          defined("an example heart rate"), error_at("training_buffer_source_fps"),
          error_at("training_buffer_sim_20fps")),
]

CARD_2 = [
    # Model identity and input contract.
    claim(CARD, "size: {3.11} MB, {79} state-dict tensors",
          summary(LOW_HR, "provenance", "weights", "bytes", scale=1e-6),
          computed(physnet_state_tensors)),
    claim(CARD, "parameters: {768,577} ({0.769} M, all trainable)",
          computed(physnet_parameters), computed(physnet_parameters, scale=1e-6)),
    claim(CARD, "input tensor: [1, 3, {160}, {72}, {72}] float32",
          setting("CLIP_LEN"), setting("TARGET_SIZE"), setting("TARGET_SIZE")),
    claim(CARD, "max(w,h) x (1 + {0.6}) padding", setting("CROP_PADDING")),
    claim(CARD, "one median box from {12} sampled frames", setting("N_DETECT_FRAMES")),
    claim(CARD, "clip length: {160} frames\nframe rate: {30} fps; higher is decimated",
          setting("CLIP_LEN"), setting("TARGET_FPS")),
    claim(CARD, "by FFT with {8}x zero-padding and parabolic peak\nrefinement, searched over "
                "{0.66}-{3.0} Hz. Overlapping windows advance by {80} frames",
          setting("FFT_PAD_FACTOR"), setting("HR_LOW_HZ"), setting("HR_HIGH_HZ"),
          setting("WINDOW_STRIDE")),

    # Training reference.
    claim(CARD, "The architecture screen below split {739} subjects and held out {148}.",
          computed(lambda repo: len(screen_subjects(repo))),
          computed(lambda repo: len(screen_validation(repo)))),
    claim(CARD, "so the same shuffle ran\nover {785} subjects and held out {157}",
          counted(SPLIT, {"split": ("train", "val"),
                          "dataset": ("DLCN", "MCD", "UBFC-rPPG", "PhysDrive")},
                  distinct=("dataset", "subject")),
          counted(SPLIT, {"split": "val", "dataset": ("DLCN", "MCD", "UBFC-rPPG", "PhysDrive")},
                  distinct=("dataset", "subject"))),
    claim(CARD, "cross-subject validation, {148} val subjects):",
          printed(SCREEN_PHYSNET, r"val subjects: (\d+)")),
    claim(CARD, "| RhythmMamba | {4.92} M | {6.83} | {0.57} | {2.32} | {10.49} | {4.19} |",
          screen_parameters(SCREEN_RHYTHMMAMBA, "RhythmMamba"), screen_best(SCREEN_RHYTHMMAMBA),
          *(screen_epoch(SCREEN_RHYTHMMAMBA, field) for field in ("r", "DLCN", "MCD", "UBFC"))),
    claim(CARD, "| **PhysNet** | **{0.77} M** | **{7.31}** | {0.59} | {3.24} | {10.69} | "
                "{2.80} |",
          screen_parameters(SCREEN_PHYSNET, "PhysNet"), screen_best(SCREEN_PHYSNET),
          *(screen_epoch(SCREEN_PHYSNET, field) for field in ("r", "DLCN", "MCD", "UBFC"))),
    claim(CARD, "| PhysFormer | {7.38} M | {9.71} | {0.47} | {2.14} | {15.93} | {2.80} |",
          screen_parameters(SCREEN_PHYSFORMER, "PhysFormer"), screen_best(SCREEN_PHYSFORMER),
          *(screen_epoch(SCREEN_PHYSFORMER, field) for field in ("r", "DLCN", "MCD", "UBFC"))),
    claim(CARD, "| TYrPPG | {2.85} M | {10.77} | {0.45} | {7.52} | {13.61} | {2.80} |",
          screen_parameters(SCREEN_TYRPPG, "TYrPPG"), screen_best(SCREEN_TYRPPG),
          *(screen_epoch(SCREEN_TYRPPG, field) for field in ("r", "DLCN", "MCD", "UBFC"))),
    claim(CARD, "| EfficientPhys | {2.16} M | {12.71} | {0.39} | {2.93} | {20.77} | {2.80} |",
          screen_parameters(SCREEN_EFFICIENTPHYS, "EfficientPhys"),
          screen_best(SCREEN_EFFICIENTPHYS),
          *(screen_epoch(SCREEN_EFFICIENTPHYS, field) for field in ("r", "DLCN", "MCD", "UBFC"))),
    claim(CARD, "score exactly {2.80} on UBFC-rPPG, whose {8} validation subjects cannot",
          same(*(screen_epoch(notebook, "UBFC") for notebook in
                 (SCREEN_PHYSNET, SCREEN_PHYSFORMER, SCREEN_TYRPPG, SCREEN_EFFICIENTPHYS))),
          computed(lambda repo: sum(subject.startswith("UBFC-rPPG/")
                                    for subject in screen_validation(repo)))),
    claim(CARD, "statistically tied with RhythmMamba — {0.48} bpm",
          derived(lambda chosen, best: chosen - best, screen_best(SCREEN_PHYSNET),
                  screen_best(SCREEN_RHYTHMMAMBA))),
    claim(CARD, "trains on {1603} recordings (MCD {959},\nDLCN {609}, UBFC-rPPG {35}) at {3206} "
                "clips per epoch. Best cross-subject validation MAE\n**{5.22} bpm at epoch "
                "{27}**",
          training_set("baseline", r"(\d+) by ds"),
          training_set("baseline", r"\d+ by ds \{'MCD': (\d+)"),
          training_set("baseline", r"[^\n]*'DLCN': (\d+)"),
          training_set("baseline", r"[^\n]*'UBFC-rPPG': (\d+)"),
          training_set("baseline", r"[^\n]*clips/epoch (\d+)"),
          best_shared(V2, "baseline"),
          printed(V2, r"\[baseline\] DONE \| best shared MAE [\d.]+ @ep ?(\d+)")),
    claim(CARD, "| MCD-rPPG | {10.69} | **{6.84}** | {-3.85} |",
          comparison("MCD", "v1_screen"), comparison("MCD", "baseline"), change("MCD")),
    claim(CARD, "| DLCN | {3.24} | **{3.08}** | {-0.16} |",
          comparison("DLCN", "v1_screen"), comparison("DLCN", "baseline"), change("DLCN")),
    claim(CARD, "| UBFC-rPPG | {2.80} | {3.13} | {+0.33} |",
          comparison("UBFC-rPPG", "v1_screen"), comparison("UBFC-rPPG", "baseline"),
          change("UBFC-rPPG")),
    claim(CARD, "| shared-3 (checkpoint metric) | {7.31} | **{5.22}** | {-2.09} |",
          comparison("shared-3 (ckpt metric)", "v1_screen"),
          comparison("shared-3 (ckpt metric)", "baseline"), change("shared-3 (ckpt metric)")),
    claim(CARD, "| PhysDrive (zero-shot) | not run | {27.79} | — |",
          comparison("PhysDrive", "baseline")),
    claim(CARD, "v1's is the screen's ({148}\nsubjects, {425} recordings), v2's is NB_P3_18's "
                "({157} subjects, {475} recordings with\nPhysDrive's), and {66} subjects are "
                "in both",
          printed(SCREEN_PHYSNET, r"val subjects: (\d+)"),
          printed(SCREEN_PHYSNET, r"val recs: (\d+)"),
          counted(SPLIT, {"split": "val", "dataset": ("DLCN", "MCD", "UBFC-rPPG", "PhysDrive")},
                  distinct=("dataset", "subject")),
          v2_validation("ALL", "n"), computed(in_both_validation_sets)),
    claim(CARD, "from epoch {8} on, NB_P3_18 printed only\n{3.118}, {3.134} or {4.685} for it.",
          three_values_from(), baseline_values(0), baseline_values(1), baseline_values(2)),
    claim(CARD, "architecture screened: {10.69} down to {6.84} bpm. The same substitution on "
                "PhysFormer\nmoved its MCD figure from {15.93} to {7.70} (NB_P3_20, across the "
                "same change of split),\nand the SNR recipe moved PhaseNet's from its own loss's "
                "{15.49} to {8.56} in one notebook on\none split (NB_P3_23)",
          comparison("MCD", "v1_screen"), best_on(V2, "MCD", "baseline"),
          screen_epoch(SCREEN_PHYSFORMER, "MCD"), best_on(PHYSFORMER_V2, "MCD"),
          best_on(PHASENET, "MCD", "native"), best_on(PHASENET, "MCD", "snr")),
    claim(CARD, "Validation agreement for the shipped run, {475} windows:",
          v2_validation("ALL", "n")),
    claim(CARD, "| Dataset | n | MAE | RMSE | Bias | {95%} limits of agreement | Pearson r |",
          defined(LEVEL)),
    claim(CARD, "| DLCN | {168} | {3.08} | {9.19} | {+0.40} | {-17.64} to {+18.44} | {0.80} |",
          *(v2_validation("DLCN", column) for column in V2_COLUMNS)),
    # The table NB_P3_18 printed rounds MCD's 6.835 down; its DONE line holds it to three places.
    claim(CARD, "| MCD-rPPG | {232} | {6.84} | {15.05} | {+0.45} | {-29.10} to {+30.01} | "
                "{0.54} |",
          v2_validation("MCD", "n"), best_on(V2, "MCD", "baseline"),
          *(v2_validation("MCD", column) for column in V2_COLUMNS[2:])),
    claim(CARD, "| UBFC-rPPG | {7} | {3.13} | {5.86} | {-3.13} | {-13.63} to {+7.36} | {0.97} |",
          *(v2_validation("UBFC-rPPG", column) for column in V2_COLUMNS)),
    claim(CARD, "| PhysDrive (zero-shot) | {68} | {27.79} | {38.20} | {+24.82} | {-32.53} to "
                "{+82.16} | {0.11} |",
          *(v2_validation("PhysDrive", column) for column in V2_COLUMNS)),
    claim(CARD, "| all | {475} | {8.45} | {18.71} | {+3.87} | {-32.04} to {+39.78} | {0.42} |",
          *(v2_validation("ALL", column) for column in V2_COLUMNS)),
    claim(CARD, "Adding {198} PhysDrive recordings to the\ntraining mix (`plus_physdrive`, "
                "{1801} recordings) improved PhysDrive itself from {27.79}\nto {19.19} bpm but "
                "collapsed everything else: DLCN {3.08} to {11.52}, MCD {6.84} to {13.98},\n"
                "UBFC-rPPG {3.13} to {22.61}",
          training_set("plus_physdrive", r"[^\n]*'PhysDrive': (\d+)"),
          training_set("plus_physdrive", r"(\d+) by ds"),
          comparison("PhysDrive", "baseline"), comparison("PhysDrive", "plus_physdrive"),
          comparison("DLCN", "baseline"), comparison("DLCN", "plus_physdrive"),
          comparison("MCD", "baseline"), comparison("MCD", "plus_physdrive"),
          comparison("UBFC-rPPG", "baseline"), comparison("UBFC-rPPG", "plus_physdrive")),

    # Evaluation: the UBFC-rPPG regression set.
    *(claim(CARD, row, *(regression(subject, key)
                               for key in ("value", "reference_hr", "error", "mae")))
      for subject, row in (
          ("11", "| 11 | {120.18} | {123.33} | {-3.15} | {2.32} | ok |"),
          ("13", "| 13 | {108.40} | {108.63} | {-0.23} | {1.04} | ok |"),
          ("24", "| 24 | {106.32} | {108.98} | {-2.66} | {2.38} | unstable |"),
          ("25", "| 25 | {89.02} | {90.43} | {-1.41} | {1.46} | ok |"),
          ("34", "| 34 | {115.87} | {115.80} | {+0.07} | {0.43} | ok |"),
          ("35", "| 35 | {109.17} | {108.23} | {+0.95} | {0.70} | ok |"),
          ("42", "| 42 | {97.30} | {96.96} | {+0.34} | {0.43} | ok |"),
          ("47", "| 47 | {111.24} | {111.41} | {-0.17} | {1.16} | ok |"))),
    claim(CARD, "| **mean** | | | **{-0.784}** | **{1.239}** | |",
          summary(UBFC_REGRESSION, "mean_error"), summary(UBFC_REGRESSION, "mean_mae")),
    claim(CARD, "(window MAE {2.38} and {1.46});",
          regression("24", "mae"), regression("25", "mae")),

    # Evaluation: the MCD-rPPG subset.
    claim(CARD, "**MCD-rPPG subset, {6} subjects across {12} recordings**",
          subjects(mcd_subset), subset("all", "n_recordings")),
    claim(CARD, "windows               {762}           {786}",
          subset("all", "primary", "window", "n"), subset("all", "sensitivity", "window", "n")),
    claim(CARD, "per-window HR MAE     {1.34} bpm      {1.41} bpm",
          subset("all", "primary", "window", "mae"),
          subset("all", "sensitivity", "window", "mae")),
    claim(CARD, "per-window HR RMSE    {3.20} bpm      {3.46} bpm",
          subset("all", "primary", "window", "rmse"),
          subset("all", "sensitivity", "window", "rmse")),
    claim(CARD, "capture-level MAE     {0.25} bpm      {0.25} bpm",
          subset("all", "primary", "recording", "mae"),
          subset("all", "sensitivity", "recording", "mae")),
    claim(CARD, "recordings reporting  {12} / {12}",
          subset("all", "n_reporting"), subset("all", "n_recordings")),
    claim(CARD, "the primary window MAE is {1.10} bpm\n(RMSE {3.13}), and on the three inside "
                "it {1.59} ({3.27}). POS, through the same gates,\nreports {7} of the {12} "
                "recordings (primary window MAE {8.78}, RMSE {17.73}).",
          subset("outside_v2_training", "primary", "window", "mae"),
          subset("outside_v2_training", "primary", "window", "rmse"),
          subset("inside_v2_training", "primary", "window", "mae"),
          subset("inside_v2_training", "primary", "window", "rmse"),
          subset("all", "n_reporting", path=MCD_SUBSET_POS),
          subset("all", "n_recordings", path=MCD_SUBSET_POS),
          subset("all", "primary", "window", "mae", path=MCD_SUBSET_POS),
          subset("all", "primary", "window", "rmse", path=MCD_SUBSET_POS)),
    claim(CARD, "declare\n{24} fps while their frames were taken at {29.5}-{29.8}",
          same(*(summary(MCD_SUBSET, "claimed_rate", "rates", i, "claimed_fps")
                 for i in (0, 2, 3))),
          derived(min, *(summary(MCD_SUBSET, "claimed_rate", "rates", i, "clock_fps")
                         for i in (0, 2, 3))),
          derived(max, *(summary(MCD_SUBSET, "claimed_rate", "rates", i, "clock_fps")
                         for i in (0, 2, 3)))),

    claim(CARD, "{5.35}-{5.50}-second window or a 3-minute median.",
          summary(MCD_SUBSET, "settings", "window_seconds", 0),
          summary(MCD_SUBSET, "settings", "window_seconds", 1)),

    # Evaluation: UBFC-Phys.
    claim(CARD, "**Held-out UBFC-Phys, {168} recordings.**",
          total(*(summary(UBFC_PHYS, "reference_accepted", task, "total")
                  for task in ("T1", "T2", "T3")))),
    claim(CARD, "whole corpus: {56} subjects",
          summary(UBFC_PHYS, "reference_accepted", "T1", "total")),
    claim(CARD, "the video runs at {35.138} fps, which is not decimated, so each\n{160}-frame "
                "window spans {4.55} s against the {5.33} s the model was trained on.",
          summary(UBFC_PHYS, "settings", "fps", 0), setting("CLIP_LEN"),
          summary(UBFC_PHYS, "settings", "window_seconds", 0),
          summary(UBFC_PHYS, "settings", "training_window_seconds")),
    claim(CARD, "(T1 {54} of {56}, T2 {33} of {56}, T3 {41} of {56})",
          *(summary(UBFC_PHYS, "reference_accepted", task, key)
            for task in ("T1", "T2", "T3") for key in ("accepted", "total"))),
    claim(CARD, "| Bias | {95%} limits of agreement | Pearson r | Recording MAE |",
          defined(LEVEL)),
    *(claim(CARD, row,
            *(phys(task, "window", key, path=path)
              for key in ("n", "mae", "rmse", "bias", "loa_low", "loa_high", "r")),
            phys(task, "recording", "mae", path=path), phys(task, "recording", "n", path=path),
            phys(task, "n_recordings", path=path))
      for task, path, row in (
          ("T1", UBFC_PHYS,
           "| T1 rest | PhysNet v2 | {3474} | {6.97} | {12.71} | {+4.46} | {-18.86} to {+27.79} | "
           "{0.66} | {3.93} | {54} / {54} |"),
          ("T1", UBFC_PHYS_POS,
           "| T1 rest | POS | {3475} | {6.96} | {12.34} | {+2.79} | {-20.78} to {+26.36} | "
           "{0.66} | {3.65} | {54} / {54} |"),
          ("T2", UBFC_PHYS,
           "| T2 speech | PhysNet v2 | {1312} | {22.26} | {30.98} | {+18.58} | {-30.02} to "
           "{+67.19} | {0.22} | {12.95} | {27} / {33} |"),
          ("T2", UBFC_PHYS_POS,
           "| T2 speech | POS | {1308} | {19.11} | {26.54} | {-1.99} | {-53.89} to {+49.90} | "
           "{0.06} | {8.22} | {20} / {33} |"),
          ("T3", UBFC_PHYS,
           "| T3 arithmetic | PhysNet v2 | {1817} | {15.86} | {24.06} | {+11.25} | {-30.46} to "
           "{+52.95} | {0.30} | {6.42} | {40} / {41} |"),
          ("T3", UBFC_PHYS_POS,
           "| T3 arithmetic | POS | {1819} | {13.99} | {20.35} | {-2.26} | {-41.91} to {+37.40} | "
           "{0.33} | {4.11} | {34} / {41} |"))),
    claim(CARD, "raises T1 window MAE to {9.28} bpm for PhysNet and {9.08}\nfor POS.",
          summary(UBFC_PHYS, "tasks", "T1", "sensitivity", "window", "mae"),
          summary(UBFC_PHYS_POS, "tasks", "T1", "sensitivity", "window", "mae")),
    claim(CARD, "error is {2.96} bpm for PhysNet and {3.18} for POS, but in {7.4%} of T1 windows "
                "({256} of\n{3474}, in {22} recordings)",
          printed(UBFC_PHYS_REVIEW, r"median per-recording median \|error\|: PhysNet ([\d.]+)"),
          printed(UBFC_PHYS_REVIEW, r"median per-recording median \|error\|: PhysNet [\d.]+, POS "
                                    r"([\d.]+)"),
          printed(UBFC_PHYS_REVIEW, r"shared misses: \d+ \(([\d.]+)\)", scale=100),
          printed(UBFC_PHYS_REVIEW, r"shared misses: (\d+)"),
          printed(UBFC_PHYS_REVIEW, r"T1 primary windows scored by both: (\d+)"),
          printed(UBFC_PHYS_REVIEW, r"shared misses: \d+ \([\d.]+\) in (\d+) recordings")),
    claim(CARD, "of about {4.6} s between video\n  and reference; for s1, shifting removes most "
                "of the error (median {16.7} to {2.0} bpm).",
          *(printed(UBFC_PHYS_REVIEW, r"(?m)^s1_T1 +(?P<lag>-?[\d.]+) +(?P<before>[\d.]+) +"
                                      r"(?P<shift>-?\d+) +(?P<seconds>-?[\d.]+) +(?P<r>[\d.]+) +"
                                      r"(?P<after>[\d.]+) *$", group=field)
            for field in ("seconds", "before", "after"))),
    claim(CARD, "PhysNet reads the speech task {10.2} bpm above rest on average where the\n"
                "reference shows {5.0} ({21} subjects reported in all three tasks).",
          summary(UBFC_PHYS, "paired_task_effect", "T2-T1", "model_mean"),
          summary(UBFC_PHYS, "paired_task_effect", "T2-T1", "reference_mean"),
          summary(UBFC_PHYS, "paired_task_effect", "n_subjects")),

    # Evaluation: calibration.
    claim(CARD, "Validation bias is {+0.40} bpm on DLCN and {+0.45} on MCD-rPPG, and on the\n"
                "MCD subset above it is near zero across 63-113 bpm (window bias {-0.23} bpm",
          v2_validation("DLCN", "bias"), v2_validation("MCD", "bias"),
          subset("all", "primary", "window", "bias")),
    claim(CARD, "{-0.784} mean signed error\nacross its {8} subjects, {6} of them seen in "
                "training. That set sits at {90}-{123} bpm",
          summary(UBFC_REGRESSION, "mean_error"), subjects(ubfc_regression),
          trained(ubfc_regression, "UBFC-rPPG"),
          computed(lambda repo: min(regression_references(repo))),
          computed(lambda repo: max(regression_references(repo)))),
    claim(CARD, "the largest single error in the set is {-3.15} bpm on\nsubject 11 at {123} bpm",
          derived(min, *(regression(subject, "error")
                         for subject in ("11", "13", "24", "25", "34", "35", "42", "47"))),
          regression("11", "reference_hr")),
    claim(CARD, "v2's validation bias on UBFC-rPPG, {-3.13} bpm over {7} subjects",
          v2_validation("UBFC-rPPG", "bias"),
          counted(SPLIT, {"dataset": "UBFC-rPPG", "split": "val"}, distinct="subject")),
    claim(CARD, "the window bias is **positive**: {+4.46} bpm for PhysNet. The {256} windows",
          phys("T1", "window", "bias"),
          printed(UBFC_PHYS_REVIEW, r"shared misses: (\d+)")),
    claim(CARD, "read on average {29.6} bpm high and\ncarry about {2} bpm of it. Without them, "
                "a split made for description only, PhysNet\nstill reads {+2.46} bpm high at "
                "rest, against {+0.66} for POS.",
          shared_misses("estimator", "error_in_shared_misses"),
          derived(lambda bias, without: bias - without, shared_misses("estimator", "bias"),
                  shared_misses("estimator", "bias_without_shared_misses")),
          shared_misses("estimator", "bias_without_shared_misses"),
          shared_misses("cross_check", "bias_without_shared_misses")),

    # Refusal behaviour.
    claim(CARD, "windows below {0.65} spectral concentration are discarded",
          setting("MIN_CONFIDENCE")),
    claim(CARD, "windows beyond {3} MADs from the median are discarded",
          setting("MAD_OUTLIER_K")),
    claim(CARD, "fewer than {3} surviving windows is not a reading",
          setting("MIN_USABLE_WINDOWS")),
    claim(CARD, "below {0.25} surviving, no value is reported at all",
          setting("MIN_REPORTABLE_FRACTION")),
    claim(CARD, "below {20} fps refused outright, below {27} fps flagged,\n"
                "                         above {33} fps flagged",
          setting("MIN_FPS_WARN"), setting("MIN_FPS_ACCEPT"), setting("MAX_FPS_ACCEPT")),
    claim(CARD, "a box clamped by more than {2%} of its side is refused",
          setting("MAX_BOX_SIDE_LOST", scale=100)),
    claim(CARD, "the face is looked for in {12} frames spread over the capture:\n"
                "                         found in {9} or fewer refused, in {10} or {11} "
                "flagged",
          setting("N_DETECT_FRAMES"),
          derived(lambda share, n: math.ceil(share * n) - 1, setting("FACE_SAMPLES_REJECT"),
                  setting("N_DETECT_FRAMES")),
          derived(lambda share, n: math.ceil(share * n), setting("FACE_SAMPLES_REJECT"),
                  setting("N_DETECT_FRAMES")),
          derived(lambda share, n: math.ceil(share * n) - 1, setting("FACE_SAMPLES_WARN"),
                  setting("N_DETECT_FRAMES"))),
    claim(CARD, "more than {5%} outside it flagged", setting("FACE_OUTSIDE_WARN", scale=100)),
    claim(CARD, "outside {1.20}-{1.90} the capture is flagged off-distribution",
          setting("TRAIN_ASPECT_RANGE", 0), setting("TRAIN_ASPECT_RANGE", 1)),
    claim(CARD, "median crop displacement >= {1.7} px per window, or >= {0.9} px",
          setting("MOTION_REJECT_PX"), setting("MOTION_PERIODIC_PX")),
    claim(CARD, "the error held down\nto {24} fps, and at 22 and 20 fps",
          summary(FRAME_RATE, "verdict", "lowest_holding_rate")),

    # Limitations: variability.
    claim(CARD, "On the {236}\n  > of {300} VitalVideos-WW recordings",
          summary(VARIABILITY, "funnel", "primary"), summary(VARIABILITY, "n_recordings")),
    claim(CARD, "SDNN: within {10%} of a contact PPG in {9%} of recordings ({95%} interval "
                "{6}-{14%}; within {20%}:\n  > {18%}). Against ECG the contact PPG itself lands "
                "within {10%} in {94%} and the camera in {8%},\n  > so the word \"HRV\" is not "
                "earned. POS: {2%}; v3 on the {49} of its {60} validation recordings\n  > "
                "among them: {10%}. Strata not confirmed: all {15} (every Fitzpatrick, site, "
                "age, ECG-SDNN\n  > and signal-quality group); {0} inconclusive. RMSSD is a "
                "negative on this rig: {3%} within\n  > {10%}.",
          summary(VARIABILITY, "settings", "tolerance", scale=100),
          stage("ppg", "sdnn", "within_10", scale=100), defined(LEVEL),
          stage("ppg", "sdnn", "within_10_low", scale=100),
          stage("ppg", "sdnn", "within_10_high", scale=100),
          summary(VARIABILITY, "settings", "tolerance_reported", scale=100),
          stage("ppg", "sdnn", "within_20", scale=100),
          summary(VARIABILITY, "settings", "tolerance", scale=100),
          summary(VARIABILITY, "camera", "floor", "within_10", scale=100),
          stage("ecg", "sdnn", "within_10", scale=100),
          summary(VARIABILITY, "camera", "columns", "pos", "ppg", "sdnn", "within_10", scale=100),
          summary(VARIABILITY, "camera", "columns", "v3", "n"),
          counted(VITALVIDEOS_SPLIT, {"split": "val"}),
          summary(VARIABILITY, "camera", "columns", "v3", "ppg", "sdnn", "within_10", scale=100),
          computed(lambda repo: len(_json(repo, VARIABILITY)["camera"]["strata_not_confirmed"])),
          summary(VARIABILITY, "camera", "strata_inconclusive"),
          stage("ppg", "rmssd", "within_10", scale=100),
          summary(VARIABILITY, "settings", "tolerance", scale=100)),
    claim(CARD, "gates bypassed; {12}\n  > stationary recordings), v2's SDNN had a {+2.6%} "
                "median error with {67%} within {10%} of a\n  > finger oximeter ({58}-{75%} on "
                "{60} s spans).",
          stationary("n_recordings"), stationary("whole", "sdnn", "median", scale=100),
          stationary("whole", "sdnn", "within_10", scale=100), defined(CRITERION),
          stationary("first 60 s", "sdnn", "within_10", scale=100),
          stationary("last 60 s", "sdnn", "within_10", scale=100),
          summary(RICE, "settings", "span_s")),
    claim(CARD, "cannot read as if {9%}\n  were the failures",
          stage("ppg", "sdnn", "within_10", scale=100)),
    claim(CARD, "v2 finds {92%} of the\n  contact PPG's beats within {150} ms but times them to "
                "a median {15} ms, about twice the {8} ms\n  of Rice's still recordings",
          stage("timing", "matched", "median", scale=100),
          summary(VARIABILITY, "settings", "beat_match_s", scale=1000),
          stage("timing", "timing_ms", "median"), stationary("beats", "timing_ms", "median")),
    claim(CARD, "small (median ECG SDNN {24} ms); the darkest skin types (Fitzpatrick 5-6) and "
                "the outdoor\n  site, which are confounded in this set, reach {0%}.",
          summary(VARIABILITY, "floor", "reference_sdnn_ms", "median"),
          same(summary(VARIABILITY, "camera", "strata", "ppg", "fitzpatrick_group", "5-6",
                       "within_10", scale=100),
               summary(VARIABILITY, "camera", "strata", "ppg", "site_group", "CH*", "within_10",
                       scale=100))),
    claim(CARD, "The earlier negative on the {12} MCD\n  subset recordings ({3} of the {6} "
                "subjects in v2's training split: {90%} of reference beats\n  found, {46.5} ms "
                "of jitter against an RMSSD of {20}-{27} ms) was a property of that capture,\n"
                "  not of the model, and {30} fps sampling costs only {3%} of RMSSD",
          summary(FROM_VIDEO, "methods", "physnet", "recordings"),
          trained(mcd_subset, "MCD"), subjects(mcd_subset),
          summary(FROM_VIDEO, "methods", "physnet", "match_rate", scale=100),
          summary(FROM_VIDEO, "methods", "physnet", "timing_ms"),
          summary(SAMPLING_CEILING, "ecg", "rmssd_ms", "median"),
          summary(SAMPLING_CEILING, "reference", "rmssd_ms"), setting("TARGET_FPS"),
          summary(SAMPLING_CEILING, "beat_times", "sub_sample", "30", "rmssd_error_share",
                  scale=100)),

    # Limitations: accuracy, vehicles, elevated heart rate.
    claim(CARD, "standing accuracy ceiling** — {6.84} bpm", best_on(V2, "MCD", "baseline")),
    claim(CARD, "checkpoint scores\n  {27.79} bpm MAE with {+24.82} bpm bias and Pearson r of "
                "{0.11}",
          v2_validation("PhysDrive", "MAE"), v2_validation("PhysDrive", "bias"),
          v2_validation("PhysDrive", "Pearson_r")),
    claim(CARD, "references stay below 120 bpm ({13} of {296} above 100), the training corpora",
          summary(VITALVIDEOS, "reference_hr", "above_100"),
          summary(VITALVIDEOS, "reference_hr", "n")),
    claim(CARD, "ECG-Fitness has {18} primary recordings above {120} bpm, but {15} are\n  during "
                "exercise.",
          refused("above", "recordings"), refused("above_bpm"),
          total(*(refused("above", "by_activity", code) for code in ("02", "04", "05", "06")))),
    claim(CARD, "with the gate it reports none ({14} refused for motion, {4} by the\n  quality "
                "gates)",
          refused("above", "refused_by", "motion"),
          refused("above", "statuses", "insufficient_quality")),
    claim(CARD, "corpus, the regression set ({90}-{123} bpm) reads low on average ({-0.78} "
                "bpm)",
          computed(lambda repo: min(regression_references(repo))),
          computed(lambda repo: max(regression_references(repo))),
          summary(UBFC_REGRESSION, "mean_error")),

    # Limitations: the robustness checks.
    claim(CARD, "*Below {60} bpm*, v2 kept a reading within {10%} of the reference in {63.6%} of "
                "windows ({478} in\n  {42} recordings), against {85.8%} at {65}-{90} bpm: "
                "{-22.2} points, {95%} {-35.8} to {-9.5}, inconclusive\n  against the "
                "{10}-point bar.",
          summary(LOW_HR, "settings", "classes", "low_below"),
          summary(LOW_HR, "settings", "tolerance", scale=100),
          slow("hr_physnet_v2", "classes", "low", "share_good", scale=100),
          slow("hr_physnet_v2", "classes", "low", "windows"),
          slow("hr_physnet_v2", "classes", "low", "recordings"),
          slow("hr_physnet_v2", "classes", "typical", "share_good", scale=100),
          summary(LOW_HR, "settings", "classes", "typical", 0),
          summary(LOW_HR, "settings", "classes", "typical", 1),
          slow("hr_physnet_v2", "low_minus_typical_points", "point"), defined(LEVEL),
          slow("hr_physnet_v2", "low_minus_typical_points", "lower"),
          slow("hr_physnet_v2", "low_minus_typical_points", "upper"),
          derived(abs, summary(LOW_HR, "settings", "bar_points"))),
    claim(CARD, "kept {7.9} points more good windows at low rates than at\n  typical ones",
          slow("hr_spectral", "low_minus_typical_points", "point")),
    claim(CARD, "v2 reads {8.6%} of low windows near\n  twice the rate ({0.3%} at 65-90 bpm)",
          slow("hr_physnet_v2", "classes", "low", "share_doubled", scale=100),
          slow("hr_physnet_v2", "classes", "typical", "share_doubled", scale=100)),
    claim(CARD, "*Re-encoded* from the {12} raw recordings at half size, at the app's recorder "
                "setting (H.264\n  at {0.651} bits per pixel per frame), {9} of the {10} "
                "recordings v2 reported uncompressed kept\n  their reading within {0.72} bpm",
          summary(REENCODE, "settings", "recordings"),
          summary(REENCODE, "settings", "browser_bits_per_pixel_frame"),
          derived(lambda base, lost: base - lost, rung("R2", "hr_physnet_v2", "base_reported"),
                  rung("R2", "hr_physnet_v2", "lost")),
          rung("R2", "hr_physnet_v2", "base_reported"), rung("R2", "hr_physnet_v2", "max_move")),
    claim(CARD, "moved no v2 reading by more than\n  {0.43} bpm (POS {0.49})",
          rung("R1", "hr_physnet_v2", "max_move"), rung("R1", "hr_spectral", "max_move")),
    claim(CARD, "POS lost {4}-{6} of {10} at every lossy rate",
          derived(min, *(rung(name, "hr_spectral", "lost") for name in ("R2", "R3", "R4", "R5"))),
          derived(max, *(rung(name, "hr_spectral", "lost") for name in ("R2", "R3", "R4", "R5"))),
          same(*(rung(name, "hr_spectral", "base_reported")
                 for name in ("R2", "R3", "R4", "R5")))),
    claim(CARD, "v2's error held down to {24} fps\n  (mean change {+0.02} bpm, {95%} {-0.05} to "
                "{+0.11}; {276} recordings reported, as at {30} fps), below\n  the {27} fps "
                "flag.",
          summary(FRAME_RATE, "verdict", "lowest_holding_rate"),
          thinned("hr_physnet_v2", 24, "against_30", "point"), defined(LEVEL),
          thinned("hr_physnet_v2", 24, "against_30", "lower"),
          thinned("hr_physnet_v2", 24, "against_30", "upper"),
          same(thinned("hr_physnet_v2", 24, "reported"), thinned("hr_physnet_v2", 30, "reported")),
          thinned("hr_physnet_v2", 30, "rate"), setting("MIN_FPS_ACCEPT")),
    claim(CARD, "({19} fewer at {24} fps)",
          thinned("hr_spectral", 24, "against_30", "fewer"), thinned("hr_spectral", 24, "rate")),

    # Limitations: skin tone, agreement, exercise, conditions.
    claim(CARD, "(VitalVideos-WW, {300}\n  recordings, zero-shot)",
          summary(VITALVIDEOS, "n_recordings")),
    claim(CARD, "recordings reported at Fitzpatrick 1-6 were "
                "{100}/{100}/{100}/{100}/{96}/{61%}\n  (POS",
          *(reporting("by_fitzpatrick", str(k), "reported_share", scale=100) for k in range(1, 7))),
    claim(CARD, "(POS {100}/{100}/{100}/{97}/{77}/{28%}), the mean error",
          *(reporting("by_fitzpatrick", str(k), "reported_share", scale=100,
                      path=VITALVIDEOS_REPORTING_POS) for k in range(1, 7))),
    claim(CARD, "the mean error of reported values was {0.3}-{0.6} bpm at\n  types 1-5 and "
                "{2.1} bpm at type 6",
          derived(min, *(reporting("by_fitzpatrick", str(k), "mean_abs_error")
                         for k in range(1, 6))),
          derived(max, *(reporting("by_fitzpatrick", str(k), "mean_abs_error")
                         for k in range(1, 6))),
          reporting("by_fitzpatrick", "6", "mean_abs_error")),
    claim(CARD, "window MAE at\n  type 6 is {10.45} bpm against {0.47}-{1.02} at types 1-4",
          skin(6), derived(min, *(skin(k) for k in (1, 2, 3, 4))),
          derived(max, *(skin(k) for k in (1, 2, 3, 4)))),
    claim(CARD, "where {79%} of recordings were reported against {98}-{99%} indoors",
          reporting("by_site", "CH*", "reported_share", scale=100),
          derived(min, *(reporting("by_site", site, "reported_share", scale=100)
                         for site in ("CRC/SCH/BET", "MOL/RING"))),
          derived(max, *(reporting("by_site", site, "reported_share", scale=100)
                         for site in ("CRC/SCH/BET", "MOL/RING")))),
    claim(CARD, "In {7.4%} of UBFC-Phys T1 windows they\n  agree within 5 bpm",
          printed(UBFC_PHYS_REVIEW, r"shared misses: \d+ \(([\d.]+)\)", scale=100)),
    claim(CARD, "it refuses {27} of {28} bike and elliptical recordings, {12} of\n  {19} rowing "
                "and {1} of {33} speaking",
          *(refused("by_activity_group", group, *keys)
            for group in ("05/06", "02/04", "01/03")
            for keys in (("refused_by", "motion"), ("recordings",)))),
    claim(CARD, "wrong readings\n  fall from 14 to {4} and wrong `ok` readings from 6 to {1}",
          wrong_readings("n_off_by_more_than_10"),
          wrong_readings("n_ok_status_off_by_more_than_10")),
    claim(CARD, "window MAE is {6.97}\n  bpm at rest and {22.26} bpm during the speech task, "
                "with Pearson r of {0.66} and {0.22}",
          phys("T1", "window", "mae"), phys("T2", "window", "mae"), phys("T1", "window", "r"),
          phys("T2", "window", "r")),
]

CARD_3 = [
    # Intended use and input contract.
    claim(CARD, "one breathing rate over the capture's first {60} s, read between {6} and "
                "{42} breaths/min",
          torso("READ_SECONDS"), respiration("RESP_LOW_HZ", scale=60),
          respiration("RESP_HIGH_HZ", scale=60)),
    claim(CARD, "to a shorter side of\n                  {120} px, aspect kept",
          torso("SHORT_SIDE_PX")),
    claim(CARD, "blocks of round(fps / {10}) consecutive frames averaged ({3} at {30} fps);\n"
                "                  at least {2} frames per block and {8}-{13} fps after "
                "averaging; the first\n                  {60} s read, nothing under {55} s",
          torso("BLOCK_RATE_HZ"),
          derived(lambda fps, rate: round(fps / rate), setting("TARGET_FPS"),
                  torso("BLOCK_RATE_HZ")),
          setting("TARGET_FPS"), torso("MIN_BLOCK"), torso("REDUCED_FS_RANGE", 0),
          torso("REDUCED_FS_RANGE", 1), torso("READ_SECONDS"), torso("MIN_SECONDS")),
    claim(CARD, "region            at least {8%} of the reduced height below the box",
          torso("MIN_TORSO_SHARE", scale=100)),
    claim(CARD, "development read was {8.3%})", smallest_torso()),
    claim(CARD, "band-passed to {0.08}-{1.0} Hz;\n                  the first {5} principal "
                "components, each read for a spectral peak\n                  within {6}-{42} "
                "breaths/min",
          respiration("BREATH_BAND_HZ", 0), respiration("BREATH_BAND_HZ", 1),
          respiration("N_COMPONENTS"), respiration("RESP_LOW_HZ", scale=60),
          respiration("RESP_HIGH_HZ", scale=60)),

    # Development and evaluation.
    claim(CARD, "(VitalVideos-WW's training split, {208} recordings with a\nconfirmed waist "
                "belt)",
          developed("A", "scored")),
    claim(CARD, "readout A put {197} of {208} within {2} breaths/min\n({94.7%}), against {71} "
                "for the constant.",
          developed("A", "within_2"), developed("A", "scored"), defined(CRITERION),
          developed("A", "share", scale=100), summary(BREATHING_DEV, "baseline_within_2")),
    claim(CARD, "A was ahead on mean absolute error ({0.61} against {0.73} breaths/min)",
          developed("A", "mean_abs_error"), developed("B", "mean_abs_error")),
    claim(CARD, "On the {56} of {60}\n> held-out VitalVideos-WW recordings whose waist belt",
          summary(BREATHING, "held_out", "scored"), summary(BREATHING, "held_out", "recordings")),
    claim(CARD, "> advance: {54} of the {56} recordings it reads ({96.4%}, {95%} interval "
                "{87.9}-{99.0%}; within {1}\n> breath/min {91.1%}), coverage {100.0%}, "
                "against {39.3%} for a constant at the training median",
          readout_a("within_2"), readout_a("scored"), readout_a("share", scale=100),
          defined(LEVEL), readout_a("wilson_95", 0, scale=100),
          readout_a("wilson_95", 1, scale=100), defined("a second agreement criterion"),
          derived(lambda hits, n: 100 * hits / n, readout_a("within_1"), readout_a("scored")),
          readout_a("coverage", scale=100), constant_share()),
    claim(CARD, "(H.264 at {0.65} bits per pixel per\n> frame, {11} recordings)",
          summary(REENCODE, "settings", "browser_bits_per_pixel_frame"),
          summary(BREATHING, "ladder", "rungs", "R2", "recordings")),
    claim(CARD, "Developed on {208} training recordings\n> ({94.7%} within {2} breaths/min)",
          developed("A", "scored"), developed("A", "share", scale=100), defined(CRITERION)),
    claim(CARD, "Mean absolute error {0.53} breaths/min, bias {-0.33}, {95%} limits of "
                "agreement {-4.98} to {+4.32}.",
          readout_a("mean_abs_error"), readout_a("bias"), defined(LEVEL),
          readout_a("limits_of_agreement", 0), readout_a("limits_of_agreement", 1)),
    claim(CARD, "recorder setting ({24} readings, largest difference",
          printed(PACED, r"code parity: (\d+) readings")),
    claim(CARD, "all {12} were read at both, within\n  {0.01} breaths/min of readout A on the "
                "stored frames ({20} `ok`, {4} indicative).",
          printed(PACED, r"read at R0 (\d+) of"),
          printed(PACED, r"largest ([\d.]+) breaths/min -> PASSES"),
          printed(PACED, r"statuses: ok (\d+)"),
          printed(PACED, r"statuses: ok \d+, indicative (\d+)")),
    claim(CARD, "All {20} landscape webcam videos on disk (UBFC-rPPG {8}, MCD-rPPG {12}) leave "
                "more\n  than the {8%} floor below the padded face box (median shares {0.26} "
                "and {0.28}); UBFC-Phys's\n  square 1024x1024 framing clears in {21} of {26}.",
          total(printed(PACED, r"webcam: UBFC-rPPG +(\d+) videos"),
                printed(PACED, r"webcam: MCD-rPPG +(\d+) videos")),
          printed(PACED, r"webcam: UBFC-rPPG +(\d+) videos"),
          printed(PACED, r"webcam: MCD-rPPG +(\d+) videos"),
          torso("MIN_TORSO_SHARE", scale=100),
          printed(PACED, r"webcam: UBFC-rPPG .*?share below the box median ([\d.]+)"),
          printed(PACED, r"webcam: MCD-rPPG .*?share below the box median ([\d.]+)"),
          printed(PACED, r"UBFC-Phys +\d+ videos.*?clear 8%: (\d+) of"),
          printed(PACED, r"UBFC-Phys +(\d+) videos")),
    claim(CARD, "the smallest third of torso regions ({11}-{36} rows of\n  {132}) put {73} of "
                "{74} readings within {2} breaths/min and holds {1} of the {11} misses",
          printed(PACED, r"lowest +\d+ recordings \((\d+)-\d+ rows\)"),
          printed(PACED, r"lowest +\d+ recordings \(\d+-(\d+) rows\)"),
          printed(PACED, r"torso regions \d+-\d+ rows of (\d+)"),
          printed(PACED, r"lowest .*?within 2 breaths/min (\d+) of \d+ read"),
          printed(PACED, r"lowest .*?within 2 breaths/min \d+ of (\d+) read"),
          defined(CRITERION),
          printed(PACED, r"the rule: (\d+) of \d+ misses in the lowest third"),
          printed(PACED, r"the rule: \d+ of (\d+) misses in the lowest third")),
    claim(CARD, "readout A read {8.19}, {11.87}, {15.63}, {19.71} and {23.02}, all `ok`, at most "
                "{0.98}\noff, which meets a rule committed before its results (at least {4} of "
                "{5} "
                "within {2} breaths/min).",
          paced(8), paced(12), paced(16), paced(20), paced(24),
          derived(max, *(off_pace(pace) for pace in (8, 12, 16, 20, 24))),
          printed(PACED, r"meets the rule \(at least (\d+)\)"),
          printed(PACED, r"of the pace in \d+ of (\d+) captures"), defined(CRITERION)),

    # Refusal behaviour.
    claim(CARD, "the face missed in one or two of {12} samples", setting("N_DETECT_FRAMES")),
    claim(CARD, "too short         a capture under {55} s is not read",
          torso("MIN_SECONDS")),
    claim(CARD, "fewer than {2} frames per block, or an averaged rate outside {8}-{13} fps",
          torso("MIN_BLOCK"), torso("REDUCED_FS_RANGE", 0), torso("REDUCED_FS_RANGE", 1)),
    claim(CARD, "too little chest  less than {8%} of the reduced height below the face box",
          torso("MIN_TORSO_SHARE", scale=100)),
    claim(CARD, "no rhythm         no peak between {6} and {42} breaths/min",
          respiration("RESP_LOW_HZ", scale=60), respiration("RESP_HIGH_HZ", scale=60)),
    claim(CARD, "weak rhythm       a concentration below {0.561} is shown",
          torso("INDICATIVE_SHARE")),
    claim(CARD, "The {0.561} cut is the development split's lowest fifth of readout A's "
                "concentration; {10} of\nits {11} misses lay below it. Both held-out misses "
                "did too (there {8} of {10} readings were\nright, against {46} of {46} above "
                "it)",
          same(torso("INDICATIVE_SHARE"),
               summary(BREATHING, "held_out", "concentration", "cuts", 0)),
          derived(lambda right, read: read - right,
                  printed(BREATHING_SCREEN, r"  A: (\d+)/\d+ \(share 0\.26\+\)"),
                  printed(BREATHING_SCREEN, r"  A: \d+/(\d+) \(share 0\.26\+\)")),
          derived(lambda n, hits: n - hits, developed("A", "scored"),
                  developed("A", "within_2")),
          band(0, "right"), band(0, "read"),
          total(*(band(i, "right") for i in range(1, 5))),
          total(*(band(i, "read") for i in range(1, 5)))),

    # Limitations.
    claim(CARD, "belt was confirmed for {17} of {18} participants aged 40 or under against "
                "{9} of {12} over\n  60), only {7} of the {56} breathe at {8} or fewer or "
                "{25} or more breaths/min",
          summary(BREATHING, "held_out", "strata", "a", "age", "<=40", "n"),
          summary(VITALVIDEOS_HELD_OUT, "strata", "age_band", "<=40", "n_recordings"),
          summary(BREATHING, "held_out", "strata", "a", "age", ">60", "n"),
          summary(VITALVIDEOS_HELD_OUT, "strata", "age_band", ">60", "n_recordings"),
          total(summary(BREATHING, "held_out", "strata", "a", "belt rate", "<=8", "n"),
                summary(BREATHING, "held_out", "strata", "a", "belt rate", ">=25", "n")),
          summary(BREATHING, "held_out", "scored"),
          defined("a stratum's bound"), defined("a stratum's bound")),
    claim(CARD, "median {4.5} of 240 rows below the face box, and only {6} of {12} could be "
                "read",
          summary(BREATHING, "iphone", "rows", "median"), summary(BREATHING, "iphone", "read"),
          summary(BREATHING, "iphone", "recordings")),
    claim(CARD, "in development they were right together in {188} of {208}.",
          printed(BREATHING_SCREEN,
                  r"A against B, both read in \d+: within 2 of each other \d+ \| both right (\d+)"),
          printed(BREATHING_SCREEN, r"A against B, both read in (\d+):")),
    claim(CARD, "The {8%} floor sits near the smallest\n  torso region development read "
                "({8.3%})",
          torso("MIN_TORSO_SHARE", scale=100), smallest_torso()),
    claim(CARD, "the {8}-{13} fps band around the {10} fps it read, and\n  the {55} s minimum "
                "just under the {60} s it read",
          torso("REDUCED_FS_RANGE", 0), torso("REDUCED_FS_RANGE", 1), respiration("FULL_FS"),
          torso("MIN_SECONDS"), torso("READ_SECONDS")),
]

CLAIMS = README_CLAIMS + CARD_1 + CARD_2 + CARD_3

LICENCE = "a licence's version, not a figure"

EXEMPT = [
    exempt(README, "![The app after a 60-second capture: heart rate 64.8 bpm with status ok; "
                   "measurement quality with confidence 0.91, 21 of 21 windows used and a 30.0 fps "
                   "capture rate; POS at 64.5 bpm as the classical cross-check; and the "
                   "per-window trend]",
           "the screenshot's alt text reads out one capture's screen: an illustration, not a "
           "result"),
    exempt(README, "hr_physnet_v2  (CC BY-NC-SA 4.0)", LICENCE),
    exempt(README, "CC BY 4.0 (Hugging Face release)", LICENCE),
    exempt(README, "CC BY-NC-SA 4.0 (Kaggle release)", LICENCE),
    exempt(README, "**Model weights** — CC BY-NC-SA 4.0, non-commercial", LICENCE),
    exempt(README, "Python 3.14", "a Python version, not a figure"),
    exempt(CARD, "arXiv:1709.00962", "an arXiv identifier, not a figure"),
    exempt(CARD, "weights licence: CC BY-NC-SA 4.0", LICENCE),
    exempt(CARD, "published separately under **CC BY-NC-SA 4.0**", LICENCE),
    exempt(CARD, "HR MAE of 2.82 (RhythmFormer), 3.80 (POS) and 4.08 (PhysFormer)",
           "figures the MCD-rPPG paper reports (Egorov et al., ACMMM 2025), quoted for context"),
]