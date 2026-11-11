"""The figures the project's documents state, each pinned to the committed file it comes from.
test_claims.py holds every figure to its source.

A claim quotes a stretch of a document exactly as written, with each figure it checks in braces,
and names one source per braced figure, in order:

- summary(path, *keys): a value in a committed JSON file;
- printed(notebook, pattern): a number a committed notebook printed, the pattern's first group,
  matching exactly once in the notebook's outputs;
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
from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    kind: str
    args: tuple
    scale: float = 1.0


def summary(path, *keys, scale=1.0):
    return Source("summary", (path, *keys), scale)


def printed(notebook, pattern, scale=1.0):
    return Source("printed", (notebook, pattern), scale)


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


# The stretches the coverage scan reads: (document, first heading, the heading after the last).
SCANNED = [("README.md", None, None)]

README = "README.md"

# Committed results.
UBFC_PHYS = "Data/ubfc_phys_eval/summary_hr_physnet_v2.json"
VITALVIDEOS = "Data/vitalvideos_eval/summary_hr_physnet_v2.json"
UBFC_REGRESSION = "app/live_vitals/scripts/ubfc_baseline_hr_physnet_v2.json"
MCD_SUBSET = "Data/mcd_subset_eval/summary_hr_physnet_v2.json"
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
SCREEN_PHYSNET = "NB_P3_08_HR_PhysNet_Training.ipynb"
SCREEN_PHYSFORMER = "NB_P3_09_HR_PhysFormer_Training.ipynb"
SCREEN_RHYTHMMAMBA = "NB_P3_10_HR_RhythmMamba_Training.ipynb"
SCREEN_EFFICIENTPHYS = "NB_P3_11_HR_EfficientPhys_Training.ipynb"
SCREEN_TYRPPG = "NB_P3_12_HR_TYrPPG_Training.ipynb"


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


def constant_share():
    """The held-out share a constant at the training median put within 2 breaths/min."""
    return derived(lambda hits, n: 100 * hits / n,
                   summary(BREATHING, "held_out", "baseline_within_2"),
                   summary(BREATHING, "held_out", "scored"))


def skin(fitzpatrick):
    return summary(VITALVIDEOS, "strata", "fitzpatrick", str(fitzpatrick), "mae")


def rung(name, estimator, key):
    return summary(REENCODE, "rungs", name, estimator, key)


def activity(code):
    return summary(ECG_FITNESS, "sets", "primary_by_activity", code)


def reporting(group, key, field, scale=1.0):
    """VitalVideos-WW's reporting by status, Fitzpatrick type or site."""
    return summary(VITALVIDEOS_REPORTING, group, key, field, scale=scale)


def refused(*keys):
    """ECG-Fitness's refusals, from the aggregate of its primary set."""
    return summary(ECG_FITNESS_REFUSALS, *keys)


def rhythmformer_parameters():
    return printed(RHYTHMFORMER, r"RhythmFormer params: ([\d.]+) M")


def _json(repo, path):
    return json.loads((repo / path).read_text(encoding="utf-8"))


def _rows(repo, path):
    with open(repo / path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _trained(repo, corpus):
    return {row["subject"] for row in _rows(repo, SPLIT)
            if row["dataset"] == corpus and row["split"] == "train"}


def screen_validation(repo):
    """The screen's validation subjects, replayed from the committed processing logs with
    NB_P3_07's filters and seed-42 shuffle, over the three corpora indexed before NB_P3_18 added
    PhysDrive."""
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


def regression_references(repo):
    """The reference heart rates of the UBFC-rPPG regression set's subjects."""
    return [entry["reference_hr"] for entry in _json(repo, UBFC_REGRESSION)["subjects"].values()]


CRITERION = "the agreement criterion, fixed before the run"
LEVEL = "the confidence level of the interval"

CLAIMS = [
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
                  "the model: two\npairs of models score identically ({3.12} and {4.68}), and v2 "
                  "scored {3.134} at every epoch its",
          counted(SPLIT, {"dataset": "UBFC-rPPG", "split": "val"}, distinct="subject"),
          same(best_on(PHYSFORMER_V2, "UBFC-rPPG"), best_on(RHYTHMMAMBA_V2, "UBFC-rPPG")),
          same(best_on(RHYTHMFORMER, "UBFC-rPPG"), best_on(PHASENET, "UBFC-rPPG", "snr")),
          best_on(V2, "UBFC-rPPG", "baseline")),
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

LICENCE = "a licence's version, not a figure"

EXEMPT = [
    exempt(README, "![The app after a 60-second capture: heart rate 51.0 bpm with status ok; "
                   "measurement quality with confidence 0.77, 11 of 21 windows used and a 29.9 fps "
                   "capture rate; POS at 50.8 bpm as the classical cross-check; and the "
                   "per-window trend]",
           "the screenshot's alt text reads out one capture's screen: an illustration, not a "
           "result"),
    exempt(README, "hr_physnet_v2  (CC BY-NC-SA 4.0)", LICENCE),
    exempt(README, "CC BY 4.0 (Hugging Face release)", LICENCE),
    exempt(README, "CC BY-NC-SA 4.0 (Kaggle release)", LICENCE),
    exempt(README, "**Model weights** — CC BY-NC-SA 4.0, non-commercial", LICENCE),
    exempt(README, "a correct slope at 38% worse MAE",
           "a Phase-2 figure from Card 1's calibration table, which these checks do not read "
           "yet"),
]