"""The technical report's figures, each pinned to the committed file it comes from.

The same registry as claims.py, kept apart for one document, docs/technical_report.md. Its claims
and exemptions use claims.py's sources and helpers, and test_claims.py holds them to their sources
exactly as it holds the README's and the model card's.
"""
import math
import re

from app.live_vitals.tests.claims import (
    BREATHING, BREATHING_DEV, CRITERION, FRAME_RATE, FROM_VIDEO, LEVEL, LICENCE, LOW_HR,
    MCD_SUBSET, PACED, PHASENET, PHYSFORMER_V2, REPORT, RESPIRATION, RHYTHMFORMER, RHYTHMMAMBA_V2,
    SAMPLING_CEILING, SCREEN_PHYSFORMER, SCREEN_PHYSNET, SCREEN_RHYTHMMAMBA, SPLIT, TORSO,
    UBFC_REGRESSION, V2, VARIABILITY, VITALVIDEOS, VITALVIDEOS_REPORTING_POS, VITALVIDEOS_SPLIT,
    activity, best_shared, claim, computed, constant, constant_share, counted, defined, derived,
    developed, exempt, in_both_validation_sets, mcd_subset, off_pace, phys, physnet_parameters,
    printed, readout_a, refused, reporting, rhythmformer_parameters, rung, same, screen_best,
    screen_subjects, screen_validation, setting, stage, stationary, subjects, subset, summary,
    total, trained, ubfc_regression, worse)

# The processing logs of the stores outside the training split, one row per recording.
VITALVIDEOS_LOG = "Data/processing_log_vitalvideos_phase3.csv"
UBFC_PHYS_LOG = "Data/processing_log_ubfc_phys_phase3.csv"
ECG_FITNESS_LOG = "Data/processing_log_ecg_fitness_phase3.csv"
RICE_LOG = "Data/processing_log_rice_ippg_phase3.csv"
MRNIRP_LOG = "Data/processing_log_mrnirp_indoor_phase3.csv"
# The training path's reproduction (R0), and the full-corpus recipes that followed it.
R0_NOTEBOOK = "NB_P3_30_HR_PhysNet_R0.ipynb"
FULL_CORPUS = "NB_P3_31_HR_PhysNet_Full_Corpus.ipynb"
# v3 against v2 through the app, under the battery's rule.
BATTERY = "NB_P3_32_App_Level_Battery.ipynb"
# Table 4's columns for a set's primary results: reported, accepted, window MAE, recording MAE.
TABLE_4 = (("recording", "n"), ("n_recordings",), ("window", "mae"), ("recording", "mae"))
# The corpora v2's training run indexed: its three training corpora and PhysDrive, zero-shot.
V2_RUN = ("DLCN", "MCD", "UBFC-rPPG", "PhysDrive")
# v2's beats on MR-NIRP Indoor, scored as Rice iPPG's were.
MRNIRP_HRV = "Data/mrnirp_hrv_eval/summary_hr_physnet_v2_crop-frames.json"
# The 10% the discovery runs on Rice iPPG and MR-NIRP Indoor scored against (their within_10).
DISCOVERY = "the agreement criterion of the discovery runs"
# Figures of cleared software, quoted from the FDA 510(k) summaries the report cites.
CLEARED = "a cleared device's figure, from the FDA 510(k) summary cited beside it"


def recordings(dataset):
    """A training store's recordings, from the frozen split."""
    return counted(SPLIT, {"dataset": dataset})


def people(dataset):
    """A training store's subjects, from the frozen split."""
    return counted(SPLIT, {"dataset": dataset}, distinct="subject")


def logged(path, column):
    """A store's recordings and subjects, from its processing log."""
    return counted(path, {}), counted(path, {}, distinct=column)


def r0_seed(seed):
    """One float16 R0 seed's last-epoch shared score, as NB_P3_31 printed it."""
    return printed(FULL_CORPUS, rf"R0_seed{seed}_fp16\s+{seed}\s+fp16\s+[\d.]+\s+([\d.]+)")


def seeds_counted(position):
    """R - R0 with the seeds counted (position 0), or its interval's ends (1, 2), as NB_P3_31
    printed them."""
    parts = [r"[-+\d.]+"] * 3
    parts[position] = r"([-+\d.]+)"
    return printed(FULL_CORPUS, rf"With seeds counted, R - R0 shared {parts[0]} \({parts[1]} to "
                                rf"{parts[2]}\)")


def arm_a(row, group=1, ending="", scale=1.0):
    """A row of NB_P3_31's A - R comparison: the difference (group 1) or its t interval's ends
    (2, 3); `ending` is the row's label at the end of its line, for rows that share a prefix."""
    pattern = (rf"\n  {re.escape(row)}\s+([-+\d.]+) \| t ([-+\d.]+) to ([-+\d.]+) \(df \d+\) "
               rf"\| bootstrap [-+\d.]+ to [-+\d.]+{ending}")
    return printed(FULL_CORPUS, pattern, scale=scale, group=group)


def battery(pattern, group=1):
    """A figure NB_P3_32 printed in its verdict."""
    return printed(BATTERY, pattern, group=group)


def still(*keys, scale=1.0):
    """A result of MR-NIRP Indoor's still recordings."""
    return summary(MRNIRP_HRV, "by_activity", "still", *keys, scale=scale)


def spans_within(scored, measure):
    """How many still recordings had `measure` within 10% of the oximeter's: the share times
    the spans; `scored` is stationary (Rice iPPG) or still (MR-NIRP Indoor)."""
    return derived(lambda share, n: share * n, scored("whole", measure, "within_10"),
                   scored("whole", "n_spans"))


def webcam(dataset, pattern):
    """A figure of NB_P3_41's framing check on one dataset's webcam videos."""
    return printed(PACED, rf"webcam: {dataset} +{pattern}")


CLAIMS = [
    # 3. Background.
    claim(REPORT, "left the error {38%} larger", worse("mae")),

    # 4. Data.
    claim(REPORT, "| MCD-rPPG [1] | {1200} recordings of {600} subjects, frontal webcam, at rest "
                  "and after exercise | contact PPG | training; a {6}-subject subset of {12} "
                  "recordings checked through the app, {3} subjects trained on |",
          recordings("MCD"), people("MCD"), subjects(mcd_subset),
          summary(MCD_SUBSET, "groups", "all", "n_recordings"), trained(mcd_subset, "MCD")),
    claim(REPORT, "| DLCN [2] | {780} recordings of {98} people",
          recordings("DLCN"), people("DLCN")),
    claim(REPORT, "| UBFC-rPPG [3] | {42} recordings of {42} subjects at rest | contact PPG | "
                  "training; an {8}-subject regression set, {6} subjects trained on |",
          recordings("UBFC-rPPG"), people("UBFC-rPPG"), subjects(ubfc_regression),
          trained(ubfc_regression, "UBFC-rPPG")),
    claim(REPORT, "| VitalVideos-WW [4] | {300} recordings of {300} participants, lossless lab "
                  "video | contact PPG, ECG, waist belt | v2: zero-shot evaluation on all {300}; "
                  "v3: training on {240}, {60} held out |",
          counted(VITALVIDEOS_LOG, {}), counted(VITALVIDEOS_SPLIT, {}, distinct="guid"),
          summary(VITALVIDEOS, "n_recordings"), counted(VITALVIDEOS_SPLIT, {"split": "train"}),
          counted(VITALVIDEOS_SPLIT, {"split": "val"})),
    claim(REPORT, "| UBFC-Phys [5] | {168} recordings of {56} subjects",
          *logged(UBFC_PHYS_LOG, "subject")),
    claim(REPORT, "| ECG-Fitness [6] | {100} recordings of {17} subjects",
          *logged(ECG_FITNESS_LOG, "subject_id")),
    claim(REPORT, "| PhysDrive [7] | {283} recordings of {48} drivers",
          recordings("PhysDrive"), people("PhysDrive")),
    claim(REPORT, "| Rice iPPG [8] | {70} recordings of {14} subjects",
          *logged(RICE_LOG, "subject_id")),
    claim(REPORT, "| MR-NIRP Indoor [9] | {15} recordings of {8} subjects",
          *logged(MRNIRP_LOG, "subject_id")),
    claim(REPORT, "processing logs: {6} of the {8} UBFC-rPPG subjects once described as held out",
          trained(ubfc_regression, "UBFC-rPPG"), subjects(ubfc_regression)),

    # 5. The system.
    claim(REPORT, "Face Landmarker in {12} frames spread across the capture",
          setting("N_DETECT_FRAMES")),
    claim(REPORT, "made square and padded by {0.6} of its side", setting("CROP_PADDING")),
    claim(REPORT, "reduced to {72} × {72} pixels, and a rate above {30} fps",
          setting("TARGET_SIZE"), setting("TARGET_SIZE"), setting("TARGET_FPS")),
    claim(REPORT, "a 3D convolutional network of {768,577} parameters",
          computed(physnet_parameters)),
    claim(REPORT, "reads windows of {160} frames, about {5.3} s, which advance by {80}\nframes",
          setting("CLIP_LEN"),
          derived(lambda frames, rate: frames / rate, setting("CLIP_LEN"), setting("TARGET_FPS")),
          setting("WINDOW_STRIDE")),
    claim(REPORT, "frequency between {0.66} and {3.0} Hz ({40} to {180} bpm)",
          setting("HR_LOW_HZ"), setting("HR_HIGH_HZ"), setting("HR_LOW_HZ", scale=60),
          setting("HR_HIGH_HZ", scale=60)),
    claim(REPORT, "POS runs on the central {35%} of the same crop",
          setting("SPECTRAL_ROI_FRACTION", scale=100)),
    claim(REPORT, "| Acquisition rate | refuses below {20} fps; flags below {27} and above {33} "
                  "fps |",
          setting("MIN_FPS_WARN"), setting("MIN_FPS_ACCEPT"), setting("MAX_FPS_ACCEPT")),
    claim(REPORT, "clamped at the frame's edge by more than {2%} of its side",
          setting("MAX_BOX_SIDE_LOST", scale=100)),
    claim(REPORT, "| Face found | of the {12} sampled frames, refuses at {9} or fewer with a face "
                  "and flags at {10} or {11} |",
          setting("N_DETECT_FRAMES"),
          derived(lambda share, n: math.ceil(share * n) - 1, setting("FACE_SAMPLES_REJECT"),
                  setting("N_DETECT_FRAMES")),
          derived(lambda share, n: math.ceil(share * n), setting("FACE_SAMPLES_REJECT"),
                  setting("N_DETECT_FRAMES")),
          derived(lambda share, n: math.ceil(share * n) - 1, setting("FACE_SAMPLES_WARN"),
                  setting("N_DETECT_FRAMES"))),
    claim(REPORT, "flags more than {5%} outside", setting("FACE_OUTSIDE_WARN", scale=100)),
    claim(REPORT, "refuses a crop moving {1.7} px or more per window, or {0.9} px or more",
          setting("MOTION_REJECT_PX"), setting("MOTION_PERIODIC_PX")),
    claim(REPORT, "flags a frame outside {1.20}-{1.90} width to height",
          setting("TRAIN_ASPECT_RANGE", 0), setting("TRAIN_ASPECT_RANGE", 1)),
    claim(REPORT, "discards a window below {0.65} spectral concentration, peaking on the band's "
                  "edge, or beyond {3} MADs",
          setting("MIN_CONFIDENCE"), setting("MAD_OUTLIER_K")),
    claim(REPORT, "reports no value from fewer than {3} surviving windows, or from under {25%} of "
                  "them",
          setting("MIN_USABLE_WINDOWS"), setting("MIN_REPORTABLE_FRACTION", scale=100)),
    claim(REPORT, "shorter side {120} px, averaged to about {10} fps",
          constant(TORSO, "SHORT_SIDE_PX"), constant(TORSO, "BLOCK_RATE_HZ")),
    claim(REPORT, "its own: a capture under {55} s, less than {8%} of the frame's height below the "
                  "face box, or no\nrhythm between {6} and {42} breaths/min",
          constant(TORSO, "MIN_SECONDS"), constant(TORSO, "MIN_TORSO_SHARE", scale=100),
          constant(RESPIRATION, "RESP_LOW_HZ", scale=60),
          constant(RESPIRATION, "RESP_HIGH_HZ", scale=60)),

    # 6. Methods.
    claim(REPORT, "a change of split, {148} subjects against {157}\nwith {66} in both",
          same(printed(SCREEN_PHYSNET, r"val subjects: (\d+)"),
               computed(lambda repo: len(screen_validation(repo)))),
          counted(SPLIT, {"split": "val", "dataset": V2_RUN}, distinct=("dataset", "subject")),
          computed(in_both_validation_sets)),
    claim(REPORT, "scored best at {4.26} bpm, but it has {4.3}×\nPhysNet's parameters",
          best_shared(RHYTHMFORMER),
          derived(lambda larger, smaller: larger / smaller, rhythmformer_parameters(),
                  computed(physnet_parameters, scale=1e-6))),
    claim(REPORT, "phone. PhysNet gives up {0.96} bpm for that.",
          derived(lambda chosen, best: chosen - best, best_shared(V2, "baseline"),
                  best_shared(RHYTHMFORMER))),
    claim(REPORT, "rests on {7} validation subjects",
          counted(SPLIT, {"dataset": "UBFC-rPPG", "split": "val"}, distinct="subject")),
    claim(REPORT, "| PhysNet | {7.31} | {5.22} |",
          screen_best(SCREEN_PHYSNET), best_shared(V2, "baseline")),
    claim(REPORT, "| PhysFormer | {9.71} | {5.63} |",
          screen_best(SCREEN_PHYSFORMER), best_shared(PHYSFORMER_V2)),
    claim(REPORT, "| PhaseNet | {10.32} | {6.15} |",
          best_shared(PHASENET, "native"), best_shared(PHASENET, "snr")),
    claim(REPORT, "| RhythmMamba | {6.83} | {7.50} |",
          screen_best(SCREEN_RHYTHMMAMBA), best_shared(RHYTHMMAMBA_V2)),
    claim(REPORT, "run over the {785} subjects v2's training run\nindexed (PhysDrive's included, "
                  "to score it zero-shot), held out {157} subjects, where the screen\nhad held "
                  "out {148} of {739}",
          counted(SPLIT, {"split": ("train", "val"), "dataset": V2_RUN},
                  distinct=("dataset", "subject")),
          counted(SPLIT, {"split": "val", "dataset": V2_RUN}, distinct=("dataset", "subject")),
          computed(lambda repo: len(screen_validation(repo))),
          computed(lambda repo: len(screen_subjects(repo)))),
    claim(REPORT, "a last-epoch shared score within {1.0}\nbpm of v2's. R0 passed narrowly, at "
                  "{6.45} against v2's {5.50}",
          printed(R0_NOTEBOOK, r"rule: within ([\d.]+)"),
          printed(R0_NOTEBOOK, r"PASS: last-epoch shared MAE ([\d.]+)"),
          printed(R0_NOTEBOOK, r"shared \(MCD\+DLCN\+UBFC\)\s+[\d.]+\s+([\d.]+)")),
    claim(REPORT, "ended at\n{5.49} to {5.61} (NB_P3_31)",
          derived(min, r0_seed(42), r0_seed(43), r0_seed(44)),
          derived(max, r0_seed(42), r0_seed(43), r0_seed(44))),
    claim(REPORT, "excludes zero for {3} of {6} seed pairs of one recipe",
          printed(FULL_CORPUS, r"excludes 0 for (\d+) of \d+ seed pairs"),
          printed(FULL_CORPUS, r"excludes 0 for \d+ of (\d+) seed pairs")),
    claim(REPORT, "R − R0 is {−0.16} bpm ({95%} {−0.48} to {+0.16}), no measurable effect",
          seeds_counted(0), defined(LEVEL), seeds_counted(1), seeds_counted(2)),
    claim(REPORT, "VitalVideos-WW's {240} training subjects added",
          counted(VITALVIDEOS_SPLIT, {"split": "train"})),
    claim(REPORT, "Every interval is a {95%} interval", defined(LEVEL)),

    # 7. Heart rate.
    claim(REPORT, "were {0.37} bpm from the reference on average ({249}\nof the {252} `ok` "
                  "recordings have a reference reading)",
          reporting("by_status", "ok", "mean_abs_error"),
          summary(VITALVIDEOS, "sets", "primary", "status_counts", "ok"),
          summary(VITALVIDEOS, "sets", "sensitivity", "status_counts", "ok")),
    claim(REPORT, "UBFC-Phys at rest is harder, at {6.97} bpm", phys("T1", "window", "mae")),
    claim(REPORT, "reproduces through the app at {1.34} bpm window MAE",
          subset("all", "primary", "window", "mae")),
    claim(REPORT, "the same purpose: {1.24} bpm mean window MAE, with {6} of its {8} subjects",
          summary(UBFC_REGRESSION, "mean_mae"), trained(ubfc_regression, "UBFC-rPPG"),
          subjects(ubfc_regression)),
    claim(REPORT, "| UBFC-Phys, rest | held out | {54} of {54} | {6.97} | {3.93} |",
          *(phys("T1", *keys) for keys in TABLE_4)),
    claim(REPORT, "| UBFC-Phys, speech | held out | {27} of {33} | {22.26} | {12.95} |",
          *(phys("T2", *keys) for keys in TABLE_4)),
    claim(REPORT, "| UBFC-Phys, arithmetic | held out | {40} of {41} | {15.86} | {6.42} |",
          *(phys("T3", *keys) for keys in TABLE_4)),
    claim(REPORT, "| VitalVideos-WW | zero-shot | {272} of {296} | {3.12} | {0.62} |",
          summary(VITALVIDEOS, "sets", "primary", "recording", "n"),
          summary(VITALVIDEOS, "sets", "primary", "n_recordings"),
          summary(VITALVIDEOS, "sets", "primary", "window", "mae"),
          summary(VITALVIDEOS, "sets", "primary", "recording", "mae")),
    claim(REPORT, "| MCD-rPPG subset | drift check | {12} of {12} | {1.34} | {0.25} |",
          subset("all", "n_reporting"), subset("all", "n_recordings"),
          subset("all", "primary", "window", "mae"), subset("all", "primary", "recording", "mae")),
    claim(REPORT, "PhysNet v2 reported {61%} of type-6 recordings against {96}-{100%} at types 1-5",
          reporting("by_fitzpatrick", "6", "reported_share", scale=100),
          derived(min, *(reporting("by_fitzpatrick", str(k), "reported_share", scale=100)
                         for k in range(1, 6))),
          derived(max, *(reporting("by_fitzpatrick", str(k), "reported_share", scale=100)
                         for k in range(1, 6)))),
    claim(REPORT, "reported values were {2.1} bpm off on average at type 6, against {0.3}-{0.6} "
                  "bpm at types 1-5",
          reporting("by_fitzpatrick", "6", "mean_abs_error"),
          derived(min, *(reporting("by_fitzpatrick", str(k), "mean_abs_error")
                         for k in range(1, 6))),
          derived(max, *(reporting("by_fitzpatrick", str(k), "mean_abs_error")
                         for k in range(1, 6)))),
    claim(REPORT, "withheld more, reporting {28%} at type 6, and was {0.6} bpm off where it did "
                  "report",
          reporting("by_fitzpatrick", "6", "reported_share", scale=100,
                    path=VITALVIDEOS_REPORTING_POS),
          reporting("by_fitzpatrick", "6", "mean_abs_error", path=VITALVIDEOS_REPORTING_POS)),
    claim(REPORT, "ECG-Fitness's primary set of {80} recordings", refused("recordings")),
    claim(REPORT, "it refuses {27} of {28} bike and elliptical recordings and {12} of {19} rowing "
                  "ones",
          refused("by_activity_group", "05/06", "refused_by", "motion"),
          total(activity("05"), activity("06")),
          refused("by_activity_group", "02/04", "refused_by", "motion"),
          total(activity("02"), activity("04"))),
    claim(REPORT, "Below {60} bpm, v2 kept a reading within {10%} of the reference in {64%} of "
                  "windows,\nagainst {86%} at {65}-{90} bpm: inconclusive against the {10}-point "
                  "bar",
          summary(LOW_HR, "settings", "classes", "low_below"),
          summary(LOW_HR, "settings", "tolerance", scale=100),
          summary(LOW_HR, "sets", "VitalVideos-WW", "estimators", "hr_physnet_v2", "classes",
                  "low", "share_good", scale=100),
          summary(LOW_HR, "sets", "VitalVideos-WW", "estimators", "hr_physnet_v2", "classes",
                  "typical", "share_good", scale=100),
          summary(LOW_HR, "settings", "classes", "typical", 0),
          summary(LOW_HR, "settings", "classes", "typical", 1),
          derived(abs, summary(LOW_HR, "settings", "bar_points"))),
    claim(REPORT, "{9} of {10} recordings kept\ntheir reading within {0.72} bpm",
          derived(lambda base, lost: base - lost, rung("R2", "hr_physnet_v2", "base_reported"),
                  rung("R2", "hr_physnet_v2", "lost")),
          rung("R2", "hr_physnet_v2", "base_reported"), rung("R2", "hr_physnet_v2", "max_move")),
    claim(REPORT, "while POS lost\n{6} of {10}",
          rung("R2", "hr_spectral", "lost"), rung("R2", "hr_spectral", "base_reported")),
    claim(REPORT, "Thinned from {60} fps crops and told the true rate, v2 holds down to {24} fps, "
                  "below the\n{27} fps flag",
          summary(FRAME_RATE, "settings", "native_fps"),
          summary(FRAME_RATE, "verdict", "lowest_holding_rate"), setting("MIN_FPS_ACCEPT")),
    claim(REPORT, "with the {240} VitalVideos-WW training subjects added",
          counted(VITALVIDEOS_SPLIT, {"split": "train"})),
    claim(REPORT, "improved the {60} held-out subjects by {1.39} bpm ({95%} t interval counting "
                  "runs and subjects, {0.63}\nto {2.15}), and those at Fitzpatrick 5-6 by {2.25} "
                  "bpm",
          counted(VITALVIDEOS_SPLIT, {"split": "val"}),
          arm_a("VV-60", 1, "  primary", scale=-1), defined(LEVEL),
          arm_a("VV-60", 3, "  primary", scale=-1), arm_a("VV-60", 2, "  primary", scale=-1),
          arm_a("VV-60 Fitzpatrick 5-6", 1, scale=-1)),
    claim(REPORT, "(shared {−0.08}, MCD {+0.06})",
          arm_a("shared", 1, "  guard"), arm_a("MCD", 1, "  guard")),
    claim(REPORT, "v3 had to report a net {2} more of the {23}\nheld-out recordings than v2",
          battery(r"types 5-6: coverage\s+gains \d+, losses \d+, net [-+]\d+ of \d+\s+"
                  r"net >= \+(\d+)"),
          battery(r"types 5-6: coverage\s+gains \d+, losses \d+, net [-+]\d+ of (\d+)")),
    claim(REPORT, "It reported one more, {21} against {20}",
          battery(r"types 5-6 reported v2 (\d+)/\d+, v3 (\d+)/\d+", 2),
          battery(r"types 5-6 reported v2 (\d+)/\d+, v3 (\d+)/\d+", 1)),
    claim(REPORT, "where both reported, {0.42} against {0.70} bpm",
          battery(r"error where both report\s+\d+ recordings, v2 ([\d.]+), v3 ([\d.]+) bpm", 2),
          battery(r"error where both report\s+\d+ recordings, v2 ([\d.]+), v3 ([\d.]+) bpm", 1)),
    claim(REPORT, "it gave {16} wrong readings against v2's {14}",
          battery(r"ECG-Fitness primary: wrong readings\s+v2 (\d+), v3 (\d+)", 2),
          battery(r"ECG-Fitness primary: wrong readings\s+v2 (\d+), v3 (\d+)", 1)),

    # 8. Pulse-rate variability.
    claim(REPORT, "PhysNet v2 timed beats\nto a median {8} ms against a finger oximeter, and its "
                  "SDNN over each still recording landed within\n{10%} of the oximeter's in {8} "
                  "of {12}; RMSSD, which weighs beat-to-beat jitter far more, did so in\n{5} of "
                  "{12}.",
          stationary("beats", "timing_ms", "median"), defined(DISCOVERY),
          spans_within(stationary, "sdnn"), stationary("whole", "n_spans"),
          spans_within(stationary, "rmssd"), stationary("whole", "n_spans")),
    claim(REPORT, "repeated the pattern:\nSDNN within {10%} in {6} of {7} still recordings, RMSSD "
                  "in {1} of {7}.",
          defined(DISCOVERY), spans_within(still, "sdnn"), still("whole", "n_spans"),
          spans_within(still, "rmssd"), still("whole", "n_spans")),
    claim(REPORT, "took its condition and its {60}-second unit from them",
          summary(VARIABILITY, "settings", "span_s")),
    claim(REPORT, "on the {236} of its {300} recordings the app's gates accept",
          summary(VARIABILITY, "funnel", "primary"), summary(VARIABILITY, "n_recordings")),
    claim(REPORT, "v2's\n{60}-second SDNN would be confirmed if it landed within {10%} of a "
                  "contact PPG's often enough that\nthe {95%} Wilson interval's lower bound "
                  "reached {50%}, and not confirmed if the upper bound fell\nbelow {50%}. It "
                  "landed within {10%} in {9.3%} of recordings ({6.2}-{13.7%}): not confirmed.",
          summary(VARIABILITY, "settings", "span_s"),
          summary(VARIABILITY, "settings", "tolerance", scale=100), defined(LEVEL),
          summary(VARIABILITY, "settings", "bar_lower_bound", scale=100),
          summary(VARIABILITY, "settings", "bar_lower_bound", scale=100),
          summary(VARIABILITY, "settings", "tolerance", scale=100),
          stage("ppg", "sdnn", "within_10", scale=100),
          stage("ppg", "sdnn", "within_10_low", scale=100),
          stage("ppg", "sdnn", "within_10_high", scale=100)),
    claim(REPORT, "the contact PPG itself came within {10%} of the ECG in {93.6%}, against\n"
                  "{7.6%} for v2.",
          summary(VARIABILITY, "settings", "tolerance", scale=100),
          summary(VARIABILITY, "camera", "floor", "within_10", scale=100),
          stage("ecg", "sdnn", "within_10", scale=100)),
    claim(REPORT, "a median {15} ms, while the variability at\nrest was small, a median ECG SDNN "
                  "of {24} ms.",
          stage("timing", "timing_ms", "median"),
          summary(VARIABILITY, "floor", "reference_sdnn_ms", "median")),
    claim(REPORT, "RMSSD came within {10%} in {3.0%}, below the {25%} the rule\nset for reopening "
                  "it",
          summary(VARIABILITY, "settings", "tolerance", scale=100),
          stage("ppg", "rmssd", "within_10", scale=100),
          summary(VARIABILITY, "settings", "rmssd_trigger", scale=100)),
    claim(REPORT, "where {90%} of beats were found with {46.5} ms of jitter\nagainst an RMSSD of "
                  "{20}-{27} ms",
          summary(FROM_VIDEO, "methods", "physnet", "match_rate", scale=100),
          summary(FROM_VIDEO, "methods", "physnet", "timing_ms"),
          summary(SAMPLING_CEILING, "ecg", "rmssd_ms", "median"),
          summary(SAMPLING_CEILING, "reference", "rmssd_ms")),
    claim(REPORT, "resampling a contact PPG to {30} Hz costs {3%} of RMSSD when each beat's",
          setting("TARGET_FPS"),
          summary(SAMPLING_CEILING, "beat_times", "sub_sample", "30", "rmssd_error_share",
                  scale=100)),

    # 9. Respiratory rate.
    claim(REPORT, "put {197} of {208} recordings with a confirmed belt within {2}\nbreaths/min, "
                  "against {71} for the constant.",
          developed("A", "within_2"), developed("A", "scored"), defined(CRITERION),
          summary(BREATHING_DEV, "baseline_within_2")),
    claim(REPORT, "tested readout A once, on the {60}\nheld-out subjects. It put {54} of the {56} "
                  "recordings with a confirmed belt within {2} breaths/min\n({96.4%}, {95%} "
                  "Wilson interval {87.9}-{99.0%}), against {39.3%} for the constant: confirmed.",
          same(summary(BREATHING, "held_out", "recordings"),
               counted(VITALVIDEOS_SPLIT, {"split": "val"}, distinct="guid")),
          readout_a("within_2"), readout_a("scored"), defined(CRITERION),
          readout_a("share", scale=100), defined(LEVEL), readout_a("wilson_95", 0, scale=100),
          readout_a("wilson_95", 1, scale=100), constant_share()),
    claim(REPORT, "Its mean\nabsolute error was {0.53} breaths/min, with {95%} limits of "
                  "agreement of {−4.98} to {+4.32}.",
          readout_a("mean_abs_error"), defined(LEVEL), readout_a("limits_of_agreement", 0),
          readout_a("limits_of_agreement", 1)),
    claim(REPORT, "Of the\nheld-out recordings, {12} were also kept as raw video. An encode at the "
                  "app's recorder setting had\nno effect on the readings of the {11} among them "
                  "with a confirmed belt",
          summary(BREATHING, "ladder", "recordings"),
          summary(BREATHING, "ladder", "rungs", "R2", "recordings")),
    claim(REPORT, "error in all {24} readings compared, and the app's own path read all {12} raw "
                  "held-out recordings\nwithin {0.01} breaths/min of the confirming run",
          printed(PACED, r"code parity: (\d+) readings"),
          same(printed(PACED, r"read at R0 (\d+) of"), printed(PACED, r"read at R0 \d+ of (\d+)"),
               printed(PACED, r"at R2 (\d+) of"), printed(PACED, r"at R2 \d+ of (\d+)")),
          printed(PACED, r"largest ([\d.]+) breaths/min -> PASSES")),
    claim(REPORT, "All {20}\nlandscape webcam videos on disk leave more than the {8%} floor below "
                  "the face box",
          same(total(webcam("UBFC-rPPG", r"(\d+) videos"), webcam("MCD-rPPG", r"(\d+) videos")),
               total(webcam("UBFC-rPPG", r".*?clear 8%: (\d+) of"),
                     webcam("MCD-rPPG", r".*?clear 8%: (\d+) of"))),
          constant(TORSO, "MIN_TORSO_SHARE", scale=100)),
    claim(REPORT, "author, with a metronome set from {8} to {24} breaths/min, read within {1} "
                  "breath/min of the pace",
          defined("a pace the metronome was set to"), defined("a pace the metronome was set to"),
          derived(lambda *off: math.ceil(max(off)),
                  *(off_pace(pace) for pace in (8, 12, 16, 20, 24)))),
    claim(REPORT, "it holds\n{56} lab recordings of seated adults; and its measure, within {2} "
                  "breaths/min, was fixed",
          summary(BREATHING, "held_out", "scored"), defined(CRITERION)),
    claim(REPORT, "only {7} of the {56} breathe at {8} or fewer or {25} or\nmore breaths/min.",
          total(summary(BREATHING, "held_out", "strata", "a", "belt rate", "<=8", "n"),
                summary(BREATHING, "held_out", "strata", "a", "belt rate", ">=25", "n")),
          summary(BREATHING, "held_out", "scored"),
          defined("a stratum's bound"), defined("a stratum's bound")),
]

EXEMPT = [
    exempt(REPORT, "| CC BY 4.0 |", LICENCE),
    exempt(REPORT, "| CC BY-NC-SA 4.0 |", LICENCE),
    exempt(REPORT, "error of 1.2 breaths/min against capnography in 420 adults", CLEARED),
    exempt(REPORT, "with 95% limits of agreement of −2.17 to\n+2.23 breaths/min over 95 subjects "
                   "pooled", CLEARED),
]