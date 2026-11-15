"""The technical report's figures, each pinned to the committed file it comes from.

The same registry as claims.py, kept apart for one document, docs/technical_report.md. Its claims
and exemptions use claims.py's sources and helpers, and test_claims.py holds them to their sources
exactly as it holds the README's and the model card's.
"""
import math

from app.live_vitals.tests.claims import (
    LEVEL, LICENCE, MCD_SUBSET, PHASENET, PHYSFORMER_V2, REPORT, RESPIRATION, RHYTHMFORMER,
    RHYTHMMAMBA_V2, SCREEN_PHYSFORMER, SCREEN_PHYSNET, SCREEN_RHYTHMMAMBA, SPLIT, TORSO, V2,
    VITALVIDEOS, VITALVIDEOS_SPLIT, best_shared, claim, computed, constant, counted, defined,
    derived, exempt, in_both_validation_sets, mcd_subset, physnet_parameters, printed,
    rhythmformer_parameters, same, screen_best, screen_subjects, screen_validation, setting,
    subjects, summary, trained, ubfc_regression, worse)

# The processing logs of the stores outside the training split, one row per recording.
VITALVIDEOS_LOG = "Data/processing_log_vitalvideos_phase3.csv"
UBFC_PHYS_LOG = "Data/processing_log_ubfc_phys_phase3.csv"
ECG_FITNESS_LOG = "Data/processing_log_ecg_fitness_phase3.csv"
RICE_LOG = "Data/processing_log_rice_ippg_phase3.csv"
MRNIRP_LOG = "Data/processing_log_mrnirp_indoor_phase3.csv"
# The training path's reproduction (R0), and the full-corpus recipes that followed it.
R0_NOTEBOOK = "NB_P3_30_HR_PhysNet_R0.ipynb"
FULL_CORPUS = "NB_P3_31_HR_PhysNet_Full_Corpus.ipynb"
# The corpora v2's training run indexed: its three training corpora and PhysDrive, zero-shot.
V2_RUN = ("DLCN", "MCD", "UBFC-rPPG", "PhysDrive")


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
]

EXEMPT = [
    exempt(REPORT, "| CC BY 4.0 |", LICENCE),
    exempt(REPORT, "| CC BY-NC-SA 4.0 |", LICENCE),
]