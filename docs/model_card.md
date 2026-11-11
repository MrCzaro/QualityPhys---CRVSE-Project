# CRVSE Model Cards

This file holds one card per model or readout the project ships, newest last. Each card
is self-contained: identity, intended use, input contract, training or development
provenance, evaluation, limitations, safety and attribution. Adding a model or readout
means appending a card, not rewriting the file.

| Card | Model | App | Role | Status |
| --- | --- | --- | --- | --- |
| 1 | CRVSE PhysFormer Multichannel | `app/live_hr_demo/` (Phase 2, frozen) | experimental, secondary to spectral consensus | superseded |
| 2 | PhysNet v2 | `app/live_vitals/` (Phase 3, active) | primary estimate, cross-checked by a classical method | current |
| 3 | Respiratory-rate readout A | `app/live_vitals/` (Phase 3), behind the `--rr` switch | experimental breathing reading; signal processing, no learned parameters | current; the switch is off by default |

All three are research demonstrations. None is a medical device, and none may be
used for diagnosis, treatment, triage or monitoring decisions. Each card
restates this alongside its own scope, because a card read on its own must still
carry its own warnings.

Project-wide architecture, reference-implementation and dataset attribution live in
`docs/citations.md`; dataset terms live in `docs/data_sources.md`.

---

## Card 1 — CRVSE PhysFormer Multichannel (Phase 2, `app/live_hr_demo/`)

This card describes the experimental model used by the frozen Phase-2 QualityPhys
live HR demo. That app is retained as documentation of the Phase-2 work and is no
longer developed; the model below is **not** used by `app/live_vitals/`.

### Model Identity

```text
name: crvse_physformer_multichannel_v1
display name: CRVSE PhysFormer Multichannel HR
architecture: CRVSEPhysFormer
checkpoint: CRVSETransformer_Ensemble_physformer_multichannel_best.pt
task: heart-rate regression
unit: bpm
```

The model is loaded by the live demo as an experimental secondary estimate. It
is not the primary HR result shown by the app.

### Intended Use

Intended use:

- research and portfolio demonstration
- still or seated webcam rPPG experiments
- comparison against classical spectral HR
- model-behavior diagnostics during live measurements

Not intended for:

- diagnosis or treatment decisions
- medical monitoring
- exercise monitoring
- high-motion robustness claims
- high-HR robustness claims
- ECG-Fitness-style robustness claims

### Input Contract

The current model expects:

```text
input shape: 3 x 240
channels: POS, CHROM, GREEN
window: 8 seconds
normalization: per-window z-score
target_frames: 240
output clamp: 40 to 180 bpm
```

The live app builds these model inputs from browser-collected facial ROI RGB
summaries. The app uses MediaPipe Face Landmarker for face/ROI detection and
then computes POS, CHROM, and GREEN candidate rPPG signals.

Model-side preprocessing uses:

- forehead, left-cheek, and right-cheek ROI summaries
- POS, CHROM, and GREEN candidate signal construction
- local-buffer preprocessing
- bandpass filtering from 0.7 Hz to 3.5 Hz
- latest 8-second model window resampled to 240 frames

Live preprocessing is closer to the training contract than the first prototype,
but it is still not identical to full-recording offline preprocessing.

### Architecture Parameters

From `app/live_hr_demo/configs/model_specs.yaml`:

```text
cnn_channels: 16
freq_channels: 64
d_model: 80
n_heads: 4
n_layers: 4
dim_feedforward: 256
dropout: 0.11331939348791525
hr_min: 40.0
hr_max: 180.0
max_positional_length: 300
```

The model uses PyTorch in the live app.

### Training Reference

The current checkpoint came from the ensemble Transformer-family model search.
It was trained from scratch as part of the CRVSE model-zoo work on ensemble
POS/CHROM/GREEN rPPG artifacts.

Training reference from the app config:

```text
best_n_epochs: 50
best_val_mae: 6.900240182876587
training/reference datasets:
  - MCD-rPPG
  - UBFC-rPPG
  - UBFC-Phys
  - ECG-Fitness
```

The broader model-zoo work included CRVSENet, InceptionNet, ResNet,
Transformer-family models, PhysFormer-style models, LocalAttention-style
models, and 1D adaptations inspired by video rPPG architectures such as TSCAN
and EfficientPhys.

### Evaluation Summary

The 2026-07 training/preprocessing audit identified the multichannel PhysFormer
as the strongest app checkpoint candidate from the ensemble experiments.

Reported held-out test performance from the audit:

| Metric | Value |
| --- | ---: |
| Window MAE | 6.68 bpm |
| Subject MAE | 3.37 bpm |

Per-dataset window MAE from the same audit:

| Dataset | Window MAE |
| --- | ---: |
| MCD-rPPG | 4.35 bpm |
| UBFC-rPPG | 3.20 bpm |
| UBFC-Phys | 8.70 bpm |
| ECG-Fitness | 20.33 bpm |

Interpretation:

- the model was useful offline on parts of the preprocessed ensemble corpus
- ECG-Fitness remained a major weakness
- live app behavior cannot be treated as equivalent to offline test behavior
- the model remains experimental in the product UI

### Tracking Evidence 

MAE alone does not show whether a regression model is responding to its input. A
later audit pass added tracking statistics: the OLS slope of predicted HR on
reference HR, and the correlation between them. A slope near 1.0 means the model
follows the reference; a slope near 0 means it emits a near-constant value.

Measured on held-out test subjects with training-style preprocessing
(`stored_reference` mode), using `audit_model_prediction_variance.py`:

| Dataset scope | Windows | Slope | Pearson r | MAE |
| --- | ---: | ---: | ---: | ---: |
| All four datasets | 96 | 0.419 | 0.506 | 12.91 bpm |
| App-relevant three | 48 | 0.904 | 0.906 | 5.05 bpm |

App-relevant means MCD-rPPG, UBFC-rPPG, and UBFC-Phys, which is the still/seated
scope the live demo actually targets.

Interpretation:

- on its intended domain, with its intended preprocessing, the checkpoint tracks
  reference HR closely
- the weaker aggregate figures reported earlier are consistent with ECG-Fitness
  contamination of the evaluation scope rather than with a weak checkpoint
- this is independent support for the NB_P2_13 decision to exclude ECG-Fitness from
  app-relevant model selection
- it does not change the product decision: spectral consensus remains the primary
  app estimate and model HR remains experimental

Caveats on this evidence:

- the app-relevant test split here is 48 windows, so the slope estimate carries a
  standard error of roughly 0.06
- a larger all-splits run of 360 windows reproduces the same pattern with tighter
  estimates, which is what makes the result credible
- these are offline HDF5 windows, not live camera measurements
- no result here has been validated against a reference device in the live app

### Acquisition Rate Sensitivity

The same audit measured tracking against simulated acquisition rates, using
app-relevant datasets and training-style local-buffer preprocessing:

| Simulated rate | Slope | Pearson r | MAE |
| --- | ---: | ---: | ---: |
| Source FPS (~30 Hz) | 0.870 | 0.900 | 5.25 bpm |
| 30 Hz | 0.868 | 0.899 | 5.13 bpm |
| 20 Hz | 0.635 | 0.749 | 8.40 bpm |
| 15 Hz | 0.629 | 0.747 | 8.77 bpm |
| 10 Hz | 0.681 | 0.794 | 7.74 bpm |
| 7.5 Hz | 0.589 | 0.389 | 17.37 bpm |

Two practical points:

- the degradation is a **step** between 30 Hz and 20 Hz, then roughly flat from
  20 Hz down to 10 Hz; acquisition work below 30 Hz buys little
- 7.5 Hz fails by noise amplification rather than by flattening, because the
  3.5 Hz bandpass cutoff reaches 0.933 of the Nyquist frequency there and the
  order-4 Butterworth becomes close to degenerate

### Later Checkpoint Adoption Work

NB_P2_10 to NB_P2_13 tested whether the frozen source-FPS checkpoint should be replaced.

Summary:

- NB_P2_10 shallow fine-tuning did not justify replacement
- NB_P2_11 stronger transfer and scratch training did not produce an adoptable
  checkpoint
- NB_P2_12 Optuna-guided transfer search did not produce an adoptable checkpoint
- NB_P2_13 app-relevant training without ECG-Fitness produced modest transfer gains,
  but no main candidate passed the predefined adoption policy

Current decision:

```text
keep the frozen source-FPS CRVSE PhysFormer checkpoint
```

### Live App Behavior

The live app should expose model uncertainty rather than hide it.

Important states:

- `ok`: model returned a numeric HR estimate
- `rejected`: the model-window quality gate rejected the input
- `skipped`: model inference was not run because a guardrail failed, such as low
  source sampling FPS
- `unavailable`: model path could not return a usable prediction
- `disagrees`: model HR differs materially from model-window spectral HR

The primary app result remains the full-buffer spectral consensus HR from GREEN,
POS, and CHROM.

### Limitations

Known limitations:

- live camera FPS and backend sampling latency can limit model usability
- low sampling rates are incompatible with the 0.7-3.5 Hz bandpass contract
- lighting, movement, face position, skin reflection, and ROI quality can
  distort rPPG signals
- model performance is weaker on ECG-Fitness and exercise-like conditions
- output clamping to 40-180 bpm does not make the model clinically safe
- single-user manual tests are not validation

#### Shrinkage Toward The Training Corpus Mean

This limitation was characterized on 2026-07-21 and replaces the earlier, vaguer note that the model "can show bias relative to pulse-oximeter spot checks".

The training corpus has a mean HR of roughly 88 bpm, because it includes
post-exercise and exercise recordings. The model behaves like a shrinking
regressor, so predictions are pulled toward that corpus mean:

```text
prediction is approximately:
    corpus_mean + slope * (reference_hr - corpus_mean)
```

At an acquisition rate near 20 Hz the measured slope is about 0.635. For a seated
user with a true HR near 63 bpm this predicts roughly 72 bpm. Four live runs in
one session produced 78.0 to 78.9 bpm while spectral consensus reported 60 to
67.5 bpm, which is consistent in direction and approximate magnitude.

Practical consequences:

- the model shows a **positive bias for users whose HR is below the corpus mean**,
  which includes most resting seated adults
- the bias grows as the user's HR moves further below roughly 88 bpm
- because shrinkage compresses variation, model HR can appear nearly constant
  across repeated measurements of the same resting subject
- this is a calibration property, not evidence that the model ignores its input;
  measured slope at 20 Hz is 0.635, not 0

#### Calibration Was Tested And Rejected

Linear and offset corrections were fitted on train subjects and evaluated on
held-out test subjects on 2026-07-21. Neither should be adopted.

At an acquisition rate near 20 Hz, on held-out test subjects:

| Correction | MAE | Bias | p90 | Slope |
| --- | ---: | ---: | ---: | ---: |
| none | 8.40 | +4.38 | 19.05 | 0.635 |
| offset | 8.21 | -0.02 | 16.33 | 0.635 |
| linear | 11.57 | -0.52 | 26.61 | 1.080 |

Linear de-shrinkage reaches a calibrated slope but costs roughly 38 percent more
MAE and 40 percent worse p90. This is expected: shrinkage is close to MSE-optimal
for a noisy predictor, so removing it trades bias for variance.

The deeper issue is that the model is unbiased near 92 to 98 bpm, while the live
demo serves seated resting adults near 60 to 75 bpm. For a user with a true HR of
65 bpm the systematic error is about +5.9 bpm at source FPS and +13.6 bpm at
20 Hz. An offset correction removes the average bias measured across a corpus
centred near 88 bpm, which does not help a user at 65 bpm.

The lever for a genuinely better model here would be the **training
distribution**, reweighted toward resting HR, rather than architecture, transfer
learning, or post-hoc calibration. No such work has been done.

Until it is, model HR remains experimental and subordinate to spectral consensus
HR, which performs well in this domain.

### Safety Statement

This model is for research demonstration only. It is not a medical device and
must not be used for diagnosis, treatment, triage, or monitoring decisions.

### Attribution

The CRVSE PhysFormer architecture is an original implementation derived from the
published PhysFormer design:

> Z. Yu, Y. Shen, J. Shi, H. Zhao, P. Torr, G. Zhao. "PhysFormer: Facial
> Video-based Physiological Measurement with Temporal Difference Transformer."
> *CVPR*, 2022.

No third-party model code is redistributed in this repository. Architecture,
reference-implementation and dataset attributions for the whole project are
collected in `docs/citations.md`; dataset terms are in `docs/data_sources.md`.

The Phase-3 frame-based model used by `app/live_vitals/` (PhysNet, Yu et al.,
BMVC 2019) is a separate model and is not covered by this card. It has its own,
below: see Card 2.

---

## Card 2 — PhysNet v2 (Phase 3, `app/live_vitals/`)

This card covers the frame-based model used by the Phase-3 app. It is a different
model, a different input contract and a different codebase from Card 1; nothing in
Card 1 transfers to it.

### Model Identity

```text
name: hr_physnet_v2
display name: PhysNet v2 (SNR-loss baseline)
architecture: PhysNet (3D-CNN encoder-decoder)
checkpoint: Data/Phase3/phase_3_physnet_v2_baseline_best.zip
size: 3.11 MB, 79 state-dict tensors
sha256: f30fae250fb948e2... (first 16 hex)
parameters: 768,577 (0.769 M, all trainable)
task: BVP waveform reconstruction; heart rate read out from the waveform
unit: bpm
weights: https://huggingface.co/MrCzaro/hr_physnet_v2
weights licence: CC BY-NC-SA 4.0 (not the repository Apache-2.0)
```

The checkpoint is not committed to this repository (`.gitignore` excludes
`Data/Phase3/*.zip`). It is published separately under **CC BY-NC-SA 4.0**, which is
inherited from DLCN, the most restrictive of the three training corpora — see the
Trained model weights section of `docs/data_sources.md` for why the weights carry
different terms from the code.

Unlike Card 1, this model is the **primary** estimate in its app. The classical
spectral estimator (`hr_spectral`) runs alongside it as an independent cross-check,
not as the headline number.

### Intended Use

Intended use:

- research and portfolio demonstration
- seated, still, front-facing webcam or phone capture in reasonable light
- resting heart rate in roughly the 55-125 bpm range
- comparison against a classical spectral estimate on the same capture

Not intended for:

- diagnosis, treatment, triage or monitoring decisions
- exercise, which the motion gate refuses, or elevated heart rate, which is untested
- claims of equal performance across skin tones, which the evidence does not support
  (see Limitations)
- speech or other movement during capture, where accuracy degrades sharply
  (measured on UBFC-Phys, see Evaluation)
- heart-rate or pulse-rate **variability**: the app reports none, and the one positive
  finding (SDNN, still subjects, one laboratory camera) was not confirmed on an
  independent set under a rule fixed in advance; see Limitations
- respiratory rate, which this model does not read: the breathing reading behind the
  app's `--rr` switch comes from the torso below the face, by readout A (Card 3)
- blood pressure, which the app does not report

### Input Contract

Every constant below is fixed by how the model was trained. Changing any of them
moves inference off-distribution, which is why they live in one file
(`app/live_vitals/config.py`) rather than being spread across call sites.

```text
input tensor: [1, 3, 160, 72, 72] float32
frame size: 72 x 72 RGB, INTER_AREA downsample
face box: square, max(w,h) x (1 + 0.6) padding, from MediaPipe FaceLandmarker
box stability: one median box from 12 sampled frames, frozen for the capture
clip length: 160 frames
frame rate: 30 fps; higher is decimated, lower is gated
normalisation: per-channel z-score over the whole clip
output: 160-sample BVP waveform per clip
```

Heart rate is read from the waveform by FFT with 8x zero-padding and parabolic peak
refinement, searched over 0.66-3.0 Hz. Overlapping windows advance by 80 frames and
the reported value is the **median** of the surviving windows, not a stitched
waveform: separate windows share no phase or scale, so overlap-adding them can
cancel a genuine pulse.

The same `crops_from_video` path serves the CLI, the web app and every validation
script, so preprocessing parity between evaluation and deployment is structural
rather than defended by review.

### Training Reference

Trained on the Phase-3 corpus — **MCD-rPPG, DLCN and UBFC-rPPG** — under a seed-42
subject-wise split. The architecture screen below split 739 subjects and held out 148.
The shipped v2 run also indexed PhysDrive to score it zero-shot, so the same shuffle ran
over 785 subjects and held out 157: a different assignment. This was found on
2026-10-09 by replaying both splits from the CSV logs in `Data/`; each replay
reproduces its notebook's printout exactly. v2's split is frozen in
`Data/phase3_split.csv`, and each evaluation below says where its subjects sit in it.

Loss was negative-Pearson on the waveform plus a frequency-matching / SNR term.

From the architecture screen (2026-08-03, cross-subject validation, 148 val subjects):

| Model | Params | Best val MAE | r | DLCN | MCD | UBFC-rPPG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RhythmMamba | 4.92 M | 6.83 | 0.57 | 2.32 | 10.49 | 4.19 |
| **PhysNet** | **0.77 M** | **7.31** | 0.59 | 3.24 | 10.69 | 2.80 |
| PhysFormer | 7.38 M | 9.71 | 0.47 | 2.14 | 15.93 | 2.80 |
| TYrPPG | 2.85 M | 10.77 | 0.45 | 7.52 | 13.61 | 2.80 |
| EfficientPhys | 2.16 M | 12.71 | 0.39 | 2.93 | 20.77 | 2.80 |

Four of the five score exactly 2.80 on UBFC-rPPG, whose 8 validation subjects cannot
separate the models.

PhysNet was selected because it is statistically tied with RhythmMamba — 0.48 bpm
apart, inside run-to-run noise — at **one sixth of the parameters**, which decides
an app that must load and run on a laptop and a phone.

**The shipped checkpoint is the `v2 / SNR-loss` retrain**, recorded in
`Notebooks/Phase 3 Notebooks/NB_P3_18_HR_PhysNet_v2.ipynb`. It replaces the screen's
frequency-matching term with an SNR loss and trains on 1603 recordings (MCD 959,
DLCN 609, UBFC-rPPG 35) at 3206 clips per epoch. Best cross-subject validation MAE
**5.22 bpm at epoch 27**; the `..._baseline_best.zip` in the file name refers to that
run, as distinct from the rejected variant below.

| Dataset | v1 (screen, neg-Pearson + freq) | v2 (neg-Pearson + SNR) | Change |
| --- | ---: | ---: | ---: |
| MCD-rPPG | 10.69 | **6.84** | -3.85 |
| DLCN | 3.24 | **3.08** | -0.16 |
| UBFC-rPPG | 2.80 | 3.13 | +0.33 |
| shared-3 (checkpoint metric) | 7.31 | **5.22** | -2.09 |
| PhysDrive (zero-shot) | not run | 27.79 | — |

The two columns come from different validation splits: v1's is the screen's (148
subjects, 425 recordings), v2's is NB_P3_18's (157 subjects, 475 recordings with
PhysDrive's), and 66 subjects are in both, so each change mixes the loss with the split.
The UBFC-rPPG row barely depends on the model: NB_P3_18 printed 3.134 at every epoch
from 16 to 30.

The SNR loss is what moved MCD-rPPG, the corpus that had been the ceiling for every
architecture screened: 10.69 down to 6.84 bpm. The same substitution on PhysFormer
moved its MCD figure from 15.93 to 7.70 (NB_P3_20, across the same change of split),
and on PhaseNet, whose two variants ran on one split in one notebook, from 15.49 to
8.56 (NB_P3_23), so the gain belongs to the loss rather than to one architecture.

Validation agreement for the shipped run, 475 windows:

| Dataset | n | MAE | RMSE | Bias | 95% limits of agreement | Pearson r |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| DLCN | 168 | 3.08 | 9.19 | +0.40 | -17.64 to +18.44 | 0.80 |
| MCD-rPPG | 232 | 6.84 | 15.05 | +0.45 | -29.10 to +30.01 | 0.54 |
| UBFC-rPPG | 7 | 3.13 | 5.86 | -3.13 | -13.63 to +7.36 | 0.97 |
| PhysDrive (zero-shot) | 68 | 27.79 | 38.20 | +24.82 | -32.53 to +82.16 | 0.11 |
| all | 475 | 8.45 | 18.71 | +3.87 | -32.04 to +39.78 | 0.42 |

**A second variant was trained and rejected.** Adding 198 PhysDrive recordings to the
training mix (`plus_physdrive`, 1801 recordings) improved PhysDrive itself from 27.79
to 19.19 bpm but collapsed everything else: DLCN 3.08 to 11.52, MCD 6.84 to 13.98,
UBFC-rPPG 3.13 to 22.61, with per-dataset Pearson r falling to roughly zero across the
board. It was not adopted. The `baseline` run is what ships.

### Evaluation

All figures below come from scripts in `app/live_vitals/scripts/`. UBFC-Phys was never
used in training. The UBFC-rPPG and MCD-rPPG sets were drawn from the screen's
validation split, not v2's, so most of their subjects were in v2's training data
(Training Reference): they check the pipeline and catch drift, but they are not
held-out accuracy.

**UBFC-rPPG regression set, 8 subjects.** `check_ubfc_regression.py`, against a committed
baseline (`ubfc_baseline_hr_physnet_v2.json`) so drift is detected rather than
argued about. Per-window predicted HR is compared against the same spectral readout
applied to the reference BVP over the same windows, paired by window start frame so
that a window without a readable peak cannot shift the comparison.

| Subject | Reported | Reference | Error | Window MAE | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| 11 | 120.18 | 123.33 | -3.15 | 2.32 | ok |
| 13 | 108.40 | 108.63 | -0.23 | 1.04 | ok |
| 24 | 106.32 | 108.98 | -2.66 | 2.38 | unstable |
| 25 | 89.02 | 90.43 | -1.41 | 1.46 | ok |
| 34 | 115.87 | 115.80 | +0.07 | 0.43 | ok |
| 35 | 109.17 | 108.23 | +0.95 | 0.70 | ok |
| 42 | 97.30 | 96.96 | +0.34 | 0.43 | ok |
| 47 | 111.24 | 111.41 | -0.17 | 1.16 | ok |
| **mean** | | | **-0.784** | **1.239** | |

Only subjects 24 and 25 are outside v2's training split (window MAE 2.38 and 1.46);
the other six were trained on. The set detects drift; it is not a held-out figure.

**MCD-rPPG subset, 6 subjects across 12 recordings** (rest and post-exercise).
`check_mcd_subset.py`, run 2026-11-11, through the app's capture path and every gate.
Three of the six (4874, 6137, 8584) are in v2's training split, and all six were chosen
for the highest cardiac signal quality (Limitations). Ground truth is the 100 Hz
contact PPG that ships frame-aligned with each recording, read out over the same
windows and paired by start frame. The primary set is the windows the reference's own
gating keeps; the other takes every window with a finite reference.

```text
                      primary set   all windows
windows               762           786
per-window HR MAE     1.34 bpm      1.41 bpm
per-window HR RMSE    3.20 bpm      3.46 bpm
capture-level MAE     0.25 bpm      0.25 bpm   (median over ~65 windows per recording)
recordings reporting  12 / 12
```

On the three subjects outside v2's training split the primary window MAE is 1.10 bpm
(RMSE 3.13), and on the three inside it 1.59 (3.27). POS, through the same gates,
reports 7 of the 12 recordings (primary window MAE 8.78, RMSE 17.73).

MCD's AVI files hold a trap the capture path cannot see. Three of the twelve declare
24 fps while their frames were taken at 29.5-29.8, and their timestamps repeat the
declared rate, so the measured-rate check passes them: read at the declared rate they
come out 18-22 bpm low, with status `ok`, under the rate gate's below-27-fps flag. The
run reads every recording at the rate its PPG clock gives (frame rows over the
reference's time span). Only a file whose timestamps repeat a wrong declared rate is
exposed; a browser capture's timestamps are written as the frames arrive.

For context, the MCD-rPPG paper (Egorov et al., ACMMM 2025) reports frontal-camera
HR MAE of 2.82 (RhythmFormer), 3.80 (POS) and 4.08 (PhysFormer). **These are not
directly comparable**: their metric is MAE per 10-second segment, ours is either a
5.36-second window or a 3-minute median. The comparison is indicative only; a
like-for-like run under their protocol has not been done.

**Held-out UBFC-Phys, 168 recordings.** `check_ubfc_phys.py`, run 2026-09-15 on the
whole corpus: 56 subjects, each recorded at rest (T1), during a speech task (T2) and
during mental arithmetic (T3). No training run used UBFC-Phys, so these are
cross-dataset figures. Two confounds apply to every number. The reference is a
**wrist** Empatica E4 BVP, noisier than the finger and contact references of the
training corpora. And the video runs at 35.138 fps, which is not decimated, so each
160-frame window spans 4.55 s against the 5.33 s the model was trained on.

The primary analysis scores only windows that the reference's own gating keeps, in
recordings whose reference yields a reading (T1 54 of 56, T2 33 of 56, T3 41 of 56).
That rule looks only at the reference, never at the estimate under test, and was fixed
before any result was seen. The classical cross-check was scored the same way.

| Task | Estimator | Windows | Window MAE | RMSE | Bias | 95% limits of agreement | Pearson r | Recording MAE | Recordings reported |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| T1 rest | PhysNet v2 | 3474 | 6.97 | 12.71 | +4.46 | -18.86 to +27.79 | 0.66 | 3.93 | 54 / 54 |
| T1 rest | POS | 3475 | 6.96 | 12.34 | +2.79 | -20.78 to +26.36 | 0.66 | 3.65 | 54 / 54 |
| T2 speech | PhysNet v2 | 1312 | 22.26 | 30.98 | +18.58 | -30.02 to +67.19 | 0.22 | 12.95 | 27 / 33 |
| T2 speech | POS | 1308 | 19.11 | 26.54 | -1.99 | -53.89 to +49.90 | 0.06 | 8.22 | 20 / 33 |
| T3 arithmetic | PhysNet v2 | 1817 | 15.86 | 24.06 | +11.25 | -30.46 to +52.95 | 0.30 | 6.42 | 40 / 41 |
| T3 arithmetic | POS | 1819 | 13.99 | 20.35 | -2.26 | -41.91 to +37.40 | 0.33 | 4.11 | 34 / 41 |

Recording MAE compares each reported value, a gated median over about 78 windows, with
the reference median, over the recordings that reported. POS refuses more T2 and T3
recordings, so its lower recording MAE there partly reflects what it declined, and the
two estimators are not directly comparable on that column. T1 is the quantitative
result; T2 and T3 are read qualitatively. Scoring every window with a finite reference
instead (sensitivity analysis) raises T1 window MAE to 9.28 bpm for PhysNet and 9.08
for POS.

**A minority of windows dominates the T1 window MAE.** The median per-recording median
error is 2.96 bpm for PhysNet and 3.18 for POS, but in 7.4% of T1 windows (256 of
3474, in 22 recordings) the two estimators agree within 5 bpm while both miss the
reference by more than 20. A review of those windows
(`Notebooks/Phase 3 Notebooks/NB_P3_26_UBFC-Phys_evaluation_review.ipynb`) found:

- **The reference is not at fault in the five worst recordings.** It shows no
  amplitude bursts and a pulse-like waveform, and its spectrum does not contain the
  camera frequency.
- **No reference file is swapped.** For none of the 22 recordings does another
  recording's reference fit better.
- **s1_T1, s25_T1 and s27_T1 carry a timing offset** of about 4.6 s between video
  and reference; for s1, shifting removes most of the error (median 16.7 to 2.0 bpm).
  There is no single offset across the corpus, and no correction is applied, because
  the delay can only be estimated from the estimates under test.
- **In s8_T1, s33_T1, s52_T1 and s53_T1 both camera methods fail.** They lock onto a
  component near 95-125 bpm while the reference reads 55-75. The cause is not
  identified.

Within subject, PhysNet reads the speech task 10.2 bpm above rest on average where the
reference shows 5.0 (21 subjects reported in all three tasks).

**Independent device check, 2026-09-01.** One resting capture on a laptop webcam
against a pulse oximeter reading 60 bpm: model 61.2, CHROM 61.2, POS 60.9, GREEN
60.6, with 21 of 21 windows kept. All four sit inside the oximeter's own display
tolerance. This is one subject, one session, one lighting condition, and is not
validation.

**Calibration.** The shrinkage-toward-the-corpus-mean failure documented in Card 1 is
**absent** here. Validation bias is +0.40 bpm on DLCN and +0.45 on MCD-rPPG, and on the
MCD subset above it is near zero across 63-113 bpm (window bias -0.23 bpm, primary set).

The one consistent negative is UBFC-rPPG's regression set: -0.784 mean signed error
across its 8 subjects, 6 of them seen in training. That corpus sits at 90-123 bpm, the
top of this app's stated range, and the largest single error in the set is -3.15 bpm on
subject 11 at 123 bpm — the fastest, and a training subject. High rates are under-read.
v2's validation bias on UBFC-rPPG, -3.13 bpm over 7 subjects, is no evidence either way:
that figure barely moves with the model (Training Reference).

On UBFC-Phys T1 the window bias is **positive**: +4.46 bpm for PhysNet. The 256 windows
where both estimators lock onto a higher component read on average 29.6 bpm high and
carry about 2 bpm of it. Without them, a split made for description only, PhysNet
still reads +2.46 bpm high at rest, against +0.66 for POS. This is the opposite
direction to the Card 1 shrinkage and to the UBFC-rPPG under-read, and it has not been
explained.

### Refusal Behaviour

The model does not always answer, and that is deliberate: a qualified wrong number
is worse than a refusal. Every threshold below was set by measurement.

```text
band-edge rejection      a spectral peak pinned to the search-band edge is not a
                         peak, so the window returns no rate at all
confidence gate          windows below 0.65 spectral concentration are discarded
MAD outlier rejection    windows beyond 3 MADs from the median are discarded
minimum usable windows   fewer than 3 surviving windows is not a reading
minimum usable fraction  below 0.25 surviving, no value is reported at all
acquisition rate         below 20 fps refused outright, below 27 fps flagged,
                         above 33 fps flagged (each window spans less time)
framing                  a box clamped by more than 2% of its side is refused
face found               the face is looked for in 12 frames spread over the capture:
                         found in 9 or fewer refused, in 10 or 11 flagged
face in the box          less than half the face inside the frozen box in any of
                         those frames refused; more than 5% outside it flagged
second face              a second face at least half the subject's width is flagged
frame aspect             outside 1.20-1.90 the capture is flagged off-distribution
head motion              median crop displacement >= 1.7 px per window, or >= 0.9 px
                         with a regular rhythm in half the windows, is refused
```

Statuses surfaced to the user: `ok`, `degraded_capture`, `unstable`,
`insufficient_quality`, `insufficient_frames`, `no_estimate`, `capture_rejected`.
The app never shows a value without its status and confidence beside it.

Acquisition rate is a **hard** gate because spectral confidence cannot detect a
wrong time base: a 10 fps webcam capture once produced a confident reading about
7 bpm below a known resting heart rate.

On VitalVideos-WW crops thinned from 60 fps and told the true rate, the error held down
to 24 fps, and at 22 and 20 fps a few recordings were read confidently low (NB_P3_38).
Neither threshold has been moved: that needs its own rule, re-recorded regression
baselines and phone captures.

### Limitations

- **Variability was not confirmed beyond one laboratory rig, and the app reports none.**
  Tested under a rule fixed before any camera beat was computed (NB_P3_37; PhysNet v2
  weights SHA-256 f30fae25…e6b8; run 2026-10-30):

  > Pulse-rate variability (60 s SDNN), stationary adults with normal breathing. On the 236
  > of 300 VitalVideos-WW recordings the app's gates accept with a usable, unflagged ECG
  > (lossless lab video at 30 fps, not a browser capture), PhysNet v2 does not recover 60 s
  > SDNN: within 10% of a contact PPG in 9% of recordings (95% interval 6-14%; within 20%:
  > 18%). Against ECG the contact PPG itself lands within 10% in 94% and the camera in 8%,
  > so the word "HRV" is not earned. POS: 2%; v3 on the 49 of its 60 validation recordings
  > among them: 10%. Strata not confirmed: all 15 (every Fitzpatrick, site, age, ECG-SDNN
  > and signal-quality group); 0 inconclusive. RMSSD is a negative on this rig: 3% within
  > 10%. Exploratory and separate: on Rice (14 subjects, one camera, gates bypassed; 12
  > stationary recordings), v2's SDNN had a +2.6% median error with 67% within 10% of a
  > finger oximeter (58-75% on 60 s spans). Research use only; no clinical, health-state or
  > rhythm interpretation.

  The colon after "SDNN" was added after the run so that the sentence cannot read as if 9%
  were the failures; no word or number changed. Behind the result: v2 finds 92% of the
  contact PPG's beats within 150 ms but times them to a median 15 ms, about twice the 8 ms
  of Rice's still recordings, with heavy tails, while the variability to be measured is
  small (median ECG SDNN 24 ms); the darkest skin types (Fitzpatrick 5-6) and the outdoor
  site, which are confounded in this set, reach 0%. The earlier negative on the 12 MCD
  subset recordings (3 of the 6 subjects in v2's training split: 90% of reference beats
  found, 46.5 ms of jitter against an RMSSD of 20-27 ms) was a property of that capture,
  not of the model, and 30 fps sampling costs only 3% of RMSSD when beat positions are
  refined sub-sample.

- **Respiratory rate is not read by this model.** Nothing in the face crop - head motion,
  colour intensity, pulse amplitude or the pulse-rate swing - beat a constant against a
  waist belt (NB_P3_39). The breathing reading behind the app's `--rr` switch comes from
  the torso below the face, by readout A, confirmed on lab video (NB_P3_40); its evidence
  and limits are in Card 3.
  
- **MCD-rPPG is the standing accuracy ceiling** — 6.84 bpm in v2's validation against
  about 3 on DLCN and UBFC-rPPG, and above 10 bpm for every architecture screened. Two
  candidate explanations, source frame rate and crop aspect, were each tested and
  eliminated. It remains unexplained.
- **The MCD subset used above was chosen by highest cardiac SQI**, so it is the
  cleanest available and its figures must not be quoted as MCD performance.
- **In-vehicle conditions fail outright.** Zero-shot on PhysDrive the checkpoint scores
  27.79 bpm MAE with +24.82 bpm bias and Pearson r of 0.11 — it is not tracking the
  reference at all. Training on PhysDrive repaired that corpus while destroying the
  other three, so no version of this model is usable in a moving vehicle.
- **Elevated heart rate is still untested.** Every held-out corpus is resting:
  VitalVideos references stay below 120 bpm (13 of 296 above 100), the training corpora
  hold 23 recordings above 120, and the MCD post-exercise recordings begin after the
  subject has settled. ECG-Fitness has 18 primary recordings above 120 bpm, but 15 are
  during exercise. Before the motion gate PhysNet reported 3 of them and 2 were more
  than 10 bpm off; with the gate it reports none (14 refused for motion, 4 by the
  quality gates). What evidence exists points one way: on UBFC-rPPG, the fastest resting
  corpus at 90-123 bpm, the regression set reads low on average (-0.78 bpm), and its
  largest error is on its fastest subject.
- **Slow pulses, browser-grade compression and lower frame rates were each tested once**,
  under a rule fixed before the run (NB_P3_38; VitalVideos-WW; PhysNet v2 weights SHA-256
  f30fae25…e6b8; through the app's own code; run 2026-11-01).

  *Below 60 bpm*, v2 kept a reading within 10% of the reference in 63.6% of windows (478 in
  42 recordings), against 85.8% at 65-90 bpm: -22.2 points, 95% -35.8 to -9.5, inconclusive
  against the 10-point bar. The loss is v2's rather than the confidence formula's - POS,
  read through the same formula, kept 7.9 points more good windows at low rates than at
  typical ones - and it shows as fewer usable windows: v2 reads 8.6% of low windows near
  twice the rate (0.3% at 65-90 bpm) but reports almost none of them.

  *Re-encoded* from the 12 raw recordings at half size, at the app's recorder setting (H.264
  at 0.651 bits per pixel per frame), 9 of the 10 recordings v2 reported uncompressed kept
  their reading within 0.72 bpm, and one that was marginal uncompressed (52% of its windows
  usable) lost it: inconclusive. Chroma subsampling alone moved no v2 reading by more than
  0.43 bpm (POS 0.49); a quarter of the rate, or VP8 at the same rate, cost two readings
  each; POS lost 4-6 of 10 at every lossy rate. The encoder imitates a browser's and is not
  one, so the figures above remain figures on lossless lab video.

  *Thinned* from the 60 fps crops and told the true rate, v2's error held down to 24 fps
  (mean change +0.02 bpm, 95% -0.05 to +0.11; 276 recordings reported, as at 30 fps), below
  the 27 fps flag. At 22 and 20 fps the result is unresolved: the typical recording read as
  well as at 30 fps, but 6 and 10 of about 255 were read lower, their error growing by 2 to
  44 bpm, and were still reported. POS kept its accuracy but lost coverage from 25 fps down
  (19 fewer at 24 fps).
- **Skin tone is characterised only within a site confound** (VitalVideos-WW, 300
  recordings, zero-shot). On the darkest skin the model withholds readings rather than
  reporting wrong ones: recordings reported at Fitzpatrick 1-6 were 100/100/100/100/96/61%
  (POS 100/100/100/97/77/28%), the mean error of reported values was 0.3-0.6 bpm at
  types 1-5 and 2.1 bpm at type 6 (one reading more than 10 bpm off), and window MAE at
  type 6 is 10.45 bpm against 0.47-1.02 at types 1-4. Type 6 is almost entirely the one
  outdoor site, where 79% of recordings were reported against 98-99% indoors, so skin
  tone, site and lighting cannot be separated here. Retraining with VitalVideos (v3,
  NB_P3_31) lowered the window error at types 5-6, but the app-level battery (NB_P3_32)
  found barely more readings reported there; a claim about skin tone needs an
  independent set.
- **Agreement with the classical cross-check is not corroboration.** PhysNet and POS
  read the same face video and can fail together. In 7.4% of UBFC-Phys T1 windows they
  agree within 5 bpm while both miss the reference by more than 20 bpm. The
  cross-check cannot flag those failures, so a value it confirms can still be wrong.
- **Exercise is out of scope.** During exercise both estimators lock onto the head's
  movement rhythm and report it as a heart rate with full confidence (ECG-Fitness,
  NB_P3_29). Since 2026-10-15 a periodic-motion capture gate refuses such captures. On
  the benchmark's primary set it refuses 27 of 28 bike and elliptical recordings, 12 of
  19 rowing and 1 of 33 speaking, and keeps every right reading at rest; wrong readings
  fall from 14 to 4 and wrong `ok` readings from 6 to 1 - a rowing session whose
  forward-back motion is mostly scale, which the gate's shift measure does not see. The
  thresholds were set on still recordings only; ECG-Fitness shaped the gate's design,
  so it confirms the gate rather than testing it.
- **Motion, lighting and backlighting** degrade the signal. The framing gate catches
  gross faults of position but not a badly lit face. On UBFC-Phys, window MAE is 6.97
  bpm at rest and 22.26 bpm during the speech task, with Pearson r of 0.66 and 0.22
  (each over its own reference-accepted recordings).
- **The face box is frozen for the capture**, matching training. A subject who moves
  substantially leaves their own crop.
- **Single-operator testing is not validation.** The device check above is one
  person in one session.

### Safety Statement

Research demonstration only. Not a medical device. Must not be used for diagnosis,
treatment, triage or monitoring decisions.

No capture is persisted: the uploaded clip is written to a temporary file that is
deleted under every outcome, and no frame, crop or clip is stored. The interface
states this while the camera is live.

### Attribution

`app/live_vitals/models/architectures/physnet.py` is an original implementation of
the published PhysNet architecture:

> Z. Yu, X. Li, G. Zhao. "Remote Photoplethysmograph Signal Measurement from Facial
> Videos Using Spatio-Temporal Networks." *BMVC*, 2019.

The classical cross-check implements POS (Wang et al., IEEE TBME 2017) and CHROM
(de Haan & Jeanne, IEEE TBME 2013), likewise reimplemented from the papers. No
third-party model code is redistributed in this repository. Project-wide attribution
is collected in `docs/citations.md`; dataset terms are in `docs/data_sources.md`.

The breathing reading behind the app's `--rr` switch (readout A) is not this model's and
is not covered by this card. It has its own, below: see Card 3.

---

## Card 3 — Respiratory-rate readout A (Phase 3, `app/live_vitals/`, behind `--rr`)

This card covers the breathing rate the Phase-3 app reads when its server is started with
`--rr`. Readout A is not a learned model: it is fixed signal processing, the principal
components of the pixels below the face, with no trained parameters, and nothing in Cards
1 or 2 transfers to it. The switch is off by default, and without it the page, its
requests and every payload are as they were before the switch existed.

### Readout Identity

```text
name: readout A (torso pixel components)
reading: app/live_vitals/signal/respiration.py, torso_rate
sha256: f9f31fa03882bba2... (first 16 hex, of the text with LF line endings)
stream and rules: app/live_vitals/capture/torso.py (TorsoStream, breathing_reading)
learned parameters: none
task: breathing rate from the motion of the torso below the face
unit: breaths/min, shown as a whole number
switch: --rr, on the web app and on the command line's analyze; off by default
status: experimental; the default waits on an independent webcam-grade test
```

`respiration.py` is frozen at the text NB_P3_40 confirmed, whose hash that notebook and
this card quote. Its own docstring therefore still describes it as connected to nothing in
the app; `torso.py` is the connection, and calls it unchanged.

### Intended Use

Intended use:

- research and portfolio demonstration, behind a switch that is off by default
- seated, still adults at rest, facing a webcam in landscape with the shoulders and upper
  chest in view
- one breathing rate over the capture's first 60 s, read between 6 and 42 breaths/min

Not intended for:

- diagnosis, treatment, triage or monitoring decisions
- normal ranges, colours that mean normal or abnormal, alarms, early-warning scores,
  apnoea or any health status: the page shows none of them
- talking, movement, exercise, lying down or children, none of which was tested
- close-up or portrait framing that leaves little of the chest below the face (see
  Limitations)
- claims across ages, skin types or breathing rates beyond those the tested recordings
  cover (see Limitations)

### Input Contract

The stream is a reduction inside the capture's own decode, not a second recording, upload
or camera stream. Its constants live in `capture/torso.py` and `signal/respiration.py`,
not in `app/live_vitals/config.py`, whose constants the heart-rate regression checks
certify.

```text
geometry          each decoded frame reduced with INTER_AREA to a shorter side of
                  120 px, aspect kept (640x480 becomes 160x120); only the rows below
                  the padded face box are kept, all columns, so the face never enters
                  the stream
time              blocks of round(fps / 10) consecutive frames averaged (3 at 30 fps);
                  at least 2 frames per block and 8-13 fps after averaging; the first
                  60 s read, nothing under 55 s
region            at least 8% of the reduced height below the box (the least
                  development read was 7.6%)
reading           each pixel's grey series detrended and band-passed to 0.08-1.0 Hz;
                  the first 5 principal components, each read for a spectral peak
                  within 6-42 breaths/min (a peak on either edge is refused as drift or
                  noise); the reading is the rate of the most concentrated component
```

Development read 120x132 frames at 10 fps (VitalVideos-WW's `frames_full`, reduced 8-fold
from 960x1056 at 60 fps). The app's reduction copies `check_rr.reduced_video`'s
arithmetic, and on the same files the two give equal readings (NB_P3_41).

### Development and Evaluation

**Development, NB_P3_39** (VitalVideos-WW's training split, 208 recordings with a
confirmed waist belt). Six camera readouts were screened against a belt recorded with the
video, each check's method fixed before it ran. Only the torso's motion in the whole frame
beat a constant at the training median: readout A put 197 of 208 within 2 breaths/min
(94.7%), against 71 for the constant. Nothing in the face crop - head motion, colour
intensity, pulse amplitude or the pulse-rate swing - beat the constant. A was chosen over
readout B, the torso's vertical shift, at a gate on 2026-11-06: the two tied on the gate's
measure, and A was ahead on mean absolute error (0.61 against 0.73 breaths/min).

**Confirmation, NB_P3_40** (the held-out split; the hash above; run 2026-11-06). Under a
rule fixed before any held-out frame was read:

> Respiratory rate from the motion of the torso, seated adults at rest. On the 56 of 60
> held-out VitalVideos-WW recordings whose waist belt an independent surrogate confirms
> (lossless lab video with the chest in frame, not a browser capture), readout A reads the
> breathing rate within 2 breaths/min of the belt often enough to clear a bar fixed in
> advance: 54 of the 56 recordings it reads (96.4%, 95% interval 87.9-99.0%; within 1
> breath/min 91.1%), coverage 100.0%, against 39.3% for a constant at the training median
> (exact McNemar p = 4.7e-10). A browser-grade encode (H.264 at 0.65 bits per pixel per
> frame, 11 recordings) did not move the reading. Developed on 208 training recordings
> (94.7% within 2 breaths/min), where no face-only readout beat the constant. Research use
> only: not a medical device, and no clinical reading of the rate.

Mean absolute error 0.53 breaths/min, bias -0.33, 95% limits of agreement -4.98 to +4.32.
With limits that wide a decimal would be false precision, so the page shows whole
breaths/min.

**The app's own path, NB_P3_41** (2026-11-08; each section's rule fixed before it ran).

- *Parity.* With the store's face box imposed, the app's stream gave the confirming run's
  readings on the 12 held-out recordings kept as raw video, lossless and at the app's
  recorder setting (24 readings, largest difference 3.6e-15 breaths/min). Through
  `crops_from_video` with the app's own face detector, all 12 were read at both, within
  0.01 breaths/min of readout A on the stored frames (20 `ok`, 4 indicative). These
  recordings were already read for the verdict, so they check code; nothing is claimed
  from them.
- *Framing.* All 20 landscape webcam videos on disk (UBFC-rPPG 8, MCD-rPPG 12) leave more
  than the 8% floor below the padded face box (median shares 0.26 and 0.28); UBFC-Phys's
  square 1024x1024 framing clears in 21 of 26. Geometry only: no breathing was read.
- *Torso size.* On the training split, the smallest third of torso regions (11-36 rows of
  132) put 73 of 74 readings within 2 breaths/min and holds 1 of the 11 misses, so the
  floor stays.

**Device testing, 2026-11-09** (NB_P3_41). Five captures of the developer on the live
page, laptop webcam in landscape, breathing paced to a metronome at 8, 12, 16, 20 and 24
breaths/min: readout A read 8.19, 11.87, 15.63, 19.71 and 23.02, all `ok`, at most 0.98
off, which meets a rule fixed before any capture (at least 4 of 5 within 2 breaths/min).
Readout B lay within 0.1 of A in each. One person, one room and paced breathing by someone
who knew the pace: this checks the live path - the browser's capture and encoder, the
upload, the stream and the page - and is not validation.

**Pending: an independent webcam-grade test.** COHFACE, studio-lit and natural-light
webcam recordings at 640x480 and 20 fps with a thoracic belt (Heusch, Anjos and Marcel,
2017), has been requested, and the protocol for it is fixed. The switch's default turns on
only if its studio sessions confirm; if it is refused, never received, inconclusive or not
confirmed, the reading stays lab-only, behind the switch, for research.

### Refusal Behaviour

A wrong rate shown with confidence is worse than none, so the reading is refused or
qualified rather than guessed:

```text
subject gates     the face checks (face not found, face outside the held box) and the
                  motion gate refuse breathing as they refuse heart rate; the face
                  checks' warnings (the face missed in one or two of 12 samples, a
                  second face, part of the face outside) make it indicative
too short         a capture under 55 s is not read
frame rate        fewer than 2 frames per block, or an averaged rate outside 8-13 fps,
                  is not read
too little chest  less than 8% of the reduced height below the face box is not read
no rhythm         no peak between 6 and 42 breaths/min, or one on either edge, is not
                  read
weak rhythm       a concentration below 0.561 is shown, marked indicative
```

Statuses: `ok`, `indicative` and `no_reading` (shown as "no reading"), each with its
reasons. The heart-rate model's own gates - the frame-rate band, the frame aspect, the
clamped box - and its window quality never refuse breathing: readout A reads where the
pulse fails, and in NB_P3_41 it read both files heart rate's framing gate refused.

The 0.561 cut is the development split's lowest fifth of readout A's concentration; 10 of
its 11 misses lay below it. Both held-out misses did too (there 8 of 10 readings were
right, against 46 of 46 above it), but that was seen after the run and the flag was
decided later, so the flag itself is untested.

Readout B, the torso's vertical shift, is shown beside A under Measurement quality and in
Diagnostics, and decides nothing: it reads the same torso. The page shows the whole-number
rate, its status chip and its reasons, and in Diagnostics the chosen component's trace,
its concentration and rank, the rows read, the averaged rate and B. It never shows a
range, a normal or abnormal colour, an alarm, a score, apnoea or a health status; the chip
is coloured by status, as heart rate's is, never by the value.

### Limitations

- **Confirmed on lab video, not on live use.** Readout A was confirmed on lossless lab
  video of seated, still adults with the chest in frame (NB_P3_40), and the app's path on
  recordings replayed through its own code (NB_P3_41). On live browser captures it has
  only the developer's paced self-check, which is device testing. The independent
  webcam-grade test is pending, and until it confirms, the switch stays off by default.
- **Who was tested.** The belt-confirmed recordings lean young (on the held-out split, a
  belt was confirmed for 17 of 18 participants aged 40 or under against 9 of 12 over
  60), only 7 of the 56 breathe at 8 or fewer or 25 or more breaths/min, and site and
  skin type are confounded. Children, lying down, talking and movement were not tested.
- **The chest must be in view.** The same participants' close-up iPhone recordings left a
  median 4.5 of 240 rows below the face box, and only 6 of 12 could be read (NB_P3_40).
  The page's chest chip and shaded band guide the framing; how users frame themselves has
  not been measured.
- **Paced is not spontaneous.** The self-check's breathing followed a metronome.
  Spontaneous breathing is less regular, and the bar was met on it only in lab recordings.
- **The face crop carries no breathing rate here.** Head motion, colour intensity, pulse
  amplitude and the pulse-rate swing each failed to beat a constant (NB_P3_39), which is
  why the app keeps a separate torso strip.
- **Agreement between A and B is not corroboration.** Both read the same torso pixels and
  can fail together; in development they were right together in 188 of 208.
- **The edges of the stream's rules are untested.** The 8% floor sits near the smallest
  torso region development read (7.6%), the 8-13 fps band around the 10 fps it read, and
  the 55 s minimum just under the 60 s it read; nothing below or outside them was read.
- **Single-operator testing is not validation.**

### Safety Statement

Research demonstration only. Not a medical device. Must not be used for diagnosis,
treatment, triage or monitoring decisions; the rate carries no clinical interpretation.

The area below the face (shoulders and upper chest) is also analysed, for breathing, in
memory only; the breathing stream holds no face. As for heart rate, no frame, crop, strip
or clip is stored: the strip lives in the request's memory and is discarded with it. With
the switch on, the capture card says so beside the camera.

### Attribution

Readout A, the torso stream and the breathing rules are original code; `resp_rate`, which
reads each component, is NB_P3_27's readout, the one that set the belt reference. No
third-party code is used. COHFACE, the requested test set, is described in G. Heusch,
A. Anjos, S. Marcel, "A Reproducible Study on Remote Heart Rate Measurement",
arXiv:1709.00962, 2017; its required citation and terms join `docs/data_sources.md` when
the data is received. Dataset terms for VitalVideos-WW are in `docs/data_sources.md`.