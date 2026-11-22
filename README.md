# QualityPhys / CRVSE

QualityPhys / CRVSE (Camera Remote Vital Signs Estimator) is a research project that reads
vital signs from webcam video. Its deliverable, `app/live_vitals/`, is a browser app that
measures heart rate from the face with a trained model, PhysNet v2, cross-checked by a
classical method that shares none of its assumptions, and, behind a switch, breathing rate
from the motion of the torso. It is not a medical device, not a diagnostic tool, and not
validated for clinical decision-making.

It is built to show three things: it refuses rather than guesses, and every gate that
withholds a reading was set by measurement; its decisions rest on rules fixed before the
runs that tested them; and its negative results stand beside the positive ones. The table
shows how far each reading's evidence reaches, rung by rung.

| Evidence | Heart rate | Respiratory rate | Pulse-rate variability |
| --- | --- | --- | --- |
| Lab video | cross-subject validation in training: 5.22 bpm shared MAE | developed on VitalVideos-WW's training split (197 of 208 within 2 breaths/min), confirmed on its held-out split under a rule fixed before the run (54 of 56) | Rice iPPG, one laboratory camera, gates bypassed: SDNN within 10% in 8 of 12 |
| The app's own code | held-out lab video: UBFC-Phys at rest 6.97 bpm, VitalVideos-WW 3.12 bpm window MAE | the app's path reads the 12 raw held-out recordings within 0.01 breaths/min of the confirming run | VitalVideos-WW, a rule fixed before the run: 9.3% within 10% of a contact PPG - not confirmed |
| Device testing | none committed | five paced captures of the developer, each within 1 breath/min of the pace | none: the app reports no variability |
| An independent webcam test | missing | missing: the condition for turning the reading on by default | not reached |

```mermaid
flowchart LR
    capture["Browser page<br>camera, one 60 s clip"] -->|"one upload"| decode["Server<br>decodes every frame"]
    decode --> box["Face box from 12 sampled frames,<br>held for the whole capture"]
    box --> crop["72 × 72 face crop<br>at 30 fps"]
    crop --> physnet["PhysNet v2<br>pulse waveform"]
    crop --> pos["POS<br>classical cross-check"]
    physnet --> gates{"Capture and<br>window gates"}
    pos --> gates
    gates -->|"pass"| reading["Heart rate with its<br>status and confidence"]
    gates -->|"fail"| refusal["Refusal with<br>its reason"]
    box -.->|"switch on"| torso["Torso strip<br>below the face box"]
    torso --> breathing["Readout A<br>breathing rate"]
```

A [technical report](docs/technical_report.md) describes the methods, the rules fixed
before the runs, the verdicts and the negative results.

## Evidence at a Glance

Measured end to end through the same code path the app uses. UBFC-Phys was never used
in training, and VitalVideos-WW was not used to train the shipped model, v2. Six of the
8 UBFC-rPPG subjects and 3 of the 6 MCD-rPPG subjects below were in v2's training split,
so those two rows check the pipeline rather than held-out accuracy (see the model card).

| Evaluation | Result |
|---|---|
| UBFC-Phys, 168 recordings, never trained on | rest (T1): **6.97 bpm** window MAE, 3.93 recording MAE |
| VitalVideos-WW, 300 recordings, zero-shot | **3.12 bpm** window MAE; `ok` recordings **0.37 bpm** (249 of the 252 with a reference reading) |
| UBFC-rPPG regression set, 8 subjects (6 in training) | 1.24 bpm mean window MAE, −0.78 signed |
| MCD-rPPG subset, 6 subjects / 12 recordings (3 in training) | 1.34 bpm window MAE, 3.20 RMSE, 12/12 reporting |
| Cross-subject validation during training | **5.22 bpm** shared MAE (DLCN 3.08, MCD 6.84, UBFC 3.13) |
| Beat timing and pulse-rate variability, Rice iPPG: 12 still subjects, one lab camera, the app's gates bypassed (exploratory; Rice's rig only) | beats timed to **8 ms**; SDNN within 10% of a finger oximeter in **8 of 12**, RMSSD in 5 of 12 |
| Pulse-rate variability, VitalVideos-WW: 236 recordings the app's gates accept, a rule fixed before the run (NB_P3_37) | beats timed to **15 ms**; 60 s SDNN within 10% of a contact PPG in **9%** (95% 6–14%) - **not confirmed**; RMSSD 3% |
| Respiratory rate from the motion of the torso, seated adults at rest, VitalVideos-WW: 56 held-out recordings with a confirmed waist belt, lossless lab video, a rule fixed before the run (NB_P3_40) | **54 of 56** within 2 breaths/min of the belt (95% 88–99%), against 39% for a constant - **confirmed**; an encode at the app's recorder setting moved no reading |
| Paced breathing, five live captures of the developer with the breathing reading switched on (device testing, not validation; NB_P3_41) | pace 8 / 12 / 16 / 20 / 24 → readout A 8.2 / 11.9 / 15.6 / 19.7 / 23.0 breaths/min |

The two variability rows are the honest boundary. Heart rate works. Beat timing good enough
for variability does not carry over: on one laboratory camera SDNN held in most still
recordings, but a test fixed in advance on an independent set did not confirm it, and the
app reports no variability - see *What It Cannot Do*. Respiratory rate is the opposite
case: it holds on lab video, read from the torso, and the app reads it behind a switch that
stays off by default until an independent webcam-grade test confirms it.

## What the App Does

`app/live_vitals/` captures in the browser and analyses in Python. One codebase serves
laptop and phone: the browser records a 60-second clip with `getUserMedia` and
`MediaRecorder` and uploads it once; the server runs the same `crops_from_video` path
used by every validation script, so preprocessing parity between evaluation and
deployment is structural rather than defended by review.

The interface reports a heart rate with its confidence and status, an independent
classical cross-check, a per-window trend, and a diagnostics panel holding every number
behind the reading. Heart rate is the only vital sign it reports by default: pulse-rate
variability was tested and not confirmed (see *What It Cannot Do*), and respiratory rate,
confirmed on lab video from the motion of the torso, is read only behind a switch (see
*Respiratory rate, behind a switch*, below).

![The app after a 60-second capture: heart rate 64.8 bpm with status ok; measurement quality with confidence 0.91, 21 of 21 windows used and a 30.0 fps capture rate; POS at 64.5 bpm as the classical cross-check; and the per-window trend](docs/images/app_result.png)

*One resting capture. Hollow points in the trend are windows the quality gates discarded,
and the dashed line is the reported median. One capture is an illustration, not
validation.*

<details>
<summary>While a capture is analysed</summary>

![The app after recording: the capture accepted at 640x480 and 30 fps, the analysis running, and no value shown yet](docs/images/app_analysing.png)

</details>

**No capture is stored.** The uploaded clip goes to a temporary file deleted under every
outcome; no frame, crop or clip is persisted. The interface says so while the camera is
live. With the breathing reading switched on (`--rr`), the area below the face (shoulders
and upper chest) is also analysed, for breathing, in memory only; the breathing stream
holds no face. One dependency reports usage of its own: MediaPipe, the face detector, is
built to send Google platform and version details, the task's name, timings, call counts
and error codes. Its log format has no field for an image, a landmark or a reading.

### It refuses to answer

A qualified wrong number is worse than no number. Every threshold below was set by
measurement, not taste:

| Gate | Behaviour |
|---|---|
| Band-edge peak | A spectral peak on the search-band edge is not a peak - window discarded |
| Confidence | Windows below 0.65 spectral concentration discarded |
| MAD outliers | Windows beyond 3 MADs from the median discarded |
| Usable windows | Fewer than 3 survivors is not a reading |
| Usable fraction | Below 0.25 surviving, no value is reported |
| Acquisition rate | Below 20 fps refused outright; below 27 fps flagged; above 33 fps flagged, since each window then spans less time than in training |
| Framing | A face box clamped by more than 2% of its side is refused |
| Face found | The face is looked for in 12 frames spread over the capture: found in 9 or fewer, the capture is refused; in 10 or 11, flagged. The command line's `camera`, a diagnostic, looks only at 12 frames before it starts |
| Face in the box | Less than half the face inside the frozen face box in any of those frames is refused; more than 5% of it outside is flagged |
| Second face | A second face at least half as wide as the subject's is flagged |
| Frame aspect | A frame outside 1.20-1.90 width to height is flagged as off-distribution |
| Head motion | A capture whose face crop moves 1.7 px or more per window, or 0.9 px or more with a regular rhythm in at least half the windows, is refused |

Acquisition rate is a hard gate because spectral confidence cannot detect a wrong time
base: a 10 fps capture once produced a confident reading about 7 bpm below a known
resting heart rate.

### Two estimators, deliberately not blended

The neural model is primary. `hr_spectral` runs beside it - POS, CHROM and GREEN, fixed
linear projections with no learned parameters - as a cross-check that fails on different
things. Where they agree, that is corroboration rather than a model confirming itself.

Blending them was tested and rejected. POS and CHROM per-window errors correlate
almost perfectly on UBFC, so averaging them buys almost nothing; averaging the
model with a classical estimate made MCD far worse. The value is in the
disagreement, which the diagnostics panel surfaces.

### Respiratory rate, behind a switch

Started with `--rr`, the app also reads the breathing rate, from the motion of the torso
below the face. During the capture's own decode it keeps a reduced strip of each frame
below the padded face box - shorter side 120 px, averaged to about 10 fps - which never
holds the face, and reads it with readout A, the principal components of those pixels
(`app/live_vitals/capture/torso.py`, calling `app/live_vitals/signal/respiration.py`
unchanged). While the camera is live, a chip says whether enough of the chest is in view,
and the band read for breathing is shaded below the face box. A tile beside heart rate
shows whole breaths/min with a status - `ok`, `indicative` or no reading - under the note
"experimental · torso motion · seated and still"; it shows no range, no normal or abnormal
colour and no alarm. Readout B, the torso's vertical shift, sits beside it as a
cross-check that decides nothing.

The face checks and the motion gate refuse it as they refuse heart rate; so does a capture
under 55 s, one with less than 8% of the frame's height below the face box, or one with no
rhythm between 6 and 42 breaths/min, and a weak rhythm is marked indicative. Heart rate's own
gates - frame-rate band, aspect, clamped box, window quality - do not decide it.

The switch is off by default and stays off until an independent webcam-grade test
confirms the reading. Readout A was confirmed on lab video (NB_P3_40: 54 of 56 held-out
recordings within 2 breaths/min of a waist belt); through the app's own code it reproduced
that run's readings, and five paced captures of the developer read within 1 breath/min of
the pace (NB_P3_41; device testing, not validation). COHFACE, webcam recordings with a
breathing belt, has been requested for the independent test. Readout A's evidence and
limits are in [Card 3 of the model card](docs/model_card.md#readout-identity).

## The Model

```text
name:        hr_physnet_v2
architecture: PhysNet 3D-CNN encoder-decoder (Yu et al., BMVC 2019)
parameters:  768,577 (3.11 MB)
input:       [1, 3, 160, 72, 72] — 160 frames of a 72×72 face crop at 30 fps
output:      160-sample BVP waveform; heart rate read out spectrally
trained on:  MCD-rPPG, DLCN, UBFC-rPPG
weights:     https://huggingface.co/MrCzaro/hr_physnet_v2  (CC BY-NC-SA 4.0)
```

The checkpoint is not committed here; `docs/model_card.md` Card 2 documents its input
contract, evaluation, refusal behaviour and limitations in full.

A candidate successor, `hr_physnet_v3`, is registered beside it: the same architecture
and input contract, retrained on v2's corpora with 240 VitalVideos subjects added
(NB_P3_31, arm A, seed 42). The app and the benchmark scripts can select it. The
app-level battery (NB_P3_32, 2026-10-15) kept v2 as the default: v3 reads more
accurately where both report, but did not report enough more often at Fitzpatrick 5-6
to meet the pre-registered rule. Its checkpoint is not committed either.

### Why this one

Seven architectures were trained on one fixed pipeline - five in the original screen,
with RhythmFormer and PhaseNet added afterwards. Best cross-subject validation MAE on
the shared three corpora, taking each model's strongest run:

| Model | Shared MAE | DLCN | MCD | UBFC-rPPG | Parameters |
|---|---:|---:|---:|---:|---:|
| RhythmFormer | **4.26** | 2.14 | 5.77 | 4.68 | 3.33 M |
| **PhysNet v2** | **5.22** | 3.08 | 6.84 | 3.13 | **0.77 M** |
| PhysFormer v2 | 5.63 | 2.88 | 7.70 | 3.12 | — |
| PhaseNet (SNR) | 6.15 | 2.88 | 8.56 | 4.68 | — |
| RhythmMamba v2 | 7.50 | 6.56 | 8.30 | 3.12 | — |

The UBFC-rPPG column rests on 7 validation subjects and barely depends on the model: two
pairs of models score identically (3.12 and 4.68), and from epoch 8 on v2's own figure was
always 3.118, 3.134 or 4.685. It cannot rank them; DLCN and MCD-rPPG do.

TYrPPG and EfficientPhys were dropped at the screen stage - 10.77 and 12.71 shared MAE,
and TYrPPG at roughly 26 minutes per epoch - and were not retrained.

RhythmFormer is the most accurate and is **not** used: it has 4.3× the parameters
and its inference cost does not fit a capture-then-analyse loop on a laptop or phone.
PhysNet gives up 0.96 bpm for that. Size and latency are selection criteria here, not
only accuracy.

### The loss mattered more than the architecture

Moving to an SNR loss moved three of the four architectures it was tried on, and moved
them by more than the gap between architectures. The earlier loss was a frequency-matching
term for PhysNet, PhysFormer and RhythmMamba, and PhaseNet's own for PhaseNet:

| Model | earlier loss | SNR loss |
|---|---:|---:|
| PhysNet | 7.31 | **5.22** |
| PhysFormer | 9.71 | **5.63** |
| PhaseNet | 10.32 | **6.15** |
| RhythmMamba | 6.83 | 7.50 |

PhaseNet's two variants ran in one notebook on one split, but its SNR run also weighted
clips by signal quality, so its gap mixes the loss with the weighting. The other three
pairs cross a change of validation split - the
screen's 148 subjects against the SNR runs' 157, with 66 in both - so their gaps mix the
loss with the split. RhythmMamba is the exception and got slightly worse, so this is a
strong tendency rather than a rule. The gains land hardest on MCD-rPPG, which had been the
ceiling for every architecture screened.

## What It Cannot Do

Each of these was measured, not assumed.

**Heart rate variability.** Here a camera's beats can only be checked against another
pulse sensor or an ECG, so what a camera measures is pulse-rate variability. A rule fixed
before any camera beat was computed tested it on an independent set (NB_P3_37):

> Pulse-rate variability (60 s SDNN), stationary adults with normal breathing. On the 236
> of 300 VitalVideos-WW recordings the app's gates accept with a usable, unflagged ECG
> (lossless lab video at 30 fps, not a browser capture), PhysNet v2 does not recover 60 s
> SDNN: within 10% of a contact PPG in 9% of recordings (95% interval 6-14%; within 20%:
> 18%).

The rest of the statement - against ECG, where the word "HRV" is not earned, POS, v3, the
strata, RMSSD at 3% - is in the [model card](docs/model_card.md#limitations-1). The beats
are found but timed loosely, a median 15 ms, while the variability at rest is small (median
ECG SDNN 24 ms). On the Rice iPPG set (14 subjects, one fixed laboratory camera, the app's
gates bypassed) PhysNet v2 had timed beats to a median 8 ms and landed SDNN within 10% of a
finger oximeter's in 8 of 12 stationary recordings; that stands as a finding about Rice's
rig only. The earlier negative on the MCD-rPPG subset (90% of beats found, 46.5 ms of
jitter against 20–27 ms of RMSSD) was a property of that capture, not of the model, and the
frame rate is not the limit either: resampling a contact PPG to 30 Hz costs 3% of RMSSD when
beat positions are refined sub-sample. Averaging overlapping model windows barely helps,
because their errors are strongly correlated. A timing-aware training objective is untried.

**Respiratory rate, outside the lab.** The breathing reading behind `--rr` was confirmed
on lab video only. Read from the motion of the torso below the face, it put 54 of 56
held-out VitalVideos-WW recordings within 2 breaths/min of a waist belt (95% interval
88–99%; a constant at the training median: 39%), and an encode at the app's recorder
setting moved no reading (NB_P3_40; the full statement is in the
[model card](docs/model_card.md#development-and-evaluation)). Those are lossless
recordings of seated, still adults with the chest in frame; on live browser captures the
reading has only the developer's own paced check, which is device testing. Nothing in the
face crop - head motion, colour, pulse amplitude or the pulse-rate swing - beat the
constant (NB_P3_39), so the chest must be in view: a close-up phone framing of the same
people left too little torso below the face to read half of them. The recordings lean
young, only 7 of the 56 breathe at 8 or fewer or 25 or more breaths/min, and talking,
movement, lying down and children were not tested.

**In-vehicle conditions.** Zero-shot on PhysDrive: 27.79 bpm MAE, +24.82 bias,
r = 0.11 - not tracking at all. Training on PhysDrive repaired that corpus and destroyed
the other three.

**Skin tone.** Measured on VitalVideos-WW (300 recordings, zero-shot), within a site
confound. On the darkest skin the app withholds readings rather than reporting wrong
ones: recordings reported at Fitzpatrick 1-6 were 100/100/100/100/96/61%, and reported
values were 0.3-0.6 bpm off on average at types 1-5 and 2.1 bpm at type 6. Window error
at type 6 is 10.5 bpm against 0.5-1.0 at types 1-4; the gates keep it out of the
reported values. Type 6 is almost entirely the one outdoor site (79% reported there,
98-99% indoors), so this is a joint skin-tone, site and lighting result. The v3
candidate, trained with VitalVideos, reads types 5-6 more accurately but reports barely
more often (NB_P3_32).

**Elevated heart rate.** Still untested. Every held-out corpus is resting: VitalVideos
references stay below 120 bpm (13 of 296 above 100), and the training corpora hold only
23 recordings above 120. ECG-Fitness has 18 recordings above 120 bpm in its primary set,
but 15 are during exercise, and the app now reports none of them: the motion gate
refuses 14 and the quality gates the other 4. What evidence exists is unfavourable:
on UBFC-rPPG, the fastest resting corpus, the regression set (90-123 bpm) reads low on
average (−0.78 bpm), and its largest error is on its fastest subject.

**Slow pulses, browser compression and lower frame rates.** Each was tested once, under a
rule fixed before it ran (NB_P3_38; VitalVideos-WW, through the app's own code). Below
60 bpm PhysNet v2 kept a reading within 10% of the reference in 64% of windows, against 86%
at 65-90 bpm: inconclusive against the 10-point bar, and its visible failure is a window
reading near twice the rate. Re-encoded at the app's recorder setting (H.264, the same bits
per pixel per frame), 9 of 10 recordings kept their reading within 0.72 bpm and one marginal
recording lost it: inconclusive. VP8 at that rate lost two, and POS lost 6 of 10. Thinned
from 60 fps crops and told the true rate, v2 holds down to 24 fps, below the 27 fps warning;
at 22 and 20 fps a few recordings were read confidently low, and the result is unresolved.
The encoder imitates a browser's and is not one, the crops are lossless lab video, and no
gate was moved.

**MCD-rPPG remains an unexplained ceiling** - roughly 7 bpm against 3 on the other
corpora, for every architecture screened. Frame rate and crop aspect were each tested as
explanations and eliminated.

Also: motion, poor light and backlighting degrade the signal; the face box is frozen per
capture, so a subject who moves leaves their own crop; and single-operator testing is
not validation.

**Exercise.** Not for use during exercise. Both estimators read the head's movement
rhythm - pedalling, rowing - as a heart rate, with full confidence. A motion gate
refuses such captures: on the ECG-Fitness benchmark it refuses 27 of 28 bike and
elliptical recordings and 12 of 19 rowing ones, and keeps every right reading at rest.
For the default model one wrong answer with status `ok` remains, in rowing, whose
forward-back motion the gate does not measure. The gate was calibrated on still
recordings only; ECG-Fitness shaped its design, so it confirms the gate rather than
testing it.

## Setup

Python 3.14, from the repository root (PowerShell on Windows; `.github/workflows/ci.yml` runs
the same steps on Ubuntu):

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\venv\Scripts\python.exe -m app.live_vitals.scripts.fetch_assets
.\venv\Scripts\python.exe -m app.live_vitals demo
```

- **torch.** The CPU build above runs everything. With an NVIDIA GPU, take the CUDA build from
  PyTorch's index instead (`--index-url https://download.pytorch.org/whl/cu130`).
  `requirements-lock-windows.txt` is the development machine's exact environment.
- **Requirements.** `requirements.txt` is what the app imports; `requirements-dev.txt` adds what
  the tests and the demo need. The browser tests also need Chromium:
  `.\venv\Scripts\python.exe -m playwright install chromium`.
- **Assets.** `fetch_assets` downloads the face model (Google's MediaPipe face landmarker) and
  the v2 weights (Hugging Face; terms under *Licensing*) into `Data/Phase3/`, each checked by
  its SHA-256, and never overwrites a file already there. v3's weights are not published.
- **Demo.** `demo` writes the test suite's synthetic clip, a face pulsing at 72 bpm with no
  person and no dataset behind it, and reads it through the app's capture path with every
  model whose weights are in place.
- **HTTPS.** For a phone on the LAN, put `qualityphys-local.pem` and
  `qualityphys-local-key.pem` (made, for example, with mkcert for the machine's address) in
  `certs/`. Both stay out of git.
- **Data.** The checks under *Verification* read datasets from one folder outside the
  repository: `D:\QualityPhys`, or the `QUALITYPHYS_DATA_ROOT` environment variable when it is
  set. None of that data is distributed here; `docs/data_sources.md` says where each set comes
  from.

| Check | Reads, under the data root |
| --- | --- |
| `check_ubfc_regression` | `demo_data\ubfc_rppg_subset`, and the v2 weights |
| `check_contract_parity` | the UBFC-rPPG subject folder or video it is given |
| `check_hrv_sampling_ceiling` | `demo_data\mcd_rppg_subset` |
| `check_hrv_from_video` | `demo_data\mcd_rppg_subset\.crop_cache`, crops an earlier run wrote |
| `check_rr` | `phase 3 datasets\vitalvideos_phase3_rc_none.h5` |

## Running It

```powershell
.\venv\Scripts\python.exe -m app.live_vitals.web.app          # http://localhost:8000
.\venv\Scripts\python.exe -m app.live_vitals.web.app --https  # https://localhost:8443
.\venv\Scripts\python.exe -m app.live_vitals.web.app --rr     # with the breathing tile
```

HTTPS is needed for camera access from a phone on the LAN; certificates are read from
`certs/` at the repository root. With `--https` the server listens on every network interface
and asks for no login, so run it only on a network you trust.

A command line exists for recorded video, with a diagnostic for direct webcam capture:

```powershell
.\venv\Scripts\python.exe -m app.live_vitals models
.\venv\Scripts\python.exe -m app.live_vitals analyze path\to\video.mp4
.\venv\Scripts\python.exe -m app.live_vitals analyze path\to\video.mp4 --rr
.\venv\Scripts\python.exe -m app.live_vitals camera --seconds 60
```

`--rr` switches the experimental breathing reading on: on the page, where it combines with
`--https`, and for `analyze`. `camera` does not take it. Without it, the page and every
payload are as they were before the switch existed.

`camera` is a diagnostic rather than the measured path: it captures through OpenCV, not the
browser, and its face checks look only at the frames before the capture starts.

## Verification

```powershell
.\venv\Scripts\python.exe -m pytest
.\venv\Scripts\python.exe -m app.live_vitals.scripts.check_ubfc_regression
.\venv\Scripts\python.exe -m app.live_vitals.scripts.check_contract_parity D:\QualityPhys\demo_data\ubfc_rppg_subset\subject11
.\venv\Scripts\python.exe -m app.live_vitals.scripts.check_hrv_sampling_ceiling
.\venv\Scripts\python.exe -m app.live_vitals.scripts.check_hrv_from_video
.\venv\Scripts\python.exe -m app.live_vitals.scripts.check_rr
```

`check_ubfc_regression` runs each subject through the app's own capture path and compares
the reported value, window MAE, usable fraction and status, and the capture's frame count,
measured rate and verdict, against a committed per-estimator baseline. It exits 1 on drift
or when the config, face model or weights differ from the baseline's, and 2 when there is
no comparable baseline. The HRV scripts carry a reference-against-itself control row; any
result there other than `0.00 / 100% / 0.0 ms` means the harness is broken rather than
the model. `check_rr` reruns the respiratory-rate readout on VitalVideos-WW's training split
and exits 1 unless it reproduces NB_P3_39's 240 readings exactly; its held-out stage
(`--stage confirm`) was NB_P3_40's one run and refuses to run again.

`pytest` needs no dataset. It runs on synthetic data: the heart-rate readout and its gating,
the capture gates, video decoding (AVI, MP4 and browser-style WebM), the web endpoints,
the HRV harness, the MCD-subset evaluation, the three robustness checks' rules, the
respiratory-rate readout and its checks, the breathing stream and its refusals, the
command line, and the capture page itself in headless Chromium, with the breathing tile
and without. It also holds every figure in this README to the committed result it comes
from (`app/live_vitals/tests/claims.py`). The ten page tests carry the `browser` mark and
need Playwright's Chromium (`python -m playwright install chromium`); `-m "not browser"`
leaves them out.


## Repository Map

```text
app/live_vitals/                   Phase-3 app: frame-based model, web + CLI  (current)
app/live_hr_demo/                  Phase-2 app: 1D POS/CHROM/GREEN demo       (frozen)
Notebooks/Phase 3 Notebooks/       Preprocessing, dataloader, 7 architectures, v2 retrains
Notebooks/Phase 2 Notebooks/       1D signal model search and audits
Data/                              Processing logs, frozen splits, evaluation summaries
docs/model_card.md                 One card per shipped model or readout; Cards 2-3 current
docs/data_sources.md               Dataset provenance, licensing boundary, model weights
docs/citations.md                  Architecture and classical-method citations
docs/notebook_index.md             Notebook chronology and research conclusions
LICENSE                            Apache-2.0, for project code and documentation
```

`app/live_hr_demo/` is retained deliberately as documentation of the Phase-2 work. It is
no longer developed and its model has a characterised calibration failure recorded in
Card 1 of the model card.

Datasets, HDF5 corpora, checkpoints, MediaPipe assets and local certificates are not
normal source files. They are ignored locally and carry separate terms.

## Research Arc

**Phase 1–2** built the pipeline on hand-crafted 1D signals: per-dataset ROI extraction,
POS/CHROM/GREEN construction, then a model search across 1D CNN, Inception, ResNet and
Transformer families. It produced a working demo and one clearly characterised failure -
the model shrank predictions toward a training-corpus mean near 88 bpm, giving a positive
bias for resting adults. Calibration was fitted and rejected: linear de-shrinkage reached
a correct slope at 38% worse MAE.

**Phase 3** moved to frame-based models that consume video directly and reconstruct
waveforms. Three corpora were re-preprocessed into a unified schema, seven architectures
were trained under one fixed pipeline, and the SNR-loss retrain produced the current
checkpoint. The shrinkage bias is gone: validation bias is +0.40 bpm on DLCN and +0.45 on
MCD-rPPG.

The app was rebuilt around the frame contract, with the quality gates and the classical
cross-check added on evidence gathered while validating it. Its heart-rate reading was then
tested under rules fixed in advance against slow pulses, browser-grade compression and lower
frame rates (NB_P3_38); none of the three moved a gate.

Respiratory rate followed. A feasibility review found that the earlier classical test
(NB_P3_01) had no reference recorded with the video. On VitalVideos-WW, whose waist belt
was recorded with it, six camera readouts were screened on the training split and only the
torso's motion beat a constant (NB_P3_39); one run fixed in advance confirmed it on the
held-out split (NB_P3_40). The app now keeps a reduced strip of the torso beside the face
crop and reads it behind a switch that is off by default: through the app's own code it
reproduced the confirming run, and paced captures of the developer read as paced
(NB_P3_41). The default waits on an independent webcam-grade test.

`docs/notebook_index.md` has the chronology.

## Data Sources

| Dataset | Role | Access |
|---|---|---|
| MCD-rPPG | training; a 6-subject subset checked through the app, 3 of them trained on | CC BY 4.0 (Hugging Face release) |
| DLCN | training, low-light robustness | CC BY-NC-SA 4.0 (Kaggle release) |
| UBFC-rPPG | training; an 8-subject regression set, 6 of them trained on | research use, no formal licence |
| PhysDrive | zero-shot in-vehicle benchmark | per request |
| UBFC-Phys | held-out evaluation: rest, speech and arithmetic tasks | per request / registration |
| ECG-Fitness | refusal benchmark only, never trained on: exercise, high heart rate | signed request, no redistribution |
| VitalVideos-WW | training + held-out evaluation, frozen 240/60 split; the pre-registered pulse-rate variability test | per request, academic and commercial separate |
| Rice iPPG (HRVCam) | evaluation only, forced readings: heart rate, and pulse-rate variability (exploratory; not confirmed on VitalVideos-WW) | download; citation required, no redistribution |
| MR-NIRP Indoor | evaluation only, forced readings: a second session, mostly on the Rice camera | request form; citation required, no redistribution |

Raw datasets are external materials and the repository licence grants no rights to
redistribute them. See `docs/data_sources.md` for the boundary, per-dataset terms, and
the reasoning behind the licence on published model weights.

## Licensing

Three artifacts, three positions:

- **Code and documentation** — Apache-2.0, per `LICENSE`.
- **Model weights** — CC BY-NC-SA 4.0, non-commercial. Weights inherit the most
  restrictive training input, which is DLCN. The reasoning is in `docs/data_sources.md`.
- **Datasets, third-party checkpoints, MediaPipe assets, certificates** — separate terms
  in every case; the repository licence does not reach them.

Two points in `docs/citations.md` affect distribution: the rPPG-Toolbox reference
implementation is under a Responsible AI licence whose behavioural restrictions include
diagnosing medical conditions without human oversight, and the PhaseNet reference
implementation states no licence at all. No third-party model code is redistributed here;
the architectures used are original implementations of published designs.

## Standing Position

The evidence supports this as a research and portfolio project, not a validated
measurement product. The stance throughout has been to state the scope narrowly, gate
what cannot be measured reliably, and publish the negative results - pulse-rate variability
not confirmed on an independent set, RMSSD out of reach, the rejected ensemble, the rejected
calibration, the unexplained MCD gap - alongside the numbers that worked.