# QualityPhys / CRVSE: Technical Report

*Heart rate from face video and breathing rate from torso motion, with refusal by design:
methods, rules fixed before the runs, verdicts and negative results.*

Cezary Tubacki · independent research project · GitHub [`MrCzaro`](https://github.com/MrCzaro)

**Version 1**, 2026-12-12, describing the code at tag `v0.11-research`. Licence: Apache-2.0, like
the rest of the repository's documentation (`LICENSE`). A research project: not a medical device,
not diagnostic and not clinically validated.

Cite as: Cezary Tubacki, *QualityPhys / CRVSE: Technical Report*, 2026,
<https://github.com/MrCzaro/QualityPhys---CRVSE-Project>, tag `v0.11-research`.

## Abstract

QualityPhys/CRVSE is a research application that reads heart rate from face video and, behind a
switch, breathing rate from torso motion, refusing to report when its gates find a capture unfit.
This report gives its methods and evidence, much of it judged by rules fixed before the runs.
Through the app's own code, PhysNet v2 reads VitalVideos-WW, which it was never trained on, at 3.12
bpm window MAE, and the readings it marks `ok` are 0.37 bpm from the reference on average; at rest
on UBFC-Phys, also never trained on, window MAE is 6.97 bpm. During exercise a motion gate refuses
most captures instead of reporting the head's movement as a pulse. Pulse-rate variability, found on
one laboratory camera, was not confirmed on an independent set: 9.3% of recordings came within 10%
of a contact PPG, against a bar of 50% on the interval's lower bound, so the app reports none.
Breathing rate was confirmed on held-out lab video, 54 of 56 recordings within 2 breaths/min of a
waist belt, but stays off by default until an independent webcam test confirms it. A retrained
model was more accurate on the darkest skin types but reported one more recording where its rule
required two, so it was not adopted. A test holds every figure to its committed source. The
evidence is lab video of people at rest; nothing here supports a clinical use.

## 1. Introduction

A camera can see the pulse. Each heartbeat changes the colour of the skin a little, and each breath
moves the chest; methods that read these signals from video are many (§3). Their published accuracy
is usually measured by their own code on recordings like those they learned from. An application
meets other cameras, faces, light and motion, and there the failure that matters is a confident
wrong number rather than a large average error.

This project builds such an application and holds it to three commitments. It refuses rather than
guesses: every gate that withholds a reading was set by measurement (§5). Its decisions rest on
rules fixed before the runs that tested them, so that a result could contradict the expectation.
And its negative results stand beside the positive ones.

The report's contributions are:

- a heart-rate reading evaluated through the app's own code on sets it never trained on, with its
  refusals counted beside its errors (§7);
- six rules fixed before their runs, with their verdicts, two of them negative (§2, Appendix A);
- a pulse-rate variability finding on one camera that an independent set did not confirm (§8);
- a breathing reading from the torso, confirmed on lab video and kept behind a switch (§9);
- the failures and traps met on the way (§10), and a test that holds every figure to its committed
  source (§6, §12).

The evidence for each reading sits on a ladder: lab video, the app's own code, device testing on
live captures, and an independent test. Heart rate stands on the second rung, with no committed
device test. Breathing rate reaches the third through the author's paced captures, but not the
fourth, an independent webcam test with a breathing reference, which is the condition for turning
it on by default. Pulse-rate variability, found on lab video from one camera, was not confirmed on
an independent set, so the app reports none.

## 2. Verdicts at a glance

Six rules were fixed before the runs they decided; the table gives each one's question, bar and
result. Two came out negative: v3 did not report enough more often to replace v2 (NB_P3_32), and
pulse-rate variability was not confirmed (NB_P3_37). Breathing rate was confirmed on lab video
(NB_P3_40), and the app's own path then passed its checks (NB_P3_41). Two of the three robustness
checks were inconclusive, and the third found v2 holding below the frame-rate flag (NB_P3_38). The
ECG-Fitness benchmark set no pass mark: it counts refusals and wrong readings by activity
(NB_P3_29). How firmly each rule was fixed, from committed before its run to agreed before it and
committed with its results, is graded in Appendix A.

*The six rules, in the order they ran.*

| Run | Question | Bar | Result | Verdict |
| --- | --- | --- | --- | --- |
| NB_P3_29, ECG-Fitness | When exercise hides the pulse, does the app decline? | None; refusals and wrong readings counted by activity | refuses 27 of 28 bike and elliptical recordings and 12 of 19 rowing ones; one wrong `ok` | Declines exercise; confirms the motion gate, which this set shaped |
| NB_P3_32, v3 against v2 | Does v3 replace v2 as the default? | at Fitzpatrick 5-6, a net 2 more of 23 recordings reported, losing at most 1 | one more, 21 against 20 | Not met: v2 stays |
| NB_P3_37, pulse-rate variability | Does v2's 60-second SDNN hold on an independent set? | within 10% of a contact PPG, with a 95% Wilson lower bound of 50% or more | 9.3% (6.2-13.7%) of 236 recordings | Not confirmed |
| NB_P3_38, robustness | Does the reading hold below 60 bpm, after a browser-grade encode, and at lower frame rates? | within 10 points of 65-90 bpm; none lost or moved beyond 1.0 bpm; error held within +0.5 bpm | 64% against 86%; 9 of 10 within 0.72 bpm, one lost; holds to 24 fps | Inconclusive; inconclusive; holds to 24 fps |
| NB_P3_40, breathing rate | Does readout A read the breathing rate on held-out lab video? | Wilson lower bound 70%, coverage 80%, McNemar p < 0.05 against a constant | 54 of 56 within 2 breaths/min (96.4%, 87.9-99.0%) | Confirmed |
| NB_P3_41, the app's breathing path | Does the app's path read as the confirming run did, and does the live page read a paced breath? | all 12 raw recordings within 1.0 breath/min; at least 4 of 5 captures within 2 | 12 of 12 within 0.01; 5 of 5 | Passes; the paced part is device testing |

## 3. Background

### Vital signs from a camera

Each heartbeat sends a pulse of blood through the small vessels of the skin, and blood absorbs
light, green light most strongly. A camera filming a face therefore records a faint periodic
change in the colour of the skin, far too small for the eye to see, at the rate of the heart.
Recovering that waveform from video is remote photoplethysmography (rPPG); the heart rate is the
waveform's dominant frequency.

Two families of method recover it. Classical methods average the colour of a patch of skin in
each frame and combine the three colour channels in a fixed way: the green channel alone [10],
chrominance differences (CHROM) [11], or a projection onto a plane orthogonal to the skin's own
colour (POS) [12]. They have no learned parameters. Learned methods such as PhysNet [13] read the
video itself and are trained to output the pulse waveform: they can learn what to ignore, but
only what their training data showed them.

Everything else that changes the colour or the position of the skin competes with the pulse:
head movement, speech, changing light, video compression, a frame rate too low for the waveform,
and darker skin, whose melanin absorbs more of the light the pulse modulates. The reference is a
difficulty of its own: a contact sensor on a finger or a wrist sees the pulse later than the face
does, and an ECG records the heart's electrical beat rather than the pulse itself.

Breathing reaches the same video in two ways: the chest and shoulders move, and breathing
modulates the pulse's rate, amplitude and baseline. Pulse-rate variability, the change in the
interval from one beat to the next, needs each beat timed to within a few milliseconds, a far
harder target than the average rate.

### Where the project started

The project's first phase built a pipeline on hand-crafted signals: regions of the face were
turned into POS, CHROM and GREEN traces for each dataset, and one-dimensional convolutional,
Inception, ResNet and Transformer models were searched on them. Its app, kept in the repository
and frozen, has one characterised failure: the model's predictions shrank towards the mean of its
training corpus, near 88 bpm, so resting adults were read high. A linear correction fitted on
training subjects restored the slope but left the error 38% larger, and was rejected. Card 1 of
the model card records both. The second phase, which this report describes, replaced the
one-dimensional signals with models that read the face video itself, and built the app around
one rule: a reading the evidence cannot support is refused, not qualified.

## 4. Data

Nine datasets were used (Table 1), each obtained under its provider's own terms. None is
redistributed here: the repository commits only what the project derived from them (processing
logs, the frozen splits and aggregate summaries, as `docs/data_sources.md` lists), and of
participants' attributes only MCD-rPPG's age, sex and BMI, in that set's processing logs, which its
licence allows; the per-recording result tables stay local. What a figure can mean depends on how
its set was used, so every result in this report names its set and that set's role. A set a model
trained on checks the pipeline, not held-out accuracy.

*Table 1. The datasets, grouped by role. Counts are recordings and subjects in the project's
stores.*

| Dataset | Recordings | Reference | Role | Terms |
| --- | --- | --- | --- | --- |
| MCD-rPPG [1] | 1200 recordings of 600 subjects, frontal webcam, at rest and after exercise | contact PPG | training; a 6-subject subset of 12 recordings checked through the app, 3 subjects trained on | CC BY 4.0 |
| DLCN [2] | 780 recordings of 98 people, four night-time lighting scenarios | contact PPG | training | CC BY-NC-SA 4.0 |
| UBFC-rPPG [3] | 42 recordings of 42 subjects at rest | contact PPG | training; an 8-subject regression set, 6 subjects trained on | research use, no formal licence |
| VitalVideos-WW [4] | 300 recordings of 300 participants, lossless lab video | contact PPG, ECG, waist belt | v2: zero-shot evaluation on all 300; v3: training on 240, 60 held out | per request, academic and commercial separate |
| UBFC-Phys [5] | 168 recordings of 56 subjects at rest, speaking and doing arithmetic | wrist PPG | held-out evaluation, never trained on | per request |
| ECG-Fitness [6] | 100 recordings of 17 subjects speaking, rowing, cycling and on an elliptical trainer | ECG | refusal benchmark only, never trained on | signed request, no redistribution |
| PhysDrive [7] | 283 recordings of 48 drivers in vehicles | contact PPG | zero-shot in-vehicle benchmark | per request |
| Rice iPPG [8] | 70 recordings of 14 subjects in five activities, one laboratory camera | finger oximeter | evaluation only: heart rate, and the discovery set for pulse-rate variability | citation required, no redistribution |
| MR-NIRP Indoor [9] | 15 recordings of 8 subjects, mostly a second session on the Rice camera | finger oximeter | evaluation only | citation required, no redistribution |

Two properties of these sets shape what follows. On VitalVideos-WW, skin type is confounded with
recording site: Fitzpatrick type 6, the darkest on that six-point scale of skin types, comes
almost entirely from the one outdoor site, so a skin-tone result there is also a site and lighting
result (§7). And the split the shipped model trained under was recovered after the fact, by
replaying its shuffle from the committed
processing logs: 6 of the 8 UBFC-rPPG subjects once described as held out were training subjects,
so that set now serves only to catch drift. Both splits are frozen in committed files,
`Data/phase3_split.csv` and `Data/vitalvideos_split.csv`; VitalVideos-WW's was fixed before any of
its video was processed.

## 5. The system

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

*Figure 1. One path from camera to reading. The clip is uploaded once, decoded by the function
every evaluation script calls, and then read or refused; nothing is stored.*

### One path from camera to reading

The app (`app/live_vitals/`) is a browser page and a Python server. The page records a
60-second clip with the browser's own camera and recorder and uploads it once. The server reads
it with `crops_from_video`, which decodes every frame and is the same function every evaluation
script in this report calls, so the evaluated path and the deployed path are one path rather
than two kept in step. The uploaded file is deleted whatever the outcome, and no frame, crop or
clip is kept.

### From frames to a heart rate

The face is found with MediaPipe's Face Landmarker in 12 frames spread across the capture, and
the median of their boxes, made square and padded by 0.6 of its side, is held for the whole
capture. Every frame is cut to that box and reduced to 72 × 72 pixels, and a rate above 30 fps
is decimated to it. PhysNet v2, a 3D convolutional network of 768,577 parameters trained on
MCD-rPPG, DLCN and UBFC-rPPG, reads windows of 160 frames, about 5.3 s, which advance by 80
frames, and outputs a pulse waveform for each. A window's heart rate is the waveform's strongest
frequency between 0.66 and 3.0 Hz (40 to 180 bpm), and its confidence is the share of the
spectrum's power concentrated at that peak. The reading is the median over the windows that
survive the gates, reported with a status.

POS runs on the central 35% of the same crop as a cross-check. It shares none of the network's
assumptions, it is shown beside the reading, and it decides nothing; averaging the two was tested
and rejected, so they are kept apart. Their agreement is not corroboration: the two can agree
and both miss (§10).

### The gates

A reading the evidence cannot support is refused rather than qualified. Table 2 lists each gate
and the measurement behind it; Card 2 of the model card gives the full refusal behaviour.

*Table 2. The heart-rate gates. A refusal shows its reason; a flag keeps the reading and marks
it.*

| Gate | Rule | Basis |
| --- | --- | --- |
| Acquisition rate | refuses below 20 fps; flags below 27 and above 33 fps | spectral confidence cannot detect a wrong time base; the first phase's frame-rate sweep (Card 1); rechecked for v2 under a rule fixed before the run, with no gate moved (§7) |
| Framing | refuses a face box clamped at the frame's edge by more than 2% of its side | a clamped box changes the crop's aspect from the stretch the model was trained on; measured per axis, as the training stores record it |
| Face found | of the 12 sampled frames, refuses at 9 or fewer with a face and flags at 10 or 11 | raw videos and the ECG-Fitness benchmark (`check_face_boxes.py`) |
| Face in the box | refuses under half the face inside the held box at any sample; flags more than 5% outside | the same videos |
| Second face | flags a second face at least half as wide as the subject's | the same videos |
| Head motion | refuses a crop moving 1.7 px or more per window, or 0.9 px or more with a regular rhythm in half the windows | still recordings only; ECG-Fitness never read (`calibrate_motion_gate.py`) |
| Frame aspect | flags a frame outside 1.20-1.90 width to height | the training video's 4:3 frames; a portrait capture read higher |
| Window quality | discards a window below 0.65 spectral concentration, peaking on the band's edge, or beyond 3 MADs of the median | portrait, 16:9 and moving captures (`config.py`) |
| Reading | reports no value from fewer than 3 surviving windows, or from under 25% of them | a median of a few windows, or of a small share, is noise (`config.py`) |

### Breathing, behind a switch

Started with `--rr`, the server also keeps, during the same decode, a reduced strip of each frame
below the padded face box: shorter side 120 px, averaged to about 10 fps. The strip never holds
the face. Readout A, the principal components of the strip's pixels, reads the breathing rate;
readout B, the strip's vertical shift, is shown beside it and decides nothing. The face checks
and the motion gate refuse a breathing reading as they refuse heart rate, and three refusals are
its own: a capture under 55 s, less than 8% of the frame's height below the face box, or no
rhythm between 6 and 42 breaths/min. The switch is off by default, for the reason §9 gives.

### Models are registered, not wired in

Each estimator is registered by name with its input contract and the recordings it trained on,
so the page and every benchmark script can select any of them, and a benchmark can set aside
the recordings a model trained on. PhysNet v2 is the default. Its candidate successor, v3,
trained with VitalVideos-WW added, is registered beside it (§7).

## 6. Methods

### Choosing the model

Seven architectures were trained on one pipeline, with the same stores, loader and augmentation,
and compared on cross-subject validation error over the three training corpora (the shared
score). Two findings decided the choice. The loss mattered more than the architecture: a
signal-to-noise loss moved three of the four architectures it was tried on by more than the gap
between architectures (Table 3). For PhysNet, PhysFormer and RhythmMamba it replaced a
frequency-matching term; PhaseNet's own loss had none, pairing negative Pearson with a
reconstruction term, and its signal-to-noise run also weighted clips by signal quality, so its
gap mixes the loss with the weighting. Only PhaseNet ran both losses
on one validation split; the other pairs also cross a change of split, 148 subjects against 157
with 66 in both, so their gaps mix the loss with the split. And size and speed were criteria from
the start: RhythmFormer, trained with the new loss only, scored best at 4.26 bpm, but it has 4.3×
PhysNet's parameters and its inference does not fit a capture-then-analyse loop on a laptop or a
phone. PhysNet gives up 0.96 bpm for that. Hyperparameter searches on PhysNet and RhythmMamba did
not beat their untuned baselines (NB_P3_19). UBFC-rPPG's part of the score barely separates the
models: it rests on 7 validation subjects, and two pairs of models score identically on it.

*Table 3. Shared validation MAE, bpm, with each loss, for PhysNet [13], PhysFormer [17], PhaseNet
[20] and RhythmMamba [18]; RhythmFormer [19] was trained with the signal-to-noise loss only, and
the rPPG-Toolbox [21] is the general code reference for this modelling. The earlier loss is the
frequency-matching one, except PhaseNet's own.*

| Model | Earlier loss | Signal-to-noise loss |
| --- | ---: | ---: |
| PhysNet | 7.31 | 5.22 |
| PhysFormer | 9.71 | 5.63 |
| PhaseNet | 10.32 | 6.15 |
| RhythmMamba | 6.83 | 7.50 |

### The split, recovered

Training used a subject-wise split drawn with seed 42. The shipped model's split turned out not
to be the architecture screen's: the same shuffle, run over the 785 subjects v2's training run
indexed (PhysDrive's included, to score it zero-shot), held out 157 subjects, where the screen
had held out 148 of 739. This was found by replaying both shuffles offline from the committed
processing logs; each replay reproduces its notebook's printout exactly. v2's split is now frozen
in `Data/phase3_split.csv`, and every evaluation states where its subjects sit in it, which is
how the regression set's trained-on subjects came to light (§4).

### Reproducing training before changing it

Before any new training recipe, the training path was checked by retraining v2's recipe (R0,
NB_P3_30) against a decision rule stated in that notebook: a last-epoch shared score within 1.0
bpm of v2's. R0 passed narrowly, at 6.45 against v2's 5.50, and the gap was traced to its
arithmetic: R0 had trained in bfloat16, and three seeds retrained in float16, as v2 was, ended at
5.49 to 5.61 (NB_P3_31).

Run-to-run noise then set what a comparison of recipes could resolve. The next recipe, R, aligned
two corpora's labels to their video and masked MCD-rPPG's Pearson term, whose label lag could
not be read. The interval R's rule used resamples subjects with the trained models fixed, and
that interval excludes zero for 3 of 6 seed pairs of one recipe: it measures the sampling of
subjects, not the spread between training runs. The rule called R better; with the seeds counted
as well, R − R0 is −0.16 bpm (95% −0.48 to +0.16), no measurable effect. R's recipe with
VitalVideos-WW's 240 training subjects added is the v3 candidate (§7).

### Evaluation through the app's own code

Every evaluation from §7 on runs through the code the app runs: recorded video through
`crops_from_video`, and the evaluation stores, which keep the app's own crop, through a runner
that reads every registered estimator with the app's readout and gates. The reference heart rate
is read from the reference signal over the same frames, and each window is paired with its
reference by its start frame. Two errors are given: window MAE, each window's reading against its
reference, and recording MAE, each reported value against its recording's reference. A refused
capture counts as not reporting, never as an error, so coverage is given beside accuracy; when two
estimators are compared, it is on the windows both read. Every interval is a 95% interval, and
how it was computed is stated with it. Each set is labelled by what it can show: held out
(never trained on), zero-shot (a corpus the model never saw), forced readings (the app's gates
bypassed, so the figure measures the method rather than the app), or a drift check (subjects a
model trained on).

### Rules fixed before runs

Where a decision rests on a result, its rule was written before the run, usually as Part 0 of the
notebook that holds it: the question, the data, one primary measure and, where a decision hangs on
it, the bar it must clear and the word each outcome would earn. The verdict then uses the word the
rule fixed, whichever way it fell. Six notebooks hold such rules (NB_P3_29, 32, 37, 38, 40 and 41);
the ECG-Fitness benchmark's protocol fixed its measures but no bar (§2). Appendix A gives each
one's commits and grades how firmly the repository's history shows that the rule came first; R0's
and R's rules, committed with their results, are not counted among them.

### The claims check

Every figure in the README, the model card and this report is pinned in the test suite to the
committed file it comes from: a summary an evaluation script wrote, a value a committed notebook
printed, a constant of the app's code, or a split file or processing log. A test fails when a
written figure is not a correct rounding of its source, and when a decimal, a percentage or a
count has neither a source nor a stated exemption. The suite runs on every push, so a summary
re-run with a different result breaks every document that quotes it until the document is
corrected. The two charts in §7 carry the hash of the values they were drawn from and are held
to them the same way.

## 7. Heart rate

### Where it reports, and how far off

Table 4 gathers PhysNet v2's results through the app's own code. On VitalVideos-WW, which v2
never trained on, the readings it marked `ok` were 0.37 bpm from the reference on average (249
of the 252 `ok` recordings have a reference reading). UBFC-Phys at rest is harder, at 6.97 bpm
window MAE against a wrist reference, in video recorded at about 35 fps that the app does not
decimate, so each window spans less time than in training. Speech and arithmetic raise the error
two to three times, and even at rest the two estimators sometimes agree while both miss (§10).
The MCD-rPPG subset reproduces through the app at 1.34 bpm window MAE, but half its subjects were
trained on, so it shows the pipeline intact rather than held-out accuracy. The UBFC-rPPG
regression set serves the same purpose: 1.24 bpm mean window MAE, with 6 of its 8 subjects
trained on, re-read through the app's capture path by a check that fails on any drift from a
committed baseline. Every held-out set here is of people at rest, with few high heart rates
among them, so elevated heart rate is untested (§11).

*Table 4. PhysNet v2 through the app's own code, bpm. Reported counts are over the recordings
with an accepted reference; window MAE compares each window's reading with its reference,
recording MAE each reported value with its recording's reference.*

| Set | Kind | Reported | Window MAE | Recording MAE |
| --- | --- | ---: | ---: | ---: |
| UBFC-Phys, rest | held out | 54 of 54 | 6.97 | 3.93 |
| UBFC-Phys, speech | held out | 27 of 33 | 22.26 | 12.95 |
| UBFC-Phys, arithmetic | held out | 40 of 41 | 15.86 | 6.42 |
| VitalVideos-WW | zero-shot | 272 of 296 | 3.12 | 0.62 |
| MCD-rPPG subset | drift check | 12 of 12 | 1.34 | 0.25 |

### Refusal shows up as coverage

![Two column charts by Fitzpatrick skin type, PhysNet v2 beside POS: the share of recordings each reported, and the mean absolute error of the reported readings](images/report/vitalvideos_skin_type.svg)

*Figure 2. VitalVideos-WW by Fitzpatrick skin type, zero-shot: the share of recordings each
estimator reported, and the mean absolute error of the reported readings that have a reference.
Type 6 comes almost entirely from the one outdoor site.*

On VitalVideos-WW the app withholds readings on the darkest skin rather than report wrong ones
(Figure 2). PhysNet v2 reported 61% of type-6 recordings against 96-100% at types 1-5, and its
reported values were 2.1 bpm off on average at type 6, against 0.3-0.6 bpm at types 1-5. POS
withheld more, reporting 28% at type 6, and was 0.6 bpm off where it did report. Because type 6
is almost entirely one outdoor site, these gradients are skin tone, site and lighting together,
and this data cannot separate them (§10).

### Exercise is refused, not read

![Stacked bars for speaking, rowing, and bike and elliptical: recordings refused at capture, withheld for too few clean windows, reported within 10 bpm, and reported more than 10 bpm off](images/report/ecg_fitness_activity.svg)

*Figure 3. ECG-Fitness's primary set of 80 recordings, by activity: what the app does with each.
The split of the reported readings by their error is a view the benchmark's rule did not fix in
advance.*

ECG-Fitness tests refusal only, under a protocol committed before the code that ran it
(NB_P3_29). During exercise both estimators read the head's movement rhythm as a pulse, with full
confidence (§10), so the question is whether the app declines. With the motion gate, calibrated
on still recordings only,
it refuses 27 of 28 bike and elliptical recordings and 12 of 19 rowing ones, and keeps every
right reading at rest (Figure 3). One wrong reading with status `ok` remains, in rowing, whose
forward-back motion the gate does not measure. ECG-Fitness shaped the gate's design, so this
result confirms the gate rather than testing it.

### Robustness, under rules fixed before the runs

Three further checks ran under one rule fixed before them (NB_P3_38), on VitalVideos-WW through
the app's code. Below 60 bpm, v2 kept a reading within 10% of the reference in 64% of windows,
against 86% at 65-90 bpm: inconclusive against the 10-point bar, its visible failure a window
read near twice the rate. Re-encoded at the app's recorder setting, 9 of 10 recordings kept
their reading within 0.72 bpm and one marginal recording lost it: inconclusive, while POS lost
6 of 10. Thinned from 60 fps crops and told the true rate, v2 holds down to 24 fps, below the
27 fps flag; at 22 and 20 fps the result is unresolved. No gate was moved.

### v3: more accurate, not more often

Retraining v2's recipe with the 240 VitalVideos-WW training subjects added (arm A, NB_P3_31)
improved the 60 held-out subjects by 1.39 bpm (95% t interval counting runs and subjects, 0.63
to 2.15), and those at Fitzpatrick 5-6 by 2.25 bpm, while the guards on v2's own validation held
(shared −0.08, MCD +0.06). Whether that gain reaches the app was then tested under a rule fixed
before the run (NB_P3_32): at Fitzpatrick 5-6, v3 had to report a net 2 more of the 23
held-out recordings than v2, losing at most one. It reported one more, 21 against 20, with no wrong
readings from either and a smaller error where both reported, 0.42 against 0.70 bpm. The primary
was not met, so v2 stays the default and v3 a registered candidate: its gain reaches the app as
accuracy, not as coverage. On ECG-Fitness it gave 16 wrong readings against v2's 14, within the
rule's margin of two.

## 8. Pulse-rate variability

A camera's beats can be checked only against another pulse sensor or an ECG. The pulse reaches
the face and the finger later than the heart's electrical beat, and that delay itself varies, so
what a camera can measure is pulse-rate variability; heart-rate variability is a word an ECG has
to earn.

### Found on one camera

On the Rice iPPG set, one laboratory camera with the app's gates bypassed, PhysNet v2 timed beats
to a median 8 ms against a finger oximeter, and its SDNN, the standard deviation of the intervals
between beats, over each still recording landed within 10% of the oximeter's in 8 of 12; RMSSD,
the root mean square of the differences between successive intervals, which weighs beat-to-beat
jitter far more, did so in
5 of 12. MR-NIRP Indoor, a second session mostly on the same camera unit, repeated the pattern:
SDNN within 10% in 6 of 7 still recordings, RMSSD in 1 of 7. These are discovery figures from
one rig, and the test that followed took its condition and its 60-second unit from them.

### Not confirmed on an independent set

A rule fixed before any camera beat was computed on VitalVideos-WW (NB_P3_37) tested the finding
on the 236 of its 300 recordings the app's gates accept with a usable, unflagged ECG. v2's
60-second SDNN would be confirmed if it landed within 10% of a contact PPG's often enough that
the 95% Wilson interval's lower bound reached 50%, and not confirmed if the upper bound fell
below 50%. It landed within 10% in 9.3% of recordings (6.2-13.7%): not confirmed. The reference
was not the problem, since the contact PPG itself came within 10% of the ECG in 93.6%, against
7.6% for v2. The beats were found but timed loosely, a median 15 ms, while the variability at
rest was small, a median ECG SDNN of 24 ms. RMSSD came within 10% in 3.0%, below the 25% the rule
set for reopening it, so it stays closed. The app reports no variability, and the Rice result
stands for that rig only.

### What it was not

An earlier negative on the MCD-rPPG subset, where 90% of beats were found with 46.5 ms of jitter
against an RMSSD of 20-27 ms, was a property of that capture rather than of the model. Nor is
the frame rate the limit: resampling a contact PPG to 30 Hz costs 3% of RMSSD when each beat's
position is refined between samples. Averaging overlapping windows of the model barely helps,
because their errors are strongly correlated; a training objective aimed at beat timing is
untried.

## 9. Respiratory rate

### An earlier negative, reopened

The project's first test of breathing from the face (NB_P3_01) compared classical facial signals
with MCD-rPPG's breathing-rate label and found nothing. A later review found that neither of its
references could tell a working method from a constant: the label is a whole-number spot value,
and the beat-timing comparison used an ECG taken at a separate stand rather than with the video.
The verdict was revised to inconclusive, and the question moved to the one dataset in hand with a
breathing reference recorded with the video: VitalVideos-WW's waist belt.

### Developed on one split, confirmed on the other

Six camera readouts were developed on VitalVideos-WW's training split (NB_P3_39). Only the motion
of the torso in the whole frame beat a constant at the training median: readout A, the principal
components of the torso's pixels, put 197 of 208 recordings with a confirmed belt within 2
breaths/min, against 71 for the constant. Head motion in the face crop, and the face's colour
intensity, pulse amplitude and pulse-rate swing, did not beat it, so the chest must be in view.

A rule fixed before any held-out frame was read (NB_P3_40) then tested readout A once, on the 60
held-out subjects. It put 54 of the 56 recordings with a confirmed belt within 2 breaths/min
(96.4%, 95% Wilson interval 87.9-99.0%), against 39.3% for the constant: confirmed. Its mean
absolute error was 0.53 breaths/min, with 95% limits of agreement of −4.98 to +4.32. Of the
held-out recordings, 12 were also kept as raw video. An encode at the app's recorder setting had
no effect on the readings of the 11 among them with a confirmed belt, but close-up phone
recordings of the same people left too little torso below the face to read half of them.

### Through the app's own code

Through the app (NB_P3_41), readout A's copy in the app matched the original to within rounding
error in all 24 readings compared, and the app's own path read all 12 raw held-out recordings
within 0.01 breaths/min of the confirming run, lossless and at the recorder setting. All 20
landscape webcam videos on disk leave more than the 8% floor below the face box, and on the
training split the smallest third of torso regions cost no accuracy. Five paced captures of the
author, with a metronome set from 8 to 24 breaths/min, read within 1 breath/min of the pace:
device testing, not validation.

### Context, and the switch

Cleared software that reads breathing from the same signal shows what accuracy a regulator has
accepted. FaceHeart's FH Vitals SDK-RR reads chest-wall movement and reported a root-mean-square
error of 1.2 breaths/min against capnography in 420 adults, under a claim of 2 or less [14].
Presage's SmartSpectra reads the upper torso's movement, with 95% limits of agreement of −2.17 to
+2.23 breaths/min over 95 subjects pooled, against an acceptance bound of 3 [15]; its predicate,
Oxehealth Vital Signs, reads chest-wall movement with a root-mean-square error of 2 [15, 16].
NB_P3_40 is not comparable with these: its reference is a waist belt, not capnography; it holds
56 lab recordings of seated adults; and its measure, within 2 breaths/min, was fixed before the
run for its own question. It supports no device claim.

The breathing reading therefore stays off by default, and turns on only when an independent
webcam test with a breathing reference confirms it; no such test is in hand. Until then the app
offers it behind a switch for research. Its evidence is lab video of seated, still adults with
the chest in frame; the cohort leans young, and only 7 of the 56 breathe at 8 or fewer or 25 or
more breaths/min. Talking, movement, lying down and children are untested.

## 10. Failure analyses and traps

Five failures bound where a reading can be trusted. Eight traps follow: errors that raised no
exception and produced numbers that looked right, each found only by checking against a second
source.

### Where the reading fails

**Exercise.** During exercise both estimators lock onto the rhythm of the head's movement and
report it as a heart rate, with full confidence. In an exploratory analysis of the ECG-Fitness
windows the benchmark scored as confidently wrong, 86% of PhysNet's on the bike and elliptical sat
within 5 bpm of the face box's movement rhythm, or of twice or half of it, and 71% of those in
rowing sat on the rhythm itself. The motion gate (§7, Figure 3) answers this by refusing the
capture; nothing corrects the reading.

**MCD-rPPG's ceiling.** v2 reads MCD-rPPG's validation subjects at 6.84 bpm, against 3.08 on DLCN
and 3.13 on UBFC-rPPG, and the first screen's five architectures, trained with the
frequency-matching loss (§6), scored between 10.49 and 20.77 bpm on it. The cause is not known.

**In-vehicle video.** Zero-shot on PhysDrive, v2 scores 27.79 bpm MAE with a bias of +24.82 bpm and
a Pearson r of 0.11: it does not track the reference. Training with PhysDrive lowered that to 19.19
but raised MCD-rPPG from 6.84 to 13.98 and UBFC-rPPG from 3.13 to 22.61 (NB_P3_18), so no version
of the model is usable in a moving vehicle.

**Skin tone, with site.** On VitalVideos-WW, type 6 is almost entirely the one outdoor site, where
79% of recordings were reported against 98-99% indoors. Window MAE at type 6 is 10.45 bpm against
0.47-1.02 at types 1-4, and the gates keep most of that out of the reported values (§7, Figure 2).
Skin tone, site and lighting cannot be separated in this set, so a claim about skin tone needs an
independent one.

**Two estimators wrong together.** On UBFC-Phys at rest, in 256 of 3474 windows (7.4%, in 22
recordings) PhysNet and POS agree within 5 bpm while both miss the wrist reference by more than 20.
A review (NB_P3_26) found the reference sound in the five worst recordings and no reference file
swapped. Three recordings carry a timing offset of about 4.6 s (for s1, shifting removes most of
the error, a median 16.7 to 2.0 bpm), and in four both camera methods fail, a median 18 to 36 bpm
off, for a reason not identified. The cross-check cannot flag a failure it shares, so its agreement
is not corroboration.

### Traps that produced plausible numbers

**A frame rate taken from the file.** Three of the MCD-rPPG subset's 12 videos declare 24 fps while
the reference clock puts their frames at 29.5-29.8 fps, and their timestamps repeat the declared
rate, so no check of the timestamps can see it. Read at the declared rates, four recordings of
those subjects all came out `ok`, a mean 16.0 bpm off with a Pearson r of 0.11; read at the clock's
rates, 0.38 bpm. Spectral confidence cannot detect a wrong time base, which is why the acquisition
rate is a hard gate and every rate is taken from the frames' timestamps or a reference clock.

**A reference parsed as written.** ECG-Fitness's device heart rate is a signed byte, so rates above
127 bpm are stored as negative numbers: per-session medians reach 153 bpm only after unwrapping.
Its reference clock starts 8.8 to 1367.3 s before the video (median 18.7 s), so assuming the two
begin together pairs frames with the wrong beats; one session's reference holds an unparsable row
and was set aside (NB_P3_28).

**An alias computed wrongly.** The first phase dropped ECG-Fitness's halogen sessions because the
lamps' flicker was thought to alias into the heart-rate band. A 50 Hz supply makes a lamp ripple at
100 Hz, which at the measured frame rates aliases to 9.95-12.63 Hz, far above the 0.66-3.0 Hz
cardiac band, and a probe found at most 0.0092 of the power in that band, against 0.21-0.29 for a
synthetic ripple planted as a positive control. The dropped sessions were the best lit, brighter in
6 of 6 matched pairs (NB_P3_28).

**A lag chosen by its largest correlation.** Checking POS against VitalVideos-WW's labels, the
store first took the lag with the largest |r|. With the video about 0.1 s behind the label, the
opposite-sign peak half a beat later scores nearly as high; it won in 30 of 300 recordings, which
then looked like polarity failures (NB_P3_27). Searching only for the known sign corrected them.

**A split recomputed from an index.** Re-deriving a split by shuffling whatever a later run had
indexed put most of the regression set's subjects into training (§4, §6). Splits are now frozen as
files before training.

**A numeric format chosen for speed.** Trained in bfloat16, R0 read 6.54 bpm scored in float32,
where the same seed trained in float16 read 5.61 (NB_P3_30, NB_P3_31). Scoring in bfloat16 lowered
the figure by 0.09, enough for the reproduction check to pass at +0.95 against a rule of 1.0 (§6).

**An interval over the wrong unit.** An interval that resampled subjects with the models fixed
called one training recipe better than another, but it also separated seeds of the same recipe;
resampling the runs as well removed the apparent effect (§6).

**A difference of two medians.** NB_P3_35 put the cost of the app's 8-bit crop in beat timing on
MR-NIRP Indoor as a difference of medians, 41.6 against 27.5 ms. Both were one recording's figures,
read at an alignment that ties across several grid steps (NB_P3_36). Per-recording differences and
counts are quoted instead; SDNN and RMSSD are built from intervals, so the offset does not reach
them.

## 11. Limitations and open questions

The evidence is narrower than the app's reach. Every held-out heart-rate result is lossless lab
video read through the app's own code. The only live captures with a committed record are the
author's paced breathing captures, which are device testing; no committed device test of heart rate
exists, and one operator tested the live page.

Every held-out set is of people at rest, so elevated heart rate is untested: VitalVideos-WW's
references stay below 120 bpm, with 13 of 296 above 100, and the app reports none of the
ECG-Fitness recordings above 120 bpm, most of them exercise. What evidence exists points one way:
UBFC-rPPG's regression set, at 90-123 bpm, reads low on average (−0.78 bpm), with its largest error
on its fastest subject. Skin tone is characterised only within a site confound. Speech raises
UBFC-Phys's window MAE from 6.97 to 22.26 bpm, and motion, poor light and backlighting degrade the
signal; the face box is frozen for the capture, so a subject who moves leaves the crop. For the
breathing reading, children, lying down and talking were not tested.

The acquisition-rate gates are where they were set. v2 held its accuracy down to 24 fps in
NB_P3_38, below the 27 fps flag, while at 22 and 20 fps, not yet refused, a few recordings were
read confidently low. Neither threshold was moved: moving one needs its own rule, new regression
baselines and phone captures.

Open questions, each needing data the project does not hold:

- an independent webcam test with a breathing reference, the condition for turning the breathing
  reading on by default;
- a set with elevated heart rates and a concurrent reference;
- skin tone on a set where it is not confounded with site and lighting;
- why MCD-rPPG reads worse than the other corpora, and why UBFC-Phys at rest reads high, the
  opposite direction to the under-read at high rates;
- whether a training objective aimed at beat timing recovers pulse-rate variability.

## 12. Reproducibility

The repository holds what is needed to check every result, short of the datasets.

- **Figures.** Every figure in this report, the README and the model card is held by a test to the
  committed file it comes from, or exempted with its reason (§6). The two charts are drawn by a
  script from committed summaries, each carrying a digest of the values it shows, which a test
  recomputes.
- **Runs.** Each evaluation writes a JSON summary with the commit it ran at, the weights' hash and
  its settings. The notebooks are committed with their outputs, the splits are frozen as files
  (`Data/phase3_split.csv`, `Data/vitalvideos_split.csv`), and Appendix A grades, for each rule,
  what the history shows about when it was fixed.
- **History.** On 2026-11-10 the repository's history was rewritten to remove material that
  should not have been published. Every older commit hash changed, and `docs/commit_map.tsv` maps
  old to new. Each rewritten commit keeps its place, its dates and its files, minus the removed
  material; a few commit messages and the spelling of the author's name were corrected at the
  same time.
- **Environment.** The runtime requirements are pinned, with the workstation's full environment as
  a lock file. `scripts/fetch_assets.py` fetches the face model and v2's weights from pinned
  sources and checks each by SHA-256, and `python -m app.live_vitals demo` runs the whole path on a
  synthetic face, with no dataset or camera.
- **Tests.** Continuous integration runs the suite on every push, on a clean runner without a GPU,
  fetching the face model by its hash; the end-to-end tests that need model weights are skipped
  there.
- **Data.** No dataset is distributed. The checks read each one from a data root outside the
  repository, and `docs/data_sources.md` says where each comes from and on what terms.

## Statements

**Scope.** A research project. The app is not a medical device, is not diagnostic and is not
clinically validated; no reading it gives should inform a decision about health.

**Data availability.** The datasets are available from their providers under their own terms,
listed in Table 1 and `docs/data_sources.md`. The repository commits only artifacts derived from
them (processing logs, the frozen splits and aggregate summaries, as `docs/data_sources.md` lists)
and no frame or face from any dataset.

**Code availability.** The code, the notebooks with their outputs, the summaries and this report
are in the repository; the version line above names the tag of the code the report describes.

**Funding and competing interests.** None: the project had no funding, and the author has no
competing interests.

**Ethics.** The work uses public datasets under their providers' consent and terms. The only new
recordings are the author's own captures, used for device testing and not stored.

## References

[1] K. Egorov, S. Botman, P. Blinov, G. Zubkova, A. Ivaschenko, A. Kolsanov, A. Savchenko. "Gaze
into the Heart: A Multi-View Video Dataset for rPPG and Health Biomarkers Estimation." *Proceedings
of the 33rd ACM International Conference on Multimedia (ACM MM)*, 2025. arXiv:2508.17924

[2] Z. Li, K. Wang, H. Xiao, X. Liu, F. Zhou, J. Jiang, T. Liu. "Exploring Remote Physiological
Signal Measurement under Dynamic Lighting Conditions at Night: Dataset, Experiment, and Analysis."
arXiv:2507.04306, 2025.
Kaggle release: Zhipeng Li. "rPPG-DLCN." Kaggle, 2025. DOI: 10.34740/KAGGLE/DSV/11970644
https://www.kaggle.com/datasets/dalaoplan/rppg-dlcn

[3] S. Bobbia, R. Macwan, Y. Benezeth, A. Mansouri, J. Dubois. "Unsupervised skin tissue
segmentation for remote photoplethysmography." *Pattern Recognition Letters*, 124:82-90, 2019.
doi:10.1016/j.patrec.2017.10.017

[4] P.-J. Toye. "VitalVideos-Worldwide: A large and diverse rPPG dataset with rich ground truths."
*Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV) Workshops*, 2025,
pp. 557-562.

[5] R. Meziati Sabour, Y. Benezeth, P. De Oliveira, J. Chappe, F. Yang. "UBFC-Phys: A Multimodal
Database For Psychophysiological Studies Of Social Stress." *IEEE Transactions on Affective
Computing*, 14(1):622-636, 2021. doi:10.1109/TAFFC.2021.3056960
Dataset record: Y. Benezeth, R. Meziati Sabour, P. De Oliveira, J. Chappe, F. Yang (2021).
*UBFC-Phys: A Multimodal Dataset For Psychophysiological Studies Of Social Stress.* dataUBFC.
doi:10.25666/dataubfc-2022-05-05

[6] R. Spetlik, V. Franc, J. Cech, J. Matas. "Visual Heart Rate Estimation with Convolutional
Neural Network." *Proceedings of the British Machine Vision Conference (BMVC)*, Newcastle, UK,
2018.

[7] J. Wang, X. Yang, Q. Hu, J. Tang, C. Liu, D. He, Y. Wang, Y. Chen, K. Wu. "PhysDrive: A
Multimodal Remote Physiological Measurement Dataset for In-vehicle Driver Monitoring." *NeurIPS*,
2025. arXiv:2507.19172

[8] A. Pai, A. Veeraraghavan, A. Sabharwal. "HRVCam: robust camera-based measurement of heart rate
variability." *Journal of Biomedical Optics*, 26(2):022707, 2021. doi:10.1117/1.JBO.26.2.022707

[9] E. M. Nowara, T. K. Marks, H. Mansour, A. Veeraraghavan. "SparsePPG: Towards Driver Monitoring
Using Camera-Based Vital Signs Estimation in Near-Infrared." *Proceedings of the IEEE Conference on
Computer Vision and Pattern Recognition Workshops (CVPRW)*, 2018, pp. 1272-1281.

[10] W. Verkruysse, L. O. Svaasand, J. S. Nelson. "Remote plethysmographic imaging using ambient
light." *Optics Express*, 16(26):21434-21445, 2008.

[11] G. de Haan, V. Jeanne. "Robust pulse rate from chrominance-based rPPG." *IEEE Transactions on
Biomedical Engineering*, 60(10):2878-2886, 2013.

[12] W. Wang, A. C. den Brinker, S. Stuijk, G. de Haan. "Algorithmic principles of remote PPG."
*IEEE Transactions on Biomedical Engineering*, 64(7):1479-1491, 2017.

[13] Z. Yu, X. Li, G. Zhao. "Remote Photoplethysmograph Signal Measurement from Facial Videos Using
Spatio-Temporal Networks." *Proceedings of the British Machine Vision Conference (BMVC)*, 2019.

[14] U.S. Food and Drug Administration. 510(k) summary K243966: FaceHeart Vitals Software
Development Kit (FH vitals SDK-RR), FaceHeart Corp., 2025.
https://www.accessdata.fda.gov/cdrh_docs/pdf24/K243966.pdf

[15] U.S. Food and Drug Administration. 510(k) summary K254169: SmartSpectra Vital Signs Monitor
1.0, Presage Technologies, 2026. https://www.accessdata.fda.gov/cdrh_docs/pdf25/K254169.pdf

[16] U.S. Food and Drug Administration. 510(k) summary K211906: Oxehealth Vital Signs, Oxehealth
Limited, 2021. https://www.accessdata.fda.gov/cdrh_docs/pdf21/K211906.pdf

[17] Z. Yu, Y. Shen, J. Shi, H. Zhao, P. Torr, G. Zhao. "PhysFormer: Facial Video-based
Physiological Measurement with Temporal Difference Transformer." *Proceedings of the IEEE/CVF
Conference on Computer Vision and Pattern Recognition (CVPR)*, 2022.

[18] B. Zou, Z. Guo, X. Hu, H. Ma. "RhythmMamba: Fast remote physiological measurement with
arbitrary length videos." arXiv:2404.06483, 2024.

[19] B. Zou, Z. Guo, J. Chen, J. Zhuo, W. Huang, H. Ma. "RhythmFormer: Extracting patterned rPPG
signals based on periodic sparse attention." *Pattern Recognition*, 164:111511, 2025.

[20] B. Zhao, D. Guo, J. Cao, Y. Xu, B. Zou, T. Tan, Y. Sun, Z. Yu. "Phase-Net: Physics-grounded
harmonic attention system for efficient remote photoplethysmography measurement." *Proceedings of
the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2026, pp. 21198-21207.

[21] X. Liu, G. Narayanswamy, A. Paruchuri, X. Zhang, J. Tang, Y. Zhang, Y. Wang, S. Sengupta, S.
Patel, D. McDuff. "rPPG-Toolbox: Deep Remote PPG Toolbox." arXiv:2210.00716, 2022.

## Appendix A. The rules, and when each was fixed

Each verdict uses the word its rule fixed before the run (§6); this appendix grades how firmly the
repository's history shows that each rule came first. **Committed** is the commit that added the
rule to its notebook. A run is named by the commit its summary records, read through
`docs/commit_map.tsv` for runs from before the history was rewritten (§12), and came after that
commit; where no summary records one, the rule is set against the commit that added the code that
ran it or the results it judged. **Tree** is clean when the run's summary records that no tracked
file differed from that commit. Dates are the commits' own. NB_P3_38's three checks and NB_P3_41's
four parts have a row each.

| Rule | Committed | Run, code or results | Tree | Strength |
| --- | --- | --- | --- | --- |
| NB_P3_29, ECG-Fitness | `cdc5178`, 2026-10-05 | code at `25e8134`, 2026-10-05 | not recorded | committed before the code that ran it |
| NB_P3_32, v3 against v2 | `cf2f378`, 2026-10-15 | run at `cf2f378` | clean | committed before its run |
| NB_P3_37, pulse-rate variability | `d7fc7ee`, 2026-10-30 | stage 2 run at `ca90937` | clean | committed before its run |
| NB_P3_38, below 60 bpm | `399fcd2`, 2026-11-01 | run at `017803b` | clean | committed before its run |
| NB_P3_38, after a browser-grade encode | `399fcd2`, 2026-11-01 | run at `c6af5d2` | clean | committed before its run |
| NB_P3_38, at lower frame rates | `399fcd2`, 2026-11-01 | run at `fb1b2c3` | clean | committed before its run |
| NB_P3_40, breathing rate | `e10605a`, 2026-11-06 | run at `53fb6c4` | clean | committed before its run |
| NB_P3_41, the app's path against the confirming run | `7f08bcf`, 2026-11-08 | results in the same commit | not recorded | agreed before its run, committed with its results |
| NB_P3_41, the frame below the face box | `e01c90e`, 2026-11-09 | results in the same commit | not recorded | agreed before its run, committed with its results |
| NB_P3_41, accuracy by torso size | `e01c90e`, 2026-11-09 | results in the same commit | not recorded | agreed before its run, committed with its results |
| NB_P3_41, the paced captures | `51b2ea0`, 2026-11-09 | results at `462e24f`, 2026-11-09 | not recorded | committed before its results |

NB_P3_29's protocol was committed before the script that runs the benchmark existed, and the
notebook has not changed since. The benchmark's first summary (`067b910`, 2026-10-08) records no
commit. Its three summaries now committed come from a run on 2026-10-22 at `3a7d611`, with three
files changed and not yet committed; those three files were committed with the summaries, in
`c2e6022`.

NB_P3_32's battery ran at the commit that added its rule, with no tracked file changed. NB_P3_41
states that each of its rules was fixed before its section was written; for three of its rows the
history cannot show it, as each rule was committed with its results. R0's and R's rules (NB_P3_30,
NB_P3_31), committed with their results, are not counted here.

`app/live_vitals/tests/test_rules_came_first.py` rebuilds this table from the history and fails
when a row no longer matches it.