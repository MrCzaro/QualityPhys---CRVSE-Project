# QualityPhys / CRVSE: Technical Report

*Heart rate from face video and breathing rate from torso motion, with refusal by design:
methods, rules fixed before the runs, verdicts and negative results.*

Cezary Tubacki · independent research project · GitHub [`MrCzaro`](https://github.com/MrCzaro)

**Draft.** Version 1 will give its date, the tag of the code it describes and a line to cite it
by. Licence: Apache-2.0, like the rest of the repository's documentation (`LICENSE`). A research
project: not a medical device, not diagnostic and not clinically validated.

## Abstract

*Not yet written.*

## 1. Introduction

*Not yet written.*

## 2. Verdicts at a glance

*Not yet written.*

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
redistributed here: the repository holds only aggregates of the project's results on them, and
the per-recording tables, which carry participants' age, sex or skin type, stay local. What a
figure can mean depends on how its set was used, so every result in this report names its set
and that set's role. A set a model trained on checks the pipeline, not held-out accuracy.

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
recording site: Fitzpatrick type 6 comes almost entirely from the one outdoor site, so a
skin-tone result there is also a site and lighting result (§7). And the split the shipped model
trained under was recovered after the fact, by replaying its shuffle from the committed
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
and rejected, so they are kept apart. Agreement between them corroborates a reading but does not
prove it: two estimators can agree and both miss (§10).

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

*Not yet written.*

## 7. Heart rate

*Not yet written.*

## 8. Pulse-rate variability

*Not yet written.*

## 9. Respiratory rate

*Not yet written.*

## 10. Failure analyses and traps

*Not yet written.*

## 11. Limitations and open questions

*Not yet written.*

## 12. Reproducibility

*Not yet written.*

## Statements

*Not yet written.*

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

## Appendix A. The rules, and when each was fixed

*Not yet written.*