# CRVSE Data Sources

This document records the dataset boundary for the QualityPhys / CRVSE project.
It is not a redistribution grant. Each source dataset may have its own license,
citation requirements, access rules, or redistribution limits.

## Summary

The project uses nine rPPG datasets. Four entered in Phase 2 (UBFC-rPPG, UBFC-Phys,
MCD-rPPG, ECG-Fitness) and five in Phase 3 (DLCN, PhysDrive, VitalVideos-Worldwide, and
two Rice University sets used for evaluation only, Rice iPPG and MR-NIRP Indoor). The roles below are the Phase-3 ones; each section under Dataset Roles also records how the dataset was used before.

| Dataset | Project role | Current app interpretation |
| --- | --- | --- |
| UBFC-rPPG | Training corpus; eight subjects of the architecture screen's validation split form the app's regression set, six of them in v2's training split | Clean still/seated evidence; the easiest corpus in the project. |
| MCD-rPPG | Training corpus; a six-subject subset, three of them in v2's training split, is checked through the app | Still/seated evidence at rest and after exercise; the hardest of the training corpora. |
| DLCN | Training corpus for low-light robustness | Night-time lighting evidence. Its licence sets the terms of trained weights. |
| VitalVideos-Worldwide | Training corpus of the v3 candidate (the 240 training subjects of a frozen 240/60 split); v2, the default, is evaluated on it zero-shot | Still/seated evidence across Fitzpatrick skin types, confounded with recording site. |
| UBFC-Phys | Held-out cross-dataset evaluation; never trained on | Still/seated evidence at rest and under speech and arithmetic stress tasks. |
| PhysDrive | Zero-shot in-vehicle benchmark | Outside the app's scope; documents a failure mode. |
| ECG-Fitness | Refusal benchmark only; never trained on | Tests whether the app declines or flags exercise captures. Not part of the still/seated support claim. |
| Rice iPPG (HRVCam) | Evaluation only; never trained on. Held-out heart rate, and the discovery set for pulse-rate variability | One fixed laboratory camera. The app's framing gate refuses all 70 recordings, so every figure is a forced reading of the method, not something the app reports. |
| MR-NIRP Indoor | Evaluation only; never trained on. A second recording session, mostly on the Rice camera | Still and mildly moving heads on the same laboratory rig. The framing gate refuses 13 of 15 recordings. |

## Required Citations

Each dataset below requires attribution under its own terms. Any publication,
report, presentation, or public artifact derived from this project must cite the
datasets it used. Citation requirements are independent of redistribution
limits: even where a dataset permits derived work, the citations below remain
required.

### UBFC-rPPG

> S. Bobbia, R. Macwan, Y. Benezeth, A. Mansouri, J. Dubois.
> "Unsupervised skin tissue segmentation for remote photoplethysmography."
> *Pattern Recognition Letters*, 124:82-90, 2019.
> doi:10.1016/j.patrec.2017.10.017

Note on the year: the DOI string contains `2017` because the article was
accepted in 2017, but the volume and page numbers are 2019. Cite 2019.

### UBFC-Phys

Primary publication:

> R. Meziati Sabour, Y. Benezeth, P. De Oliveira, J. Chappe, F. Yang.
> "UBFC-Phys: A Multimodal Database For Psychophysiological Studies Of Social
> Stress." *IEEE Transactions on Affective Computing*, 14(1):622-636, 2021.
> doi:10.1109/TAFFC.2021.3056960

Dataset record (cite alongside the paper, matching the download source):

> Y. Benezeth, R. Meziati Sabour, P. De Oliveira, J. Chappe, F. Yang (2021).
> *UBFC-Phys: A Multimodal Dataset For Psychophysiological Studies Of Social
> Stress.* dataUBFC. doi:10.25666/dataubfc-2022-05-05

The IEEE DataPort distribution carries its own DOI: 10.21227/5da0-7344.

### MCD-rPPG

> K. Egorov, S. Botman, P. Blinov, G. Zubkova, A. Ivaschenko, A. Kolsanov,
> A. Savchenko. "Gaze into the Heart: A Multi-View Video Dataset for rPPG and
> Health Biomarkers Estimation." *Proceedings of the 33rd ACM International
> Conference on Multimedia (ACM MM)*, 2025. arXiv:2508.17924

Affiliations: Sber AI Lab (Moscow), Samara State Medical University, ISP RAS
Research Center for Trusted Artificial Intelligence.

Licence on the Hugging Face release: **CC BY 4.0**.

Distribution: https://huggingface.co/datasets/kyegorov/mcd_rppg
Reference code: https://github.com/ksyegorov/mcd_rppg

### ECG-Fitness

> R. Spetlik, V. Franc, J. Cech, J. Matas.
> "Visual Heart Rate Estimation with Convolutional Neural Network."
> *Proceedings of the British Machine Vision Conference (BMVC)*,
> Newcastle, UK, 2018.

Author order follows the citation requested on the dataset distribution page at
the Center for Machine Perception, Czech Technical University in Prague. Other
orderings appear in third-party reference lists; use the order above.

### DLCN

> Z. Li, K. Wang, H. Xiao, X. Liu, F. Zhou, J. Jiang, T. Liu.
> "Exploring Remote Physiological Signal Measurement under Dynamic Lighting
> Conditions at Night: Dataset, Experiment, and Analysis." arXiv:2507.04306, 2025.

DLCN (Dynamic Lighting Conditions at Night): 98 participants, 784 videos, four
nighttime lighting scenarios, resting and post-exercise states.

This project used the **preprocessed Kaggle release**, not the raw data, so that
release must be cited alongside the paper:

> Zhipeng Li. "rPPG-DLCN." Kaggle, 2025. DOI: 10.34740/KAGGLE/DSV/11970644
> https://www.kaggle.com/datasets/dalaoplan/rppg-dlcn

Licence on the Kaggle release: **CC BY-NC-SA 4.0**.

Distribution and reference code: https://github.com/dalaoplan/Happp-rPPG-Toolkit

### PhysDrive

> J. Wang, X. Yang, Q. Hu, J. Tang, C. Liu, D. He, Y. Wang, Y. Chen, K. Wu.
> "PhysDrive: A Multimodal Remote Physiological Measurement Dataset for
> In-vehicle Driver Monitoring." *NeurIPS*, 2025. arXiv:2507.19172

48 drivers with synchronised RGB, near-infrared and mmWave radar, and six ground
truths (ECG, BVP, respiration, HR, RR, SpO2) under naturalistic driving.

### VitalVideos-Worldwide

> P.-J. Toye. "VitalVideos-Worldwide: A large and diverse rPPG dataset with rich
> ground truths." *Proceedings of the IEEE/CVF International Conference on
> Computer Vision (ICCV) Workshops*, 2025, pp. 557-562.

7000 participants across Western Europe, South Asia and West Africa, with PPG,
respiration, 3-lead ECG, HR, SpO2 and blood pressure ground truths. Not publicly
downloadable: identifiable faces place it under privacy regulation, and access is
granted per request under separate academic and commercial licences. A related
earlier release, VitalVideos-Europe (arXiv:2306.11891), is a distinct dataset.

Distribution: https://vitalvideos.org/

### Rice iPPG (HRVCam)

> A. Pai, A. Veeraraghavan, A. Sabharwal. "HRVCam: robust camera-based measurement
> of heart rate variability." *Journal of Biomedical Optics*, 26(2):022707, 2021.
> doi:10.1117/1.JBO.26.2.022707

This is the citation the dataset's README requires for any use. The same README asks
that participant 12's images never be used for illustration, in papers or
presentations; this project shows no frame of any participant.

Distributed by Rice University as the "Imaging Photoplethysmography Dataset": 14
subjects, five two-minute activities each, with a CMS 50D+ finger pulse oximeter as the
reference.

### MR-NIRP Indoor

> E. M. Nowara, T. K. Marks, H. Mansour, A. Veeraraghavan. "SparsePPG: Towards
> Driver Monitoring Using Camera-Based Vital Signs Estimation in Near-Infrared."
> *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition
> Workshops (CVPRW)*, 2018, pp. 1272-1281.

The MERL-Rice Near-Infrared Pulse (MR-NIRP) Indoor dataset's README asks for this
citation. It also asks that any comparison with SparsePPG use the table of results in
the README, which covers the eight released subjects, rather than the paper's figures,
which used an earlier twelve-subject version. This project makes no such comparison.

Paper: https://openaccess.thecvf.com/content_cvpr_2018_workshops/w27/html/Nowara_SparsePPG_Towards_Driver_CVPR_2018_paper.html

## Dataset Roles

### UBFC-rPPG

UBFC-rPPG was used as a controlled webcam-style rPPG dataset. It is one of the
cleanest datasets in the project and was useful for early preprocessing,
ensemble rPPG construction, and model evaluation.

Citation required: Bobbia et al., *Pattern Recognition Letters*, 2019
(see Required Citations).

Project artifacts include:

- `Data/processing_log_ubfc_rppg.csv`
- `Data/processing_log_ubfc_rppg_ensemble.csv`
- UBFC-rPPG rows in the live-compatible manifest and baseline summaries

In Phase 3 it is a training corpus. Eight subjects of the architecture screen's
validation split form the app's regression set (`check_ubfc_regression`); six of them
are in v2's training split, so the set catches drift rather than measuring held-out
accuracy.

### UBFC-Phys

UBFC-Phys was used to test behavior on a more difficult facial-video dataset
with physiological reference signals. It remained app-relevant, but performance
was weaker than on UBFC-rPPG.

Reference signals are contact BVP and electrodermal activity recorded with an
Empatica E4 wristband across a three-stage protocol (rest, speech, arithmetic).

Citation required: Meziati Sabour et al., *IEEE Transactions on Affective
Computing*, 2021 (see Required Citations).

Project artifacts include:

- `Data/processing_log_ubfc_phys.csv`
- `Data/processing_log_ubfc_phys_ensemble.csv`
- UBFC-Phys rows in the live-compatible manifest and baseline summaries

In Phase 3 it is the held-out cross-dataset evaluation: never used in training, stored
with `role='heldout'`, and evaluated over all 168 recordings (56 subjects, three tasks)
by `check_ubfc_phys`. It is recorded at 35.1 fps, which the app does not decimate, so
each analysis window spans less time than in training; every UBFC-Phys figure carries
that confound. Phase-3 artifacts: `Data/processing_log_ubfc_phys_phase3.csv` and
`Data/ubfc_phys_eval/`.

### MCD-rPPG

MCD-rPPG was used for a larger and more varied rPPG corpus. The project includes
single-camera, frontal-camera ensemble, and multicamera preprocessing work.

The dataset provides 3600 recordings from 600 subjects, captured from three
camera sources in resting and post-exercise states, with a 100 Hz reference PPG
signal and 13 additional biomarkers. Respiratory rate is provided as a scalar
clinical measurement per recording, not as a continuous respiratory waveform.

Citation required: Egorov et al., ACM Multimedia, 2025
(see Required Citations).

Project artifacts include:

- `Data/processing_log_mcd_rppg.csv`
- `Data/processing_log_mcd_rppg_ensemble.csv`
- `Data/processing_log_mcd_rppg_multicam.csv`
- MCD-rPPG rows in the live-compatible manifest and baseline summaries

In Phase 3 it is a training corpus. A six-subject subset, three of them in v2's training
split, is checked through the app by `check_mcd_subset` (`Data/mcd_subset_eval/`).
Phase-3 artifact: `Data/processing_log_mcd_phase3.csv`.

### ECG-Fitness

In Phase 2, ECG-Fitness was used to stress-test exercise, high-motion, and high-HR
behavior, and it exposed limitations of both learned and spectral approaches. NB_P2_13
excluded it from app-relevant selection because the intended demo scope is
still/seated webcam rPPG.

In Phase 3 it is an evaluation-only refusal benchmark (NB_P3_28 exploration, NB_P3_29
store). It cannot be a training corpus: its PPG columns are constant in every usable
recording, so there is no pulse waveform to train on, and the heart-rate reference is
derived from the ECG instead. The question it answers is whether the app declines or
flags exercise captures rather than reporting a confident wrong value. It tests the
refusal gates; it does not extend the app's claim beyond still/seated use.

The benchmark holds the 100 usable sessions (17 subjects, six sessions each; one
session has no video and one a truncated reference), from the closer of the two
cameras. In the dataset authors' description, the subjects speak, row, ride a
stationary bike and use an elliptical trainer, with speaking and rowing each recorded
with and without a 400 W halogen lamp (as quoted in a 2025 *Scientific Reports* study
that used the dataset, doi:10.1038/s41598-025-06031-8). The store is kept apart from
the training stores and carries no training label, so no training loader can pick it
up.

Access route: obtained by signed request form submitted to the Center for
Machine Perception, Czech Technical University in Prague, following the dataset's
stated access procedure. Redistribution is not permitted, and that covers the derived
benchmark store: it is never uploaded, to Kaggle or anywhere else.

Citation required: Spetlik et al., *BMVC*, 2018 (see Required Citations).

Project artifacts include:

- `Data/processing_log_ecg_fitness_phase3.csv` (Phase-3 benchmark store)
- `Data/processing_log_ecg_fitness.csv`
- `Data/processing_log_ecg_fitness_ensemble.csv`
- ECG-Fitness evidence in earlier ensemble and live-compatible experiments

### DLCN

DLCN entered in Phase 3 as a training corpus for low-light robustness, through the
preprocessed Kaggle release (see Required Citations); the Phase-3 store holds 780
recordings. Its CC BY-NC-SA 4.0 licence is the most restrictive of the training
inputs, so it sets the terms of the trained weights (see Trained model weights).

Project artifact: `Data/processing_log_dlcn_phase3.csv`.

### PhysDrive

PhysDrive entered in Phase 3 as a zero-shot in-vehicle benchmark (283 recordings in
the Phase-3 store). The model does not track heart rate there zero-shot, and training
on it repaired that corpus at the expense of the others, so it stays out of training.
It documents a condition the app does not support.

### VitalVideos-Worldwide

VitalVideos-Worldwide entered in Phase 3 as a training corpus, with a subject-wise
split frozen before any video was processed: 240 subjects for training and 60 held out
(`Data/vitalvideos_split.csv`). Its 240 training subjects trained the v3 candidate
(NB_P3_31), not the shipped v2, and all 300 recordings have been evaluated zero-shot with
v2 (`check_vitalvideos`). It is the project's first data with Fitzpatrick skin type,
which is confounded with recording site, and it carries respiration-belt and ECG
references recorded with the video; the belt is the respiratory-rate reference of
NB_P3_39 (the 240) and NB_P3_40 (the 60).
Project artifacts include:

- `Data/processing_log_vitalvideos_phase3.csv`
- `Data/vitalvideos_split.csv`
- `Data/vitalvideos_eval/summary_*.json`; the per-recording evaluation tables carry
  participant age, sex and skin type and are not committed
- `Data/rr_eval/summary_*.json` (respiratory rate, NB_P3_39 and NB_P3_40); the
  per-recording tables stay local for the same reason
  
### Rice iPPG (HRVCam)

Rice iPPG entered in Phase 3 as an evaluation-only set (NB_P3_33 exploration, NB_P3_34
store), acquired for the project's heart-rate variability work. Its 70 recordings are 14
subjects in five two-minute activities: stationary with normal breathing, reading a web
page, watching a video, talking, and deep breathing paced at about 5.5 breaths per
minute. One camera recorded all of them, a Blackfly BFLY-U3-23S6C under white LED flood
lights. The reference is a finger pulse oximeter sampled at 60 Hz, so what can be
measured against it is pulse-rate variability, not ECG-based heart-rate variability. It
carries heart rate in all 70 recordings and variability in 58.

It is evaluated for heart rate (`check_rice_ippg`) and pulse-rate variability
(`check_rice_hrv`). The faces fill 60-95% of the frame height, so the app's framing gate
refuses all 70 recordings: every figure is a forced reading of the method, not something
the app reports. Its variability results are the project's discovery set and stay
exploratory until an independent set confirms them. The store carries no training
label, so no training loader can pick it up.

Access route: downloaded from the Rice research group's distribution link. No licence
text accompanies it beyond the citation and the participant-12 request, so it is treated
as not redistributable.

Citation required: Pai et al., *Journal of Biomedical Optics*, 2021 (see Required
Citations).

Project artifacts include:

- `Data/processing_log_rice_ippg_phase3.csv`
- `Data/rice_ippg_eval/summary_*.json` and `Data/rice_hrv_eval/summary_*.json`; the
  per-recording tables are not committed

### MR-NIRP Indoor

MR-NIRP Indoor entered in Phase 3 as an evaluation-only set (NB_P3_35 exploration,
NB_P3_36 store). It holds 15 recordings of 8 subjects with a finger pulse oximeter of
the same model as Rice's: for each subject a still recording of three to four minutes
and one of about a minute with head motion, except one subject with no motion
recording. Its near-infrared frames were not kept. Seven of the subjects were recorded
on the same Blackfly camera unit as Rice iPPG, through the same recorder, so for them it
is a second recording session rather than a second camera; subject 6 was recorded on a
Point Grey Flea3.

Its role is a descriptive replication of the Rice results: seven still recordings are
long enough to carry variability. The faces fill 57-79% of the frame height, so the
framing gate refuses 13 of the 15 recordings and warns on the other two, and every
figure is a forced reading. Heart rate read by POS lies within 1.7 bpm of the reference
in all 15 recordings. The store keeps the app's 8-bit crop and, beside it, the
full-depth colour trace of the same region, and it carries no training label.

Access route: downloaded from the Rice research group's distribution link. No licence
text accompanies it beyond the citation, so it is treated
as not redistributable.

Citation required: Nowara et al., *CVPR Workshops*, 2018 (see Required Citations).

Project artifact: `Data/processing_log_mrnirp_indoor_phase3.csv`.


## Derived Artifacts

`Data/` commits these derived files:

- per-dataset processing logs, Phase 2 and Phase 3
- the frozen splits, `phase3_split.csv` and `vitalvideos_split.csv`
- each evaluation script's summaries, `Data/*/summary_*.json`: aggregates, each with the
  command, commit and weights that produced it
- `label_lag/label_lag_recordings.csv`, the per-recording label lags `check_label_lag`
  measured

Not committed: the other per-recording and per-window tables the evaluation scripts
write beside their summaries, the HDF5 stores, the checkpoints, and the Phase-2
ensemble outputs, audit tables, fine-tuning manifest and frozen baseline predictions.

Of per-participant attributes, the committed files hold only MCD-rPPG's age, sex and
BMI, in its processing logs, published with that dataset under CC BY 4.0. UBFC-Phys's
gender column has been removed from its two processing logs; earlier commits still
hold it.

These artifacts are useful for reproducibility and review, but they should not
be interpreted as raw dataset redistribution.

## Face And ROI Extraction

The preprocessing notebooks and live app use MediaPipe Face Landmarker or
MediaPipe face/landmark tooling for face localization and facial ROI extraction.
The live app reads a Face Landmarker task asset from the path below;
`python -m app.live_vitals.scripts.fetch_assets` fetches it from Google's versioned link and
checks its SHA-256. The frozen Phase-2 app keeps its own copy under
`app/live_hr_demo/models/mediapipe/`.

```text
Data/Phase3/face_landmarker.task
```

That asset is a third-party model file and is not covered by the project
Apache-2.0 license unless its own license allows it.

## Licensing Boundary

The repository Apache-2.0 license is intended for code and documentation owned
by this project.

It does not automatically license:

- raw UBFC-rPPG data
- raw UBFC-Phys data
- raw MCD-rPPG data
- raw ECG-Fitness data
- raw DLCN data
- raw PhysDrive data
- raw VitalVideos data
- raw Rice iPPG data
- raw MR-NIRP Indoor data 
- HDF5 corpora derived from restricted datasets
- pretrained checkpoints from third parties
- MediaPipe model assets
- downloaded models, notebooks, or data from other projects

Before publishing, sharing, or packaging any data artifact, check the original
dataset terms and only include files that are allowed to be redistributed.

Access conditions differ across the datasets. UBFC-rPPG, UBFC-Phys, and
ECG-Fitness were obtained under their respective request or registration
procedures and are not redistributable. MCD-rPPG is the most permissively
licensed source in the project; confirm the current terms on its distribution
page before relying on that status for any derived release.

DLCN, PhysDrive and VitalVideos entered the project during Phase 3. VitalVideos is
the most restricted: it is licensed per request, separately for academic and
commercial use, and its academic terms must stay walled off from any commercial
version of this project. The same caution applies to PhysDrive. Confirm current
terms with each provider before any release.

Rice iPPG and MR-NIRP Indoor came from Rice University. Neither states a licence beyond
its request for citation, and Rice iPPG adds that participant 12's images must not be
used for illustration. 

DLCN was obtained from its open-access Kaggle release rather than by the email
request its repository describes for raw data, so no separate release agreement was
signed. The Kaggle release is **CC BY-NC-SA 4.0**, which agrees with the repository's
own custom licence on every operative point: attribution, non-commercial use only,
and derivatives carrying the same terms.

### Trained model weights

Model weights are a distinct artifact from both the code and the data, and the
Apache-2.0 licence on this repository does not reach them.

Weights trained on this corpus inherit the **most restrictive input**. For the Phase-3
`hr_physnet_v2` checkpoint that is DLCN: MCD-rPPG is permissive and UBFC-rPPG carries
no licence document at all, so DLCN's CC BY-NC-SA 4.0 sets the floor. **Published
weights therefore go out under CC BY-NC-SA 4.0** — non-commercial, attributed, and
share-alike — with all three source datasets cited.

The v3 candidate, `hr_physnet_v3`, adds VitalVideos-Worldwide, licensed to this project
for non-commercial academic use only. Its weights go out on the same terms, with all
four datasets cited.

Whether trained weights are legally "Adapted Material" under CC 4.0 is unsettled, and
depends on whether model training is an act requiring permission in a given
jurisdiction. Licensing the weights NC-SA voluntarily removes the need to answer that
question: the terms are satisfied either way. This is a deliberate choice, not a
concession, and it is why the weights carry different terms from the code.

Two source conditions are met by construction rather than by promise. The network is
768,577 parameters producing a one-dimensional waveform: it cannot reconstruct a face,
and it cannot be used to identify or re-identify a participant. No frame, crop or
subject image is contained in or recoverable from a checkpoint.

A model trained on v2's corpora without DLCN would carry no non-commercial term, since
MCD-rPPG and UBFC-rPPG impose none. That is the route to a permissively licensed release
if one is ever needed; it costs the low-light robustness DLCN contributes.

## Current App Data Claim

The current live demo should be described as:

```text
still/seated webcam rPPG research demo
```

It should not be described as:

```text
exercise monitor
high-motion monitor
high-HR robust monitor
medical or diagnostic device
validated clinical measurement system
```

The ECG-Fitness benchmark does not change this. It measures whether the app refuses
or flags exercise captures; a good result there supports the refusal behavior, not
an exercise claim.

Nor do the Rice iPPG and MR-NIRP Indoor evaluations. The app's framing gate refuses
nearly all of their recordings, so their figures describe the method under forced
readings, not what the app reports.