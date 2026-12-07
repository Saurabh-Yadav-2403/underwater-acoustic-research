# Full-data acoustic research reanalysis

**Status: the full experiment set is complete and an ICACCP 2027 candidate manuscript is prepared. The paper is not ready to upload until the 2027 template is confirmed, references and author details are checked, and the document is rendered and inspected.** The author accepts responsibility for authorized use and attribution of the Kaggle copy; Kaggle metadata lists its license as Unknown. The internal split is recording-disjoint rather than vessel-disjoint.

## Dataset integrity and scope

The uploaded archive `archive (1).zip` contains 611 entries: 609 WAV recordings and two metadata files. Full ZIP CRC validation passed. Extraction verified all 611 entries and 21,721,010,799 uncompressed bytes with zero failures. The archive filename and sizes match the Kaggle API manifest for `deku14all1/deepship` version 1. The 63 WAVs in the earlier local folder are byte-identical to 63 files in this archive, so they are a subset rather than extra observations.

The audio audit found 609 recordings totalling 47.22 hours: Cargo 109, Passenger 191, Tanker 240, Tug 69. Audio is mono, 32 kHz; 605 WAVs are FLOAT and four are PCM_24. Kaggle metadata lists the license as **Unknown**. The author has instructed that the copy be treated as licensed and accepts responsibility for authorized use and attribution; preserve the supporting authorization record with the research files.

Cargo and Passenger date/time keys map to their metadata rows, but vessel-name metadata is incomplete and strings can be truncated. Tanker and Tug lack vessel metadata. The four-class internal evaluation therefore groups by recording file, not vessel identity. The UniqueShip folds supply the vessel-disjoint external test protocol.

## Full DeepShip five-fold evaluation

We extracted up to ten evenly spaced, non-overlapping five-second segments per recording (5,295 segments across 609 recordings). Features are 334-value pooled statistics: mean and standard deviation of 39 MFCC/delta/delta-delta coefficients and 128 log-mel bands. Each fold kept all segments from a source WAV together. Hyperparameters were fixed; this is a recording-disjoint cross-validation, not a vessel-disjoint result.

| Model | Recording accuracy, mean ± SD (%) | Recording macro-F1, mean ± SD (%) | Pooled OOF accuracy (%) | Pooled OOF macro-F1 (%) |
|---|---:|---:|---:|---:|
| Random Forest | 69.78 ± 3.26 | 66.35 ± 4.35 | 69.79 | 66.40 |
| Extra Trees | 68.63 ± 4.63 | 64.95 ± 5.07 | 68.64 | 65.00 |
| Scaled RBF-SVM | 73.90 ± 3.24 | 72.30 ± 3.49 | 73.89 | 72.28 |
| Scaled Logistic Regression | 75.54 ± 6.31 | 74.48 ± 6.56 | 75.53 | 74.47 |

The scaled logistic regression is the best classical recording-level result in this fixed evaluation. Results are exploratory because repeated clips from a recording are not independent and vessel identities are not fully available. The author accepts responsibility for authorized use and attribution of the Kaggle copy; its page metadata lists the license as Unknown. The separate segment-level estimates are in the JSON records.

## DeepShip to UniqueShip external test

All 5,295 derived source segments from all 609 DeepShip WAVs were used to train each classical model. No UniqueShip train, validation, or test data were used for fitting or tuning these classical results. The five fixed UniqueShip vessel-grouped test folds contain 6,473 clips in four shared classes.

| Model | Pooled accuracy (%) | Pooled macro-F1 (%) | Fold accuracy, mean ± SD (%) | Fold macro-F1, mean ± SD (%) |
|---|---:|---:|---:|---:|
| Random Forest | 41.88 | 32.97 | 43.34 ± 5.30 | 33.92 ± 3.78 |
| Extra Trees | 41.88 | 33.72 | 43.47 ± 5.89 | 34.75 ± 4.13 |
| Scaled RBF-SVM | 45.22 | 43.37 | 47.02 ± 6.23 | 44.63 ± 5.56 |
| Scaled Logistic Regression | 41.37 | 37.98 | 42.02 ± 3.06 | 38.40 ± 2.64 |

The four-class majority-only reference is 26.46% accuracy and 10.46% macro-F1. The scaled RBF-SVM is the strongest of these classical models, but its 45.22% accuracy and 43.37% macro-F1 still show limited transfer. Its class F1 values are Cargo 24.84%, Passengership 49.05%, Tanker 54.24%, and Tug 45.34%.

## Compact CNN and DANN

The compact log-mel CNN has 163,510 parameters and a 664,469-byte state file. Five-fold recording-disjoint validation selected epochs [10, 11, 8, 6, 6]. Pooled out-of-fold scores were 68.47% recording accuracy and 66.61% recording macro-F1. No edge-device latency or energy measurement was made; parameter count alone does not establish deployment readiness.

For the external evaluation, a source-only model trained on all DeepShip data was compared with a matched source-only training control and DANN. DANN began from the same source model and received eight additional epochs using source labels plus a domain discriminator. For each UniqueShip fold, 12,000 target training audio clips were selected by a fixed random sample from the full fold training metadata without consulting any target labels. The held-out test fold remained untouched until scoring.

| Model | Pooled accuracy (%) | Pooled macro-F1 (%) | Fold accuracy, mean ± SD (%) | Fold macro-F1, mean ± SD (%) |
|---|---:|---:|---:|---:|
| CNN, selected source checkpoint | 40.97 | 39.70 | 41.44 ± 1.92 | 39.97 ± 1.28 |
| CNN, matched source-only updates | 43.58 | 39.98 | 44.25 ± 3.33 | 40.32 ± 1.89 |
| CNN with DANN adaptation | 44.43 | 42.43 | 44.73 ± 2.79 | 41.88 ± 3.12 |

DANN improved pooled macro-F1 by 2.45 points over the matched source-only control, but the fold-wise change was mixed and the gain is not established as statistically reliable. DANN remained below the classical RBF-SVM by 0.79 points in accuracy and 0.94 points in macro-F1. DANN class F1 values were Cargo 27.82%, Passengership 52.09%, Tanker 52.55%, and Tug 37.27%. These results do not support a claim that the proposed neural model is superior or robust.

## Full-data clean-trained noise stress test

A separate five-fold recording-grouped test used one fixed center crop from each of the 609 held-out recordings. Models were trained on clean training-fold segments only. Gaussian white noise was evaluated at 0, 10, and 20 dB; impulse noise replaced 5% of samples. Each condition used three deterministic independent noise draws on the same recordings. The standard deviations below are across those noise draws, not confidence intervals across new recordings.

| Model | Clean accuracy / macro-F1 (%) | Gaussian 0 dB accuracy / macro-F1 (%) | Gaussian 10 dB accuracy / macro-F1 (%) | Gaussian 20 dB accuracy / macro-F1 (%) | 5% impulse accuracy / macro-F1 (%) |
|---|---:|---:|---:|---:|---:|
| Scaled RBF-SVM | 66.34 / 64.78 | 31.25 ± 0.09 / 12.42 ± 0.37 | 17.90 ± 0.57 / 14.41 ± 0.77 | 39.63 ± 1.66 / 36.51 ± 1.49 | 33.17 ± 0.00 / 17.94 ± 0.02 |
| Scaled Logistic Regression | 64.53 / 62.73 | 11.60 ± 0.09 / 5.54 ± 0.16 | 13.36 ± 0.09 / 9.07 ± 0.14 | 25.23 ± 0.99 / 25.34 ± 1.10 | 11.33 ± 0.00 / 5.09 ± 0.00 |
| Random Forest | 65.68 / 60.85 | 12.26 ± 0.09 / 7.34 ± 0.23 | 15.33 ± 0.09 / 12.61 ± 0.18 | 36.45 ± 0.49 / 35.01 ± 0.53 | 13.08 ± 0.25 / 10.92 ± 0.28 |

All three clean-trained models lost substantial accuracy and macro-F1 under synthetic corruption; scores were also non-monotonic across SNR. This is evidence of sensitivity to these perturbations, not evidence of robustness. No noise augmentation was used during training. A robustness claim would require testing a proposed mitigation and additional realistic noise conditions.

## What remains before submission

1. **Confirm ICACCP’s exact 2027 proceedings template and series.** The conference call encourages 10–12 pages using its Springer conference template, but its template link leads to general Springer guidance. ICACCP 2025 was published in Springer’s Lecture Notes in Networks and Systems; the 2027 series is not named in the call. The author accepts responsibility for dataset reuse and attribution; the Kaggle metadata itself says Unknown. Retain evidence supporting the author’s authorization.
2. **Complete an author-led citation and fact check.** Confirm all references with publisher or repository records and compare each reported value, protocol description and class label with the result JSON and experiment code. Add author email/ORCID and any required AI-use or funding disclosures.
3. **Apply the confirmed template and fit the 10–12 page target.** Keep the cross-dataset comparison as the central contribution. DANN is exploratory; the noise test is a clean-trained sensitivity analysis. Do not claim noise robustness, edge readiness, unseen-vessel DeepShip generalization or neural-model superiority.
4. **Render and inspect every page.** Visual rendering could not run because the required bundled LibreOffice renderer is unavailable in this workspace. This remains a submission blocker.
5. **Submit by 20 December 2026.** The conference call says accepted, registered and presented papers will be considered for Springer publication; it does not guarantee publication. See `ICACCP_2027_submission_roadmap.md` for official conference links and remaining actions.

## Reproducibility files

- `full_deepship_cv_results.json` — fold assignments, full OOF metrics, confusion matrices, and class reports.
- `full_deepship_to_uniqueship_results.json` — full-source external baseline folds and pooled classwise results.
- `cnn_dann_results.json` — CNN validation history, source-only and DANN external results.
- `full_deepship_noise_stress_results.json` — clean-trained grouped-CV noise stress test on 609 center crops.
- `experiment_code_and_results.zip` — scripts and result records; raw audio is not included.
- `research_readiness_status.md` — concise current readiness checklist.

Literature already checked: [Soti et al.](https://arxiv.org/abs/2609.29179) and [UniqueShip](https://arxiv.org/abs/2609.13659). Dataset references: [DeepShip repository](https://github.com/irfankamboh/DeepShip), [Kaggle mirror](https://www.kaggle.com/datasets/deku14all1/deepship), and [UniqueShip release](https://uniqueshipdata.org/).
