# Underwater Acoustic Vessel Classification

Research materials for an evaluation of vessel classification from underwater acoustic recordings, including internal DeepShip experiments and cross-dataset transfer to UniqueShip.

## Quick start for an examiner

1. Open [`paper/Underwater_Acoustic_Research_Final.pdf`](paper/Underwater_Acoustic_Research_Final.pdf) for the latest paper provided by the author.
2. Review [`figures/evaluation_workflow.png`](figures/evaluation_workflow.png) for the experiment pipeline.
3. Read [`reports/full_data_reanalysis_report.md`](reports/full_data_reanalysis_report.md) for the detailed protocol and findings.
4. Use [`PRESENTATION_GUIDE.md`](PRESENTATION_GUIDE.md) for a short explanation of the work.
5. Browse [`results/`](results/) and [`package/code/`](package/code/) for outputs and reproducibility scripts.

## Research question

How well do conventional classifiers and a compact log-mel CNN distinguish four vessel categories in DeepShip, and how do these models behave when evaluated on a separate UniqueShip dataset? A domain-adversarial neural network (DANN) is evaluated as a transfer approach.

## Main results

| Evaluation | Model | Accuracy | Macro-F1 |
|---|---|---:|---:|
| DeepShip recording-grouped 5-fold evaluation | Scaled logistic regression | 75.53% | 74.47% |
| DeepShip recording-grouped 5-fold evaluation | Compact CNN | 68.47% | 66.61% |
| External UniqueShip evaluation | RBF-SVM | 45.22% | 43.37% |
| External UniqueShip evaluation | DANN | 44.43% | 42.43% |
| External UniqueShip evaluation | Source-only CNN control | 43.58% | 39.98% |

The best cross-dataset score came from the classical RBF-SVM. DANN is slightly above its matched source-only CNN control overall, but does not outperform the SVM; its per-fold behavior varies. The study therefore supports a comparative evaluation, not a claim that DANN is the best classifier.

A synthetic-noise sensitivity experiment is included. It shows degradation under the tested corruption conditions and should not be presented as evidence of noise robustness.

## Dataset and evaluation notes

The local DeepShip copy used for these experiments contained 609 recordings (47.22 hours): Cargo 109, Passenger 191, Tanker 240, and Tug 69. The analysis generated 5,295 five-second segments. Internal splits were grouped by recording. UniqueShip was evaluated using five vessel-disjoint folds with 6,473 clips.

The DeepShip copy was obtained from a Kaggle dataset whose page reported its license as **Unknown**. The researcher has stated responsibility for confirming permitted use and attribution. No raw audio is included here; consult the original dataset source and its current terms before reuse. This repository does not grant rights to third-party data.

## Reproduce

The scripts and result files are in [`package/`](package/). They were developed against local dataset/cache paths and may require path edits, data-specific inputs, and compatible Python/PyTorch/scikit-learn/audio packages. The audio data and trained model checkpoint are intentionally not included. See `package/README.md` and the experiment reports before attempting a rerun.

## Limitations and publication status

- DeepShip recording-grouped folds are not vessel-disjoint because complete vessel identifiers were unavailable.
- External evaluation is more stringent, but scores are substantially lower than internal scores; domain shift is material.
- No mitigation method is established by the noise sensitivity test.
- The uploaded paper is the author's final research-paper version for this project. Before conference submission, still confirm venue-specific Springer template and proceedings details, author information/approval, and compliance checks. Similarity and AI-detector scans have not been performed; no detector score or plagiarism-free certification is claimed.
- The conference's publication arrangement must be confirmed with organizers. Inclusion in Springer proceedings should not be treated as guaranteed until confirmed.

## Repository contents

- `paper/`: latest paper PDF provided by the author
- `figures/`: experiment workflow
- `results/`: full result JSON files
- `reports/`: analysis, readiness, and submission planning
- `package/code/`: experiment and preprocessing scripts
- `package/audit/`: dataset and archive audit records

## Authors

Saurabh Yadav and Aman Kumar, Department of Computer Science and Engineering, Galgotias University, Greater Noida, Uttar Pradesh, India. Dr. S. Premkumar is acknowledged as project guide in the manuscript. Confirm all author details and approval before submission.
