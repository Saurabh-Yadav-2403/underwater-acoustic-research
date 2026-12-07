# Research readiness status — 6 December 2026

## State

The experiment set is complete and an ICACCP 2027 humanized candidate revision has been prepared with a workflow figure and reconciled in-text citations. The draft is **not ready to upload yet**: the exact proceedings template must be confirmed, citations and author details need review, and every page must be rendered and checked. No plagiarism-similarity or AI-detection scan was run.

## Main results

- DeepShip: 609 recordings, 5,295 five-second segments. Best classical model: scaled logistic regression, 75.53% pooled recording accuracy and 74.47% macro-F1 using recording-grouped folds.
- DeepShip → UniqueShip: best model is scaled RBF-SVM at 45.22% accuracy and 43.37% macro-F1 over 6,473 vessel-disjoint clips.
- Compact CNN: 163,510 parameters; internal recording-grouped CV is 68.47% accuracy / 66.61% macro-F1.
- DANN: 44.43% / 42.43% on UniqueShip compared with 43.58% / 39.98% for a matched source-only CNN. Fold changes are mixed and the SVM is slightly stronger.
- Synthetic noise study: complete; clean-trained models lose substantial performance. Report this as sensitivity, not robustness.

## Remaining before submission

1. Confirm the exact 2027 Springer conference template and proceedings series with ICACCP. The current call encourages 10–12 pages and says accepted, registered and presented papers will be considered for Springer publication; publication is not guaranteed.
2. Preserve evidence for the dataset license and attribution. The author accepts responsibility for authorized use of the Kaggle copy; Kaggle itself lists its license as Unknown.
3. Verify every reference and all manuscript numbers/method details against primary sources and saved experiment outputs. Add author email/ORCID and any required disclosure.
4. Format to the confirmed template and verify page count.
5. Render and inspect every page. The required bundled LibreOffice renderer is unavailable in this workspace, so this remains undone.
6. Submit through the conference portal by 20 December 2026; if accepted, complete registration and presentation requirements.

See `ICACCP_2027_submission_roadmap.md` for the full action order and official links.
