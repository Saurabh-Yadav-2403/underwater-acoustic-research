# Exam walkthrough (about 5 minutes)

## 1. State the question

“We compare traditional machine-learning models and a compact neural network for classifying underwater vessel sounds. We also test how well the models transfer to a separate dataset.”

## 2. Show the workflow

Open `figures/evaluation_workflow.png`. Explain that audio is converted to log-mel features, models are trained/evaluated on grouped DeepShip recordings, and transfer is checked on UniqueShip.

## 3. Explain the data

The analyzed DeepShip copy contained 609 recordings across Cargo, Passenger, Tanker, and Tug, split into 5,295 five-second segments. Explain that clips from the same recording were kept in the same internal fold. Be precise: the internal split is recording-grouped, not vessel-disjoint.

## 4. Present the main numbers

- Internal DeepShip: scaled logistic regression achieved 75.53% accuracy and 74.47% macro-F1.
- External UniqueShip: RBF-SVM achieved 45.22% accuracy and 43.37% macro-F1.
- DANN achieved 44.43% and 42.43%; the source-only CNN control achieved 43.58% and 39.98%.

Macro-F1 averages class-wise F1 scores, so it is useful when class counts differ. The large internal-to-external drop points to dataset/domain shift. DANN did not beat the best classical model.

## 5. Describe the conclusion and limitation

“The results show that strong within-dataset performance does not guarantee transfer to a different recording dataset. In this experiment, the RBF-SVM was strongest on the external set. The noise test showed sensitivity to synthetic corruption; it did not demonstrate robustness.”

Mention the absence of complete vessel identifiers for the internal DeepShip split, the unknown license label on the Kaggle dataset page (use is the researcher's responsibility to verify), and that the manuscript is still a draft pending conference template and author checks.

## 6. If asked to demonstrate code

Show the scripts under `package/code/`, then open the matching JSON under `results/`. Do not claim that the web page itself runs the training. Rerunning needs the audio data and local dependencies, which are not bundled in this public repository.

## Likely questions

**Why use macro-F1?** It gives equal weight to each vessel class, rather than letting the largest class dominate the summary.

**Why does performance fall on UniqueShip?** The source and target data differ. Recording conditions, sensors, and domain characteristics can change the learned feature distribution; the cross-dataset results expose that transfer difficulty.

**Did DANN solve domain shift?** No. It improved over the matched source-only CNN in the pooled figures, but did not beat the RBF-SVM, and performance varied across folds.

**What is the main contribution?** A controlled comparison of classical baselines, a compact CNN, and DANN across internal grouped evaluation and external vessel-disjoint evaluation, with results and limitations documented.

**What remains before publication?** Confirm venue-specific Springer formatting/proceedings details, finalize author information and approvals, visually inspect the formatted pages, and complete institutional research-integrity checks.
