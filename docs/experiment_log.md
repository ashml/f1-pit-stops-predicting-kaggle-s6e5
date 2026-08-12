# Experiment Log

This document summarizes the main decisions behind the final solution for
Kaggle Playground Series S6E5: Predicting F1 Pit Stops.

## 1. Framing

The task is a binary ranking problem: predict whether a Formula 1 driver will
pit on the next lap. The leaderboard metric is ROC AUC, so the most important
property of a submission is the ordering of rows by predicted risk.

The training data contains 439,140 lap-level observations and the test set
contains 188,165 observations. The positive class rate is approximately 19.9%,
which makes class imbalance important but not extreme.

## 2. Baseline

The first strong baseline used CatBoost because the dataset mixes numerical
features with categorical identifiers such as driver, race and tyre compound.
This gave a stable starting point and reduced the amount of preprocessing
needed during early iteration.

## 3. Feature Engineering

The most useful engineered features were designed around the domain mechanics
of a pit decision:

- tyre age and squared tyre age;
- degradation per lap and degradation acceleration;
- race phase windows;
- remaining race share;
- stint and tyre-life interactions;
- position movement and position risk;
- compound-stint combinations.

The goal was not to create many arbitrary transformations, but to expose the
timing structure of a pit stop: tyre wear, strategic windows, and loss/gain in
track position.

## 4. Model Expansion

After the CatBoost baseline, the solution expanded to a heterogeneous ensemble:

- CatBoost;
- LightGBM;
- XGBoost.

Each model was evaluated through stratified cross-validation and out-of-fold
predictions. Optuna was used for targeted hyperparameter search. The best
observed local OOF summary from the final notebook was:

| Model | OOF AUC |
|---|---:|
| CatBoost | 0.94402 |
| LightGBM | 0.94465 |
| XGBoost | 0.94566 |
| Logistic stacking | 0.94579 |
| Weighted average | 0.94565 |

The final local ensemble selected logistic stacking because it slightly
outperformed the simple weighted average on OOF validation.

## 5. Difficulties

The main challenge was not only improving local validation, but controlling
leaderboard overfitting.

Several public submissions had very similar scores but different probability
scales. Because ROC AUC depends on rank rather than calibration, raw averaging
could overreact to scale differences. I therefore compared submissions using:

- Spearman rank correlation;
- Pearson correlation;
- mean and tail absolute differences;
- top-quantile overlap.

This analysis showed that some high-scoring public submissions were nearly
identical in rank to the private model output, while others provided small but
useful diversification.

## 6. Final Blend

The final approach was intentionally conservative. The private ensemble remained
the anchor, while a small amount of external diversity was added through rank
blending:

| Source | Weight |
|---|---:|
| `submission_claude.csv` | 0.970 |
| `submission_blend.csv` | 0.025 |
| `submission_chatgpt.csv` | 0.002 |
| `submission_954.csv` | 0.003 |

Rank blending was preferred for the final step because it respects the AUC
objective and avoids giving too much influence to probability calibration from
unrelated submissions.

## 7. Result

The final solution finished 20th on the competition leaderboard.

The key lesson was that the strongest improvement came from combining disciplined
OOF validation with cautious leaderboard-aware blending. The final few basis
points were not found by making the largest ensemble possible, but by identifying
which predictions added genuinely different ranking information.
