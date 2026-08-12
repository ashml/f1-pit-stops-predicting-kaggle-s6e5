<p align="center">
  <img src="assets/project_banner.svg" alt="F1 pit stop prediction project banner">
</p>

<p align="center">
  <a href="https://www.kaggle.com/competitions/playground-series-s6e5">
    <img src="https://img.shields.io/badge/Kaggle-Playground%20Series%20S6E5-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Kaggle competition">
  </a>
  <img src="https://img.shields.io/badge/Final%20Rank-20th-E10600?style=for-the-badge" alt="20th place">
  <img src="https://img.shields.io/badge/Metric-ROC%20AUC-111827?style=for-the-badge" alt="ROC AUC">
  <img src="https://img.shields.io/badge/Stack-CatBoost%20%7C%20LightGBM%20%7C%20XGBoost-2D3748?style=for-the-badge" alt="Model stack">
</p>

# F1 Pit Stops Predicting - Kaggle Playground Series S6E5

This repository documents my 20th place solution for
[Kaggle Playground Series S6E5: Predicting F1 Pit Stops](https://www.kaggle.com/competitions/playground-series-s6e5).

The objective was to predict whether a Formula 1 driver would pit on the next
lap. The competition was evaluated with ROC AUC, so the solution focused on
building reliable rankings of pit-stop risk rather than only calibrated
probabilities.

<p align="center">
  <img src="assets/pipeline.svg" alt="Modeling pipeline">
</p>

## Project Highlights

| Area | Approach |
|---|---|
| Problem type | Binary classification / ranking |
| Target | `PitNextLap` |
| Metric | ROC AUC |
| Data size | 439,140 train rows; 188,165 test rows |
| Positive class rate | 19.9% |
| Final standing | 20th place |
| Core models | CatBoost, LightGBM, XGBoost |
| Validation | Stratified K-Fold with out-of-fold predictions |
| Final layer | Logistic stacking plus conservative rank blending |

## Repository Structure

```text
.
├── assets/                  # README visuals
├── configs/                 # Blend configuration
├── data/                    # Placeholder for local Kaggle data
├── docs/                    # Detailed experiment notes
├── src/
│   ├── analyze_submissions.py
│   ├── blend_submissions.py
│   ├── features.py
│   └── train_ensemble.py
├── submissions/             # Placeholder for generated submissions
├── requirements.txt
└── README.md
```

Raw Kaggle data, downloaded public submissions, generated predictions, model
checkpoints and local notebook outputs are excluded from git.

## Solution Overview

The final solution evolved through four stages.

### 1. Baseline

I started with a CatBoost baseline because the data contains a mix of numeric
lap telemetry and categorical race context. CatBoost was a strong first model
and provided a stable benchmark for further iteration.

### 2. Feature Engineering

The feature set was built around how real pit-stop decisions happen:

- tyre age, squared tyre age and log tyre age;
- degradation per lap and degradation acceleration;
- race progress windows;
- race remaining share;
- stint and tyre-life interactions;
- position change, position gain and position loss;
- compound-stint combinations.

These features helped the models capture strategic windows, tyre wear patterns
and situations where track position made a stop more or less likely.

### 3. Heterogeneous Ensemble

The model stack combined three gradient boosting families:

- CatBoost;
- LightGBM;
- XGBoost.

Each model produced out-of-fold predictions. Those OOF predictions were then
used as inputs to a logistic regression meta-model. A simple weighted average
was also tested as a control.

Best local OOF summary from the final notebook:

| Model | OOF AUC |
|---|---:|
| CatBoost | 0.94402 |
| LightGBM | 0.94465 |
| XGBoost | 0.94566 |
| Logistic stacking | 0.94579 |
| Weighted average | 0.94565 |

The logistic stack was selected because it was slightly stronger than the
weighted average on cross-validation.

### 4. Leaderboard-Aware Blending

The most delicate part was the final blend. Several public high-scoring
submissions had similar leaderboard scores but different probability scales.
Since ROC AUC depends on ordering, raw probability averaging can be misleading
when two submissions have the same ranking structure but different calibration.

I compared submissions with:

- Spearman rank correlation;
- Pearson correlation;
- pairwise absolute prediction differences;
- top-quantile overlap.

The final submission used a conservative rank blend:

| Submission source | Weight |
|---|---:|
| `submission_claude.csv` | 0.970 |
| `submission_blend.csv` | 0.025 |
| `submission_chatgpt.csv` | 0.002 |
| `submission_954.csv` | 0.003 |

This kept the private ensemble as the anchor while adding a small correction
from diversified submissions.

## Reproduce Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Download competition files from Kaggle and place them in the project root:

```text
train.csv
test.csv
sample_submission.csv
```

Train the ensemble:

```bash
python src/train_ensemble.py \
  --train train.csv \
  --test test.csv \
  --output submissions/submission_model.csv
```

Analyze prediction diversity:

```bash
python src/analyze_submissions.py \
  submission_claude.csv \
  submission_blend.csv \
  submission_chatgpt.csv \
  submission_954.csv
```

Create the final rank blend:

```bash
python src/blend_submissions.py \
  --config configs/final_rank_blend.json \
  --output submissions/final_rank_blend.csv
```

## Key Lessons

The competition rewarded a balance between local validation discipline and
careful leaderboard interpretation.

The biggest modeling gain came from combining multiple tree boosting algorithms
with OOF stacking. The final improvement came from understanding when two
submissions were genuinely different and when they were only different in
probability scale.

For an AUC competition, rank information matters more than raw probability
calibration. That is why the final blend used rank averaging instead of a naive
weighted average.

## Documentation

See [docs/experiment_log.md](docs/experiment_log.md) for a fuller narrative of
the experimentation process, difficulties and final decisions.
