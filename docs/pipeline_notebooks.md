# Pipeline Notebooks

The final solution was built from two local modeling notebooks. They are
described here with neutral portfolio names that reflect their technical role.

## 1. Primary OOF Stacking Ensemble

This was the main notebook and the strongest internally validated pipeline. It
was used as the anchor for the final submission.

### What It Does

The notebook implements a complete tabular modeling workflow:

- loads the train and test data with `id` as the row identifier;
- performs exploratory analysis of tyre life, lap number, race progress, lap
  time deltas and cumulative degradation;
- checks pit rate by compound and stint;
- builds a feature engineering layer around tyre degradation, race phase and
  positional pressure;
- label-encodes categorical variables consistently across train and test;
- tunes LightGBM with Optuna;
- trains LightGBM, XGBoost and CatBoost with stratified 5-fold validation;
- stores out-of-fold predictions for every base model;
- compares a weighted average ensemble with a logistic regression stacking
  ensemble;
- inspects LightGBM feature importance;
- checks calibration behaviour;
- creates the primary model submission.

### Main Feature Groups

The feature engineering is domain-driven rather than purely mechanical:

- tyre and stint features: degradation per lap, degradation acceleration,
  squared tyre life, log tyre life, whether the driver had already pitted,
  stint-by-tyre-life interaction;
- race phase features: remaining race share, early/mid/late race windows,
  lap modulo features for strategic pit windows;
- lap-time features: absolute lap-time delta, normalized lap time,
  degradation-by-delta interaction, slower/faster lap flags;
- position features: position change pressure and race-position interactions.

### Validation and Model Selection

This notebook was trusted most because it used out-of-fold validation throughout.
The final notebook output showed:

| Model | OOF AUC |
|---|---:|
| CatBoost | 0.94402 |
| LightGBM | 0.94465 |
| XGBoost | 0.94566 |
| Weighted average | 0.94565 |
| Logistic stacking | 0.94579 |

The logistic stacking layer was selected because it slightly improved over the
simple weighted average while staying grounded in OOF predictions.

### Role in the Final Blend

This pipeline received the dominant final weight. It was the most detailed,
best validated and most reliable private solution, so the final blend treated it
as the base prediction rather than as one equal member of a large ensemble.

## 2. Temporal CatBoost GroupCV Pipeline

This notebook produced a structurally different signal. It used a single
CatBoost model family, but relied heavily on time-aware lap features and
race-grouped validation.

### What It Does

The workflow is more compact, but it captures sequential race context:

- merges train and test before feature engineering;
- sorts rows by `Race`, `Year`, `Driver` and `LapNumber`;
- creates lag features within each race-driver sequence;
- creates rolling statistics for recent lap behaviour;
- adds stint progress and current stint length;
- adds count encodings for driver, race and compound;
- trains CatBoost with categorical features handled natively;
- validates with `GroupKFold` using `Race-Year` groups;
- averages test predictions across folds;
- reviews feature importance and OOF prediction distributions.

### Main Feature Groups

This notebook focused on the temporal structure that the primary stack did not
emphasize as strongly:

- previous-lap values for lap time, position, tyre life, cumulative degradation
  and lap-time delta;
- first differences from previous laps;
- second lags;
- rolling 3-lap and 5-lap means;
- rolling 3-lap standard deviations;
- stint progress and current stint length;
- count encodings for high-cardinality categorical context.

### Validation Signal

The pipeline used `GroupKFold` by race-year groups, which creates a different
validation stress test from regular stratified folds. Its local OOF AUC was
approximately 0.93144. That was weaker than the primary stack, but the model
was intentionally different: it supplied temporal and grouped-validation signal
that could compensate a small number of ranking mistakes.

### Role in the Final Blend

Because this pipeline was less accurate but structurally different, it received
a very small final rank-blend weight. Its purpose was not to replace the primary
stack, but to nudge predictions where temporal dynamics disagreed with the main
ensemble.

## Final Source Naming

The public repository uses neutral names for submission sources:

| Portfolio name | Meaning |
|---|---|
| `primary_oof_stack.csv` | Output of the Primary OOF Stacking Ensemble |
| `temporal_catboost_groupcv.csv` | Output of the Temporal CatBoost GroupCV Pipeline |
| `public_baseline_blend.csv` | Blend of strong open public solutions and baseline model submissions |
| `tabfm_public_solution.csv` | Strong open TabFM-based public solution |
| `final_rank_blend.csv` | Final conservative rank blend submitted to the competition |

The original local filenames are intentionally not used in the documentation.
