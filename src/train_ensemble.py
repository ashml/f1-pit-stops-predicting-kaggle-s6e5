from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from features import prepare_data


SEED = 42
MODEL_NAMES = ["CatBoost", "LightGBM", "XGBoost"]


def build_models(scale_pos_weight: float) -> dict[str, object]:
    """Return the tuned tree models used in the final local ensemble."""
    return {
        "CatBoost": CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="AUC",
            iterations=2666,
            learning_rate=0.04849143157018979,
            depth=10,
            l2_leaf_reg=19.833203955843345,
            border_count=254,
            bagging_temperature=0.27392477963537415,
            random_strength=5.067832390440751,
            min_data_in_leaf=50,
            scale_pos_weight=scale_pos_weight,
            random_seed=SEED,
            verbose=False,
            allow_writing_files=False,
        ),
        "LightGBM": LGBMClassifier(
            objective="binary",
            metric="auc",
            n_estimators=1300,
            learning_rate=0.025,
            num_leaves=127,
            max_depth=8,
            min_child_samples=30,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_alpha=0.05,
            reg_lambda=1.0,
            scale_pos_weight=scale_pos_weight,
            random_state=SEED,
            n_jobs=-1,
            verbosity=-1,
        ),
        "XGBoost": XGBClassifier(
            objective="binary:logistic",
            eval_metric="auc",
            n_estimators=1400,
            learning_rate=0.025,
            max_depth=7,
            min_child_weight=8,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.05,
            reg_lambda=1.2,
            scale_pos_weight=scale_pos_weight,
            random_state=SEED,
            n_jobs=-1,
            tree_method="hist",
        ),
    }


def predict_proba(model: object, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def run_cv(
    X: pd.DataFrame,
    y: pd.Series,
    X_test: pd.DataFrame,
    folds: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, list[float]]]:
    scale_pos_weight = float((y == 0).sum()) / float((y == 1).sum())
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)

    oof = np.zeros((len(X), len(MODEL_NAMES)), dtype=np.float64)
    test_preds = np.zeros((len(X_test), len(MODEL_NAMES)), dtype=np.float64)
    scores: dict[str, list[float]] = {name: [] for name in MODEL_NAMES}

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        models = build_models(scale_pos_weight)
        print(f"\nFold {fold}/{folds}")
        for model_idx, name in enumerate(MODEL_NAMES):
            model = models[name]
            model.fit(X_train, y_train)

            val_pred = predict_proba(model, X_val)
            test_pred = predict_proba(model, X_test)

            oof[val_idx, model_idx] = val_pred
            test_preds[:, model_idx] += test_pred / folds

            auc = roc_auc_score(y_val, val_pred)
            scores[name].append(auc)
            print(f"  {name:<8} AUC={auc:.6f}")

    return oof, test_preds, scores


def choose_ensemble(
    oof: np.ndarray,
    test_preds: np.ndarray,
    y: pd.Series,
    folds: int,
) -> tuple[np.ndarray, str, float]:
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)

    meta = LogisticRegression(C=1.0, random_state=SEED, max_iter=1000)
    meta_oof = np.zeros(len(y), dtype=np.float64)
    meta_test_parts = []

    for train_idx, val_idx in cv.split(oof, y):
        meta.fit(oof[train_idx], y.iloc[train_idx])
        meta_oof[val_idx] = meta.predict_proba(oof[val_idx])[:, 1]
        meta_test_parts.append(meta.predict_proba(test_preds)[:, 1])

    meta_test = np.mean(meta_test_parts, axis=0)
    stack_auc = roc_auc_score(y, meta_oof)

    model_aucs = np.array([roc_auc_score(y, oof[:, i]) for i in range(oof.shape[1])])
    weights = model_aucs / model_aucs.sum()
    weighted_oof = (oof * weights).sum(axis=1)
    weighted_test = (test_preds * weights).sum(axis=1)
    weighted_auc = roc_auc_score(y, weighted_oof)

    print("\nOOF summary")
    for name, auc, weight in zip(MODEL_NAMES, model_aucs, weights):
        print(f"  {name:<8} OOF AUC={auc:.6f}, weight={weight:.4f}")
    print(f"  Stacking OOF AUC={stack_auc:.6f}")
    print(f"  Weighted OOF AUC={weighted_auc:.6f}")

    if stack_auc >= weighted_auc:
        return meta_test, "stacking", stack_auc
    return weighted_test, "weighted_average", weighted_auc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the F1 pit-stop ensemble.")
    parser.add_argument("--train", default="train.csv")
    parser.add_argument("--test", default="test.csv")
    parser.add_argument("--output", default="submission.csv")
    parser.add_argument("--folds", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    prepared = prepare_data(train, test)

    print(f"Train shape: {train.shape}")
    print(f"Test shape: {test.shape}")
    print(f"Features: {len(prepared.feature_columns)}")
    print(f"Target mean: {prepared.y.mean():.6f}")

    oof, test_preds, scores = run_cv(
        prepared.X,
        prepared.y,
        prepared.X_test,
        folds=args.folds,
    )
    final_preds, ensemble_name, auc = choose_ensemble(
        oof=oof,
        test_preds=test_preds,
        y=prepared.y,
        folds=args.folds,
    )

    submission = pd.DataFrame(
        {
            "id": prepared.test_ids,
            "PitNextLap": np.clip(final_preds, 0.0, 1.0),
        }
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)

    print(f"\nSelected ensemble: {ensemble_name} (OOF AUC={auc:.6f})")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
