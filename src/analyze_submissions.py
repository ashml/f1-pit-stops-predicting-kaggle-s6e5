from __future__ import annotations

import argparse
from itertools import combinations

import numpy as np
import pandas as pd


def load_predictions(paths: list[str], id_column: str, target_column: str) -> pd.DataFrame:
    series = []
    base_ids = None

    for path in paths:
        df = pd.read_csv(path).sort_values(id_column).reset_index(drop=True)
        if base_ids is None:
            base_ids = df[id_column].copy()
        elif not df[id_column].equals(base_ids):
            raise ValueError(f"ID mismatch in {path}")
        series.append(df[target_column].astype(float).rename(path))

    return pd.concat(series, axis=1)


def top_quantile_jaccard(a: pd.Series, b: pd.Series, q: float) -> float:
    k = max(1, int(len(a) * q))
    a_top = set(np.argpartition(a.to_numpy(), -k)[-k:])
    b_top = set(np.argpartition(b.to_numpy(), -k)[-k:])
    return len(a_top & b_top) / len(a_top | b_top)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare submission diversity.")
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--id-column", default="id")
    parser.add_argument("--target-column", default="PitNextLap")
    parser.add_argument("--top-quantile", type=float, default=0.20)
    args = parser.parse_args()

    preds = load_predictions(args.paths, args.id_column, args.target_column)

    print("\nSpearman rank correlation")
    print(preds.corr(method="spearman").round(6).to_string())

    print("\nPearson correlation")
    print(preds.corr(method="pearson").round(6).to_string())

    print("\nPairwise absolute differences")
    for a, b in combinations(preds.columns, 2):
        diff = (preds[a] - preds[b]).abs()
        print(
            f"{a} vs {b}: "
            f"mean_abs={diff.mean():.6f}, "
            f"p95_abs={diff.quantile(0.95):.6f}, "
            f"max_abs={diff.max():.6f}, "
            f"top_jaccard={top_quantile_jaccard(preds[a], preds[b], args.top_quantile):.4f}"
        )


if __name__ == "__main__":
    main()
