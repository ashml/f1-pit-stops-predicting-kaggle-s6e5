from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def blend_submissions(
    paths: list[str],
    weights: list[float],
    output: str,
    id_column: str = "id",
    target_column: str = "PitNextLap",
    method: str = "rank_average",
) -> pd.DataFrame:
    if len(paths) != len(weights):
        raise ValueError("The number of paths must match the number of weights.")

    total = sum(weights)
    if total <= 0:
        raise ValueError("Weights must sum to a positive value.")
    weights = [w / total for w in weights]

    base_ids: pd.Series | None = None
    blended: pd.Series | None = None

    for path, weight in zip(paths, weights):
        df = pd.read_csv(path).sort_values(id_column).reset_index(drop=True)
        if base_ids is None:
            base_ids = df[id_column].copy()
        elif not df[id_column].equals(base_ids):
            raise ValueError(f"ID mismatch in {path}")

        pred = df[target_column].astype(float)
        if method == "rank_average":
            pred = pred.rank(method="average", pct=True)
        elif method != "weighted_average":
            raise ValueError("method must be 'rank_average' or 'weighted_average'")

        blended = pred * weight if blended is None else blended + pred * weight

    assert base_ids is not None
    assert blended is not None

    result = pd.DataFrame({id_column: base_ids, target_column: blended})
    result.to_csv(output, index=False)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Blend Kaggle submission files.")
    parser.add_argument("--config", help="JSON config with weights and method.")
    parser.add_argument("--output", default="submission_blend.csv")
    parser.add_argument("--method", choices=["rank_average", "weighted_average"])
    parser.add_argument("--paths", nargs="+")
    parser.add_argument("--weights", nargs="+", type=float)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.config:
        config = load_config(args.config)
        weights_by_path = config["weights"]
        paths = list(weights_by_path.keys())
        weights = list(weights_by_path.values())
        method = args.method or config.get("method", "rank_average")
        id_column = config.get("id_column", "id")
        target_column = config.get("target_column", "PitNextLap")
    else:
        if not args.paths or not args.weights:
            raise SystemExit("Provide either --config or both --paths and --weights.")
        paths = args.paths
        weights = args.weights
        method = args.method or "rank_average"
        id_column = "id"
        target_column = "PitNextLap"

    result = blend_submissions(
        paths=paths,
        weights=weights,
        output=args.output,
        id_column=id_column,
        target_column=target_column,
        method=method,
    )
    print(f"Saved {args.output} with shape {result.shape}")


if __name__ == "__main__":
    main()
