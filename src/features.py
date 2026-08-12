from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


TARGET = "PitNextLap"
ID_COL = "id"
CAT_COLS = ["Driver", "Compound", "Race"]


@dataclass
class PreparedData:
    X: pd.DataFrame
    y: pd.Series
    X_test: pd.DataFrame
    test_ids: pd.Series
    feature_columns: list[str]
    encoders: dict[str, LabelEncoder]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-inspired features for pit-stop timing."""
    out = df.copy()

    tyre_life = out["TyreLife"].clip(lower=0)
    lap_number = out["LapNumber"].clip(lower=1)

    out["deg_per_lap"] = out["Cumulative_Degradation"] / (tyre_life + 1e-6)
    out["deg_acceleration"] = out["LapTime_Delta"] / (tyre_life + 1e-6)
    out["tyre_life_sq"] = tyre_life**2
    out["log_tyre_life"] = np.log1p(tyre_life)
    out["already_pitted"] = (out["PitStop"] >= 1).astype(int)
    out["stint_x_tyrelife"] = out["Stint"] * tyre_life

    out["race_remaining"] = 1.0 - out["RaceProgress"]
    out["in_early_window"] = (out["RaceProgress"] < 0.30).astype(int)
    out["in_mid_window"] = (
        (out["RaceProgress"] >= 0.30) & (out["RaceProgress"] < 0.60)
    ).astype(int)
    out["in_late_window"] = (out["RaceProgress"] >= 0.60).astype(int)

    out["lap_mod_10"] = out["LapNumber"] % 10
    out["lap_mod_20"] = out["LapNumber"] % 20
    out["tyre_life_ratio"] = tyre_life / lap_number

    out["position_risk"] = out["Position"] * out["Position_Change"]
    out["position_gain"] = (-out["Position_Change"]).clip(lower=0)
    out["position_loss"] = out["Position_Change"].clip(lower=0)

    out["lap_time_x_progress"] = out["LapTime (s)"] * out["RaceProgress"]
    out["degradation_x_progress"] = out["Cumulative_Degradation"] * out["RaceProgress"]
    out["compound_stint"] = out["Compound"].astype(str) + "_S" + out["Stint"].astype(str)

    return out


def prepare_data(train: pd.DataFrame, test: pd.DataFrame) -> PreparedData:
    """Apply feature engineering and consistent label encoding."""
    train_fe = engineer_features(train)
    test_fe = engineer_features(test)

    categorical = CAT_COLS + ["compound_stint"]
    encoders: dict[str, LabelEncoder] = {}
    for col in categorical:
        encoder = LabelEncoder()
        combined = pd.concat([train_fe[col], test_fe[col]], axis=0).astype(str)
        encoder.fit(combined)
        train_fe[col] = encoder.transform(train_fe[col].astype(str))
        test_fe[col] = encoder.transform(test_fe[col].astype(str))
        encoders[col] = encoder

    drop_cols = [TARGET, ID_COL, "Year"]
    feature_columns = [c for c in train_fe.columns if c not in drop_cols]

    return PreparedData(
        X=train_fe[feature_columns],
        y=train_fe[TARGET].astype(int),
        X_test=test_fe[feature_columns],
        test_ids=test[ID_COL],
        feature_columns=feature_columns,
        encoders=encoders,
    )
