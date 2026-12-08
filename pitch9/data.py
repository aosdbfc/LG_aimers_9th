"""Load the Phase 2 files and construct chronological cohorts."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ID = "row_id"
TARGET = "control_success"
CATEGORY_COLUMNS = (
    "top_bottom", "game_type", "base_state", "pitcher_id", "batter_id",
    "pitcher_hand", "batter_hand", "pitcher_team_id", "batter_team_id",
)


@dataclass
class Cohorts:
    fit: pd.DataFrame
    calibration: pd.DataFrame
    holdout: pd.DataFrame
    holdout_season: int
    calibration_start: tuple[int, int]
    full_counts: tuple[int, int, int]


def read_pitch_csv(path):
    columns = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns
    required = {ID, "season", "game_month", "pitcher_hand", "balls_before", "strikes_before"}
    if not required.issubset(columns):
        raise ValueError(f"{Path(path).name} lacks the online pitch-context schema.")
    types = {name: "string" if name in (*CATEGORY_COLUMNS, ID) else "float32" for name in columns}
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype=types)
    if frame[ID].isna().any() or frame[ID].duplicated().any():
        raise ValueError(f"{ID} must be unique and nonmissing.")
    if frame[["season", "game_month"]].isna().any().any():
        raise ValueError("Temporal splits need a season and month on every row.")
    if TARGET in frame:
        if not frame[TARGET].isin([0, 1]).all():
            raise ValueError(f"{TARGET} must contain binary labels.")
        frame[TARGET] = frame[TARGET].astype("int8")
    return frame


def sample_rows(frame, limit, seed):
    if limit is None or len(frame) <= limit:
        return frame.reset_index(drop=True)
    indices = np.random.default_rng(seed).choice(len(frame), size=limit, replace=False)
    return frame.iloc[np.sort(indices)].reset_index(drop=True)


def split_seasons(frame, fit_limit=180_000, cal_limit=36_000, hold_limit=90_000, seed=42):
    years = sorted(frame["season"].unique())
    if len(years) < 3:
        raise ValueError("At least three seasons are needed for this backtest.")
    hold_year, cal_year = years[-1], years[-2]
    months = sorted(frame.loc[frame["season"].eq(cal_year), "game_month"].unique())
    cal_month = months[max(0, len(months) - 2)]
    fit_mask = frame["season"].lt(cal_year) | (
        frame["season"].eq(cal_year) & frame["game_month"].lt(cal_month)
    )
    cal_mask = frame["season"].eq(cal_year) & frame["game_month"].ge(cal_month)
    hold_mask = frame["season"].eq(hold_year)
    cohorts = [frame.loc[mask] for mask in (fit_mask, cal_mask, hold_mask)]
    counts = tuple(map(len, cohorts))
    fit, cal, hold = [
        sample_rows(section, limit, seed)
        for section, limit in zip(cohorts, (fit_limit, cal_limit, hold_limit))
    ]
    if any(section[TARGET].nunique() != 2 for section in (fit, cal, hold)):
        raise ValueError("Each temporal cohort must contain both target classes.")
    return Cohorts(fit, cal, hold, int(hold_year), (int(cal_year), int(cal_month)), counts)


def write_submission(template_path, test, probability, path):
    template = pd.read_csv(template_path, dtype={ID: "string"}, encoding="utf-8-sig")
    probability = np.asarray(probability)
    if list(template.columns) != [ID, TARGET] or template[ID].duplicated().any():
        raise ValueError("Expected a unique row_id and a probability column in the template.")
    if probability.shape != (len(test),) or not np.isfinite(probability).all():
        raise ValueError("Expected one finite probability per evaluation row.")
    if not template[ID].is_unique or set(template[ID]) != set(test[ID]):
        raise ValueError("Template and test must contain the same evaluation IDs.")
    prediction = pd.Series(np.clip(probability, 0, 1), index=test[ID])
    template[TARGET] = template[ID].map(prediction)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    template.to_csv(path, index=False, encoding="utf-8")
    return path
