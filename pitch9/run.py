"""Share deterministic cohorts and optional cached historical sufficient statistics."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from pitch9.data import TARGET, read_pitch_csv, split_seasons
from pitch9.features import build_features, summarize_trackman


def load_cohorts(data_dir, *, fit_limit=180_000, cal_limit=36_000, hold_limit=90_000, seed=42):
    data_dir = Path(data_dir)
    train = read_pitch_csv(data_dir / "train.csv")
    return split_seasons(train, fit_limit, cal_limit, hold_limit, seed)


def load_history(data_dir, cache_dir):
    file = Path(data_dir) / "trackman_history.csv"
    info = file.stat()
    cache = Path(cache_dir) / f"trackman-count-v2-{info.st_size}-{info.st_mtime_ns}.csv"
    if cache.is_file():
        profile = pd.read_csv(cache, index_col=[0, 1, 2])
        profile.columns = pd.MultiIndex.from_tuples([tuple(name.rsplit("__", 1)) for name in profile])
        return profile
    profile = summarize_trackman(file)
    cache.parent.mkdir(parents=True, exist_ok=True)
    flat = profile.copy()
    flat.columns = ["__".join(name) for name in profile]
    with NamedTemporaryFile(dir=cache.parent, suffix=".csv", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        flat.to_csv(temporary)
        temporary.replace(cache)
    finally:
        temporary.unlink(missing_ok=True)
    return profile


def prepared_features(cohorts, mode, history=None):
    prior = float(cohorts.fit[TARGET].mean())
    return tuple(
        build_features(rows, prior=prior, mode=mode, trackman=history)
        for rows in (cohorts.fit, cohorts.calibration, cohorts.holdout)
    )
