"""Pre-pitch context and strictly prior-season Trackman features."""

import numpy as np
import pandas as pd

from pitch9.data import CATEGORY_COLUMNS, ID, TARGET

KEYS = ["balls_before", "strikes_before"]
SENSORS = [
    "horz_break", "induced_vert_break", "rel_speed", "zone_speed",
    "spin_rate", "extension", "rel_height", "rel_side",
]
HISTORY_METRICS = [
    "break_magnitude", "break_sin", "break_cos", "speed_loss", "rel_speed",
    "spin_rate", "extension", "rel_height", "rel_side", "height_square", "side_square",
]



def summarize_trackman(path, chunksize=180_000):
    """Keep sufficient statistics for each season and count."""
    counts = []
    for chunk in pd.read_csv(path, usecols=["season", *KEYS, *SENSORS], chunksize=chunksize):
        horizontal = chunk["horz_break"]
        vertical = chunk["induced_vert_break"]
        radius = np.hypot(horizontal, vertical)
        safe_radius = radius.where(radius.gt(0))
        chunk = chunk.assign(
            break_magnitude=radius,
            break_sin=vertical.div(safe_radius),
            break_cos=horizontal.div(safe_radius),
            speed_loss=chunk["rel_speed"] - chunk["zone_speed"],
            height_square=chunk["rel_height"].pow(2),
            side_square=chunk["rel_side"].pow(2),
        )
        stats = chunk.groupby(["season", *KEYS], observed=True)[HISTORY_METRICS].agg(["sum", "count"])
        stats[("rows", "count")] = chunk.groupby(["season", *KEYS], observed=True).size()
        counts.append(stats)
    return pd.concat(counts).groupby(level=list(range(len(KEYS) + 1)), observed=True).sum().sort_index()


def historical_geometry(rows, summary):
    """Lookup each row using its own season and pre-pitch context."""
    years = summary.index.get_level_values("season")
    left = rows[["season", *KEYS]].copy()
    outputs = []
    for year, keys in left.groupby("season", sort=False):
        prior = summary.loc[years < year]
        by_context = prior.groupby(level=KEYS, observed=True).sum()
        table = pd.DataFrame(index=by_context.index)
        table["hist_n"] = by_context[("rows", "count")]
        last_season = prior.reset_index()["season"].to_numpy()
        support = pd.Series(last_season, index=prior.index).groupby(level=KEYS).max()
        table["hist_asof_season"] = support
        for name in HISTORY_METRICS:
            count = by_context[(name, "count")]
            table[f"hist_{name}"] = by_context[(name, "sum")].div(count.where(count.gt(0)))
        height_var = table.pop("hist_height_square") - table["hist_rel_height"].pow(2)
        side_var = table.pop("hist_side_square") - table["hist_rel_side"].pow(2)
        table["hist_release_spread"] = np.sqrt((height_var + side_var).clip(lower=0))
        merged = keys.join(table, on=KEYS).drop(columns=["season", *KEYS])
        match = merged["hist_asof_season"].dropna()
        if not match.lt(year).all():
            raise ValueError("A Trackman profile included current or future season data.")
        outputs.append(merged)
    result = pd.concat(outputs).reindex(rows.index)
    result["hist_n"] = np.log1p(result["hist_n"].fillna(0))
    return result.drop(columns="hist_asof_season")


def shrink_rate(rate, count, prior, strength=30.0):
    observed = count.clip(lower=0).where(rate.notna(), 0).fillna(0)
    return (observed * rate.fillna(prior) + strength * prior) / (observed + strength)


def build_features(rows, *, prior, mode="raw", trackman=None):
    """Use the archived Phase 2 feature schema and optional predefined feature blocks."""
    features = rows.drop(columns=[ID, TARGET], errors="ignore").copy()
    for name in CATEGORY_COLUMNS:
        features[name] = features[name].astype("string").fillna("<MISSING>").astype(str)
    if mode == "raw":
        return features
    if mode not in {"context", "geometry"}:
        raise ValueError(f"Unknown feature mode {mode}")

    balls, strikes = rows["balls_before"], rows["strikes_before"]
    features["count_state"] = balls.astype("Int8").astype(str) + "-" + strikes.astype("Int8").astype(str)
    features["three_balls"] = balls.eq(3).astype("int8")
    features["two_strikes"] = strikes.eq(2).astype("int8")
    features["full_count"] = (balls.eq(3) & strikes.eq(2)).astype("int8")
    features["runner_in_scoring_position"] = (rows["runner_on_2b"].eq(1) | rows["runner_on_3b"].eq(1)).astype("int8")
    features["same_hand"] = features["pitcher_hand"].eq(features["batter_hand"]).astype("int8")
    features["absolute_score_margin"] = rows["score_diff_pitcher_team"].abs()
    features["late_and_close"] = (rows["inning"].ge(7) & features["absolute_score_margin"].le(2)).astype("int8")
    for player in ("pitcher", "batter"):
        count = rows[f"asof_{player}_n"]
        rate = rows[f"asof_{player}_success_rate"]
        features[f"{player}_past_volume"] = np.log1p(count.clip(lower=0))
        features[f"{player}_smoothed_success"] = shrink_rate(rate, count, prior)
    features["pitcher_recent_delta"] = (
        rows["asof_pitcher_prev3_game_success_rate"] - features["pitcher_smoothed_success"]
    )
    mix = rows[["asof_pitcher_fastball_rate", "asof_pitcher_breaking_rate", "asof_pitcher_offspeed_rate"]]
    mix = mix.div(mix.sum(axis=1).where(mix.sum(axis=1).gt(0)), axis=0)
    features["pitch_mix_entropy"] = -mix.where(mix.gt(0)).mul(np.log(mix.where(mix.gt(0)))).sum(axis=1, min_count=1)
    if mode == "geometry":
        if trackman is None:
            raise ValueError("Provide historical Trackman statistics for geometry features.")
        features = pd.concat([features, historical_geometry(rows, trackman)], axis=1)
    return features


def categorical_names(frame):
    return frame.select_dtypes(include=["object", "string", "category"]).columns.tolist()
