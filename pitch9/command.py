"""A reproducible version of prior-season subtraction and command-related priors."""

import numpy as np
import pandas as pd

from pitch9.data import TARGET

RATE_NAMES = {
    "pitcher": ("success", "middle", "reverse", "ball", "strike"),
    "batter": ("success", "middle"),
}


def fit_snapshots(path):
    """Find the largest observed career cursor in each player-season."""
    columns = ["season"]
    for player, rates in RATE_NAMES.items():
        columns += [f"{player}_id", f"asof_{player}_n"]
        columns += [f"asof_{player}_{name}_rate" for name in rates]
    records = pd.read_csv(path, usecols=columns, dtype={"pitcher_id": "string", "batter_id": "string"})
    result = {}
    for player, rates in RATE_NAMES.items():
        key, coverage = f"{player}_id", f"asof_{player}_n"
        rate_cols = [f"asof_{player}_{name}_rate" for name in rates]
        valid = records[coverage].gt(0) & records[key].notna()
        subset = records.loc[valid, [key, "season", coverage, *rate_cols]]
        pick = subset.groupby([key, "season"], observed=True)[coverage].idxmax()
        result[player] = subset.loc[pick].sort_values("season")
    return result


def command_priors(rows, reference, snapshots, alpha=35.0):
    """Subtract strictly earlier cumulative snapshots and smooth the resulting rates."""
    columns = {}
    base_success = float(reference[TARGET].mean())
    for player, rates in RATE_NAMES.items():
        key, count_col = f"{player}_id", f"asof_{player}_n"
        past = snapshots[player]
        n_career = rows[count_col].fillna(0).clip(lower=0)
        previous_parts = []
        for year, indices in rows.groupby("season", sort=False).groups.items():
            lookup = past.loc[past["season"].lt(year)].drop_duplicates(key, keep="last").set_index(key)
            part = rows.loc[indices, [key]].join(lookup, on=key).drop(columns=[key, "season"])
            previous_parts.append(part)
        previous = pd.concat(previous_parts).reindex(rows.index)
        raw_count = previous[count_col].fillna(0)
        n_prior = raw_count.where(raw_count.le(n_career), 0)
        n_current = n_career - n_prior
        columns[f"{player}_ytd_n"] = n_current
        columns[f"{player}_ytd_reliability"] = n_current / (n_current + alpha)
        for name in rates:
            rate_col = f"asof_{player}_{name}_rate"
            fallback = base_success if name == "success" else float(reference[rate_col].mean())
            historical_rate = previous[rate_col]
            comparable = historical_rate.notna() | n_prior.eq(0)
            n_used = n_prior.where(comparable, 0)
            observed = rows[rate_col]
            effective_n = (n_career - n_used).where(observed.notna(), 0)
            career_events = (n_career * observed.fillna(0)).round()
            prior_events = (n_used * historical_rate.fillna(0)).round()
            events = (career_events - prior_events).clip(lower=0, upper=effective_n)
            columns[f"{player}_ytd_{name}"] = (events + alpha * fallback) / (effective_n + alpha)
            if name == "success":
                columns[f"{player}_ytd_minus_career"] = columns[f"{player}_ytd_{name}"] - observed
                columns[f"{player}_blend15"] = (
                    (events + 0.15 * prior_events + alpha * fallback)
                    / (effective_n + 0.15 * n_used + alpha)
                )
    columns["pitcher_clean_proxy"] = (
        (1 - columns["pitcher_ytd_middle"]) * (1 - columns["pitcher_ytd_reverse"])
    )
    return pd.DataFrame(columns, index=rows.index)
