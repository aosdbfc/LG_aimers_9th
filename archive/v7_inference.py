# script.py -- LG Aimers 9th / control_success inference (v7)
#
# Contract with the evaluation server:
#   * reads  data/  (test csv + sample_submission csv)   -- discovered, not hardcoded
#   * reads  model/ (weights + metadata)                 -- no training happens here
#   * writes output/submission.csv
#
# Design notes:
#   * no pickles  -- LightGBM native text / .npz arrays / JSON only, so the model
#     files survive the numpy 2.x (dev) -> numpy 1.26.4 (server) boundary.
#   * every row is transformed independently; no statistic is computed across
#     evaluation rows (competition rule, data_description.md section 5).
#   * no network access of any kind.
import json
import os
import sys
import time

import numpy as np
import pandas as pd

_T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "model")


def log(msg):
    print(f"[{time.time() - _T0:7.2f}s] {msg}", flush=True)


# ===========================================================================
# inlined from src/runtime.py -- identical code ran at training time
# ===========================================================================
import numpy as np
import pandas as pd

# exact duplicates proven in audit/data_quality_report.md section 3
DROP_REDUNDANT = [
    "asof_pitcher_pitchmix_n",   # == asof_pitcher_n            (100.0%)
    "run_total_before",          # == run_top + run_bot         (100.0%)
    "num_runners_on",            # == sum(runner_on_*)          (100.0%)
    "away_win_expectancy",       # == 100 - home_win_expectancy  (96.0%)
]

ID_COL = "row_id"
TARGET_COL = "control_success"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def joined_key(df, keys):
    """Stable string key for dictionary lookups. Row-independent."""
    s = df[keys[0]].astype(str)
    for k in keys[1:]:
        s = s.str.cat(df[k].astype(str), sep="|")
    return s


def _safe(df, col):
    return df[col] if col in df.columns else pd.Series(np.nan, index=df.index)


# --------------------------------------------------------------------------- #
# 1. derived features (pure arithmetic on the provided columns)
# --------------------------------------------------------------------------- #
def add_derived(df, meta):
    """Deterministic per-row transforms. `meta` supplies only training constants."""
    out = {}
    mu = meta["global_prior"]
    a_p = meta["shrink_alpha_pitcher"]
    a_b = meta["shrink_alpha_batter"]

    balls = df["balls_before"].astype(np.float64)
    strikes = df["strikes_before"].astype(np.float64)
    out["count_diff"] = balls - strikes
    out["count_state"] = balls * 3.0 + strikes
    out["two_strikes"] = (strikes == 2).astype(np.float64)
    out["three_balls"] = (balls == 3).astype(np.float64)
    out["full_count"] = ((balls == 3) & (strikes == 2)).astype(np.float64)
    out["pitcher_ahead"] = (strikes > balls).astype(np.float64)

    ph = df["pitcher_hand"].astype(np.float64)
    bh = df["batter_hand"].astype(np.float64)
    out["platoon"] = ph * 2.0 + bh
    out["same_hand"] = (ph == bh).astype(np.float64)

    # reliability-aware shrinkage of the organiser's career rates.
    # audit/eda_report.md section 6.2: raw asof rates are over-dispersed
    # (regression slope ~0.63), so shrink toward the training prior.
    n_p = df["asof_pitcher_n"].astype(np.float64)
    r_p = df["asof_pitcher_success_rate"].astype(np.float64)
    out["pitcher_rate_shrunk"] = (n_p * r_p.fillna(mu) + a_p * mu) / (n_p + a_p)
    n_b = df["asof_batter_n"].astype(np.float64)
    r_b = df["asof_batter_success_rate"].astype(np.float64)
    out["batter_rate_shrunk"] = (n_b * r_b.fillna(mu) + a_b * mu) / (n_b + a_b)

    out["log_pitcher_n"] = np.log1p(n_p)
    out["log_batter_n"] = np.log1p(n_b)

    # recent form relative to career level
    out["form_d1"] = df["asof_pitcher_prev1_game_success_rate"] - r_p
    out["form_d3"] = df["asof_pitcher_prev3_game_success_rate"] - r_p
    out["form_d5"] = df["asof_pitcher_prev5_game_success_rate"] - r_p
    out["form_mid_d5"] = (df["asof_pitcher_prev5_game_middle_rate"]
                          - df["asof_pitcher_middle_rate"])

    out["inning_late"] = (df["inning"] >= 7).astype(np.float64)
    sd = df["score_diff_pitcher_team"].astype(np.float64)
    out["score_abs"] = sd.abs()
    out["blowout"] = (sd.abs() >= 5).astype(np.float64)
    out["scoring_position"] = ((df["runner_on_2b"] == 1) | (df["runner_on_3b"] == 1)).astype(np.float64)
    out["bases_loaded"] = ((df["runner_on_1b"] == 1) & (df["runner_on_2b"] == 1)
                           & (df["runner_on_3b"] == 1)).astype(np.float64)
    out["n_runners"] = (df["runner_on_1b"] + df["runner_on_2b"] + df["runner_on_3b"]).astype(np.float64)

    return pd.DataFrame(out, index=df.index)


# --------------------------------------------------------------------------- #
# 2. target-encoding lookups (tables are built from TRAIN ONLY, see features.py)
# --------------------------------------------------------------------------- #
def apply_te(df, meta):
    """Look up prior-season target statistics. Pure row-wise dictionary lookup.

    The tables were built from training data only; the eval rows never contribute
    to them, so this cannot leak across test rows.
    """
    out = {}
    for spec in meta["te_specs"]:
        name, keys, alpha = spec["name"], spec["keys"], spec["alpha"]
        prior = spec["prior"]
        table = spec["table"]
        k = joined_key(df, keys)
        stats = k.map(table)                       # -> list [sum, count] or NaN
        miss = stats.isna()
        arr = np.full((len(df), 2), np.nan, dtype=np.float64)
        if (~miss).any():
            arr[~miss.values] = np.array([v for v in stats[~miss].to_list()], dtype=np.float64)
        s, c = arr[:, 0], arr[:, 1]
        rate = (np.where(np.isnan(s), 0.0, s) + alpha * prior) / (np.where(np.isnan(c), 0.0, c) + alpha)
        out[name] = rate
        out[name + "_n"] = np.where(np.isnan(c), 0.0, c)
    return pd.DataFrame(out, index=df.index)


# --------------------------------------------------------------------------- #
# 2b. year-to-date decomposition of the organiser's cumulative asof_* columns
# --------------------------------------------------------------------------- #
def ytd_columns(prefix, n_row, rate_rows, rate_names, n_prior, s_prior, alphas, prior_mu):
    """Split a career-cumulative statistic into its current-season component.

    asof_n * asof_rate is the exact count of past successes over the pitcher's whole
    career-to-date; subtracting the totals accumulated over completed seasons leaves
    the current season's record.  Everything here is a function of THIS row plus
    training-set constants -- no other evaluation row is read.
    """
    out = {}
    n_ytd = np.maximum(n_row - n_prior, 0.0)
    out[f"{prefix}_ytd_n"] = n_ytd
    out[f"{prefix}_prior_n"] = n_prior
    out[f"{prefix}_ytd_frac"] = n_ytd / np.maximum(n_row, 1.0)

    for j, name in enumerate(rate_names):
        r = rate_rows[j]
        s_row = np.round(n_row * np.nan_to_num(r, nan=0.0))
        s_ytd = np.maximum(s_row - s_prior[j], 0.0)
        a = alphas[j]
        out[f"{prefix}_ytd_{name}"] = (s_ytd + a * prior_mu[j]) / (n_ytd + a)
        if j == 0:                                  # success rate: extra contrasts
            out[f"{prefix}_prior_rate"] = (s_prior[j] + a * prior_mu[j]) / (n_prior + a)
            out[f"{prefix}_ytd_minus_career"] = out[f"{prefix}_ytd_{name}"] - np.nan_to_num(
                r, nan=prior_mu[j])
            out[f"{prefix}_ytd_minus_prior"] = (out[f"{prefix}_ytd_{name}"]
                                                - out[f"{prefix}_prior_rate"])
            # explicit posterior blends of the completed-seasons record and the
            # current-season record, so the trees do not have to rediscover the
            # shrinkage rule by splitting on the sample sizes.
            for wp in (0.15, 0.5):
                out[f"{prefix}_blend{int(wp * 100)}"] = (
                    (s_ytd + wp * s_prior[j] + a * prior_mu[j])
                    / (n_ytd + wp * n_prior + a))
            out[f"{prefix}_ytd_reliab"] = n_ytd / (n_ytd + 300.0)
    return out


def command_index(out, prefix, coefs=None):
    """Lower-variance estimate of a pitcher's command, from the target's own structure.

    Differencing the cumulative asof_* columns recovers each training pitch's outcome
    flags, and they show that control_success is 0 whenever the pitch was a
    middle-course pitch OR an intent-reversed one:

        P(success | middle)  = 0.0000      P(success | reverse) = 0.0000
        P(success | neither) = 0.7990

    and the two failure modes are almost exactly independent:
        P(not middle) * P(not reverse) = 0.8504 * 0.7710 = 0.6557
        P(not middle AND not reverse)                    = 0.6555

    So (1 - middle_rate) * (1 - reverse_rate) estimates the same quantity as the
    success rate but from two lower-variance binomials: standard error 0.360/sqrt(n)
    against 0.500/sqrt(n) for the success rate itself, i.e. ~28% tighter.  Since the
    pitcher-skill ceiling is ~810 fold LB and estimation noise is what keeps us away
    from it, a better estimator is worth more here than a better model.
    """
    mid = out.get(f"{prefix}_ytd_mid")
    rev = out.get(f"{prefix}_ytd_rev")
    if mid is not None and rev is not None:
        out[f"{prefix}_ytd_clean"] = (1.0 - mid) * (1.0 - rev)
        out[f"{prefix}_ytd_clean_x"] = out[f"{prefix}_ytd_clean"] - out[f"{prefix}_ytd_succ"]
    elif mid is not None:
        out[f"{prefix}_ytd_clean"] = 1.0 - mid
        out[f"{prefix}_ytd_clean_x"] = out[f"{prefix}_ytd_clean"] - out[f"{prefix}_ytd_succ"]

    if coefs:
        # least-squares blend of every year-to-date outcome rate, fitted on training
        # pitcher-seasons to predict the NEXT season's success rate
        z = np.full_like(out[f"{prefix}_ytd_succ"], float(coefs.get("_intercept", 0.0)))
        for name, c in coefs.items():
            if name == "_intercept":
                continue
            v = out.get(f"{prefix}_ytd_{name}")
            if v is not None:
                z = z + float(c) * v
        out[f"{prefix}_cmd"] = z
        out[f"{prefix}_cmd_x"] = z - out[f"{prefix}_ytd_succ"]
    return out


def ytd_contrasts(df, out):
    """Recent-form contrasts measured against THIS season rather than the career.

    The organiser ships prev-1/3/5-game rates; comparing them to the career rate mixes
    in the 2019 high-rate era, while comparing them to the year-to-date rate is a
    like-for-like "is he sharper than usual right now" signal.
    """
    base = out.get("p_ytd_succ")
    if base is None:
        return out
    for k in (1, 3, 5):
        c = f"asof_pitcher_prev{k}_game_success_rate"
        if c in df.columns:
            out[f"p_prev{k}_minus_ytd"] = df[c].to_numpy(dtype=np.float64) - base
    m = "asof_pitcher_prev5_game_middle_rate"
    if m in df.columns and "p_ytd_mid" in out:
        out["p_prev5mid_minus_ytd"] = df[m].to_numpy(dtype=np.float64) - out["p_ytd_mid"]
    return out


def apply_ytd(df, meta):
    out = {}
    for prefix, spec in meta["ytd_specs"].items():
        key = spec["key"]
        n_col = spec["n_col"]
        rate_cols = spec["rate_cols"]
        names = spec["rate_names"]
        alphas = spec["alphas"]
        prior_mu = spec["prior_mu"]
        table = spec["table"]

        k = df[key].astype(str)
        got = k.map(table)
        width = 1 + len(rate_cols)
        arr = np.zeros((len(df), width), dtype=np.float64)
        hit = got.notna()
        if hit.any():
            arr[hit.values] = np.array([v for v in got[hit].to_list()], dtype=np.float64)

        n_row = df[n_col].to_numpy(dtype=np.float64)
        rate_rows = [df[c].to_numpy(dtype=np.float64) for c in rate_cols]
        out.update(ytd_columns(prefix, n_row, rate_rows, names,
                               arr[:, 0], [arr[:, j + 1] for j in range(len(rate_cols))],
                               alphas, prior_mu))
    for prefix in meta.get("cmd_prefixes", []):
        out = command_index(out, prefix, meta.get("cmd_coefs", {}).get(prefix))
    if meta.get("use_ytd_contrasts", False):
        out = ytd_contrasts(df, out)
    return pd.DataFrame(out, index=df.index)


# --------------------------------------------------------------------------- #
# 2c. per-player static tables (Trackman physics, role, control variability)
# --------------------------------------------------------------------------- #
def with_context_cols(df):
    """Row-wise lookup keys for the situational tables.

    `cnt_bucket` and `on_base` are functions of THIS row's own pre-pitch columns only --
    no ordering, no grouping, no other row is touched.  They exist because the
    situational tables are keyed on them; they never become features themselves.
    """
    b = df["balls_before"].to_numpy(dtype=np.int64)
    s = df["strikes_before"].to_numpy(dtype=np.int64)
    inn = df["inning"].to_numpy(dtype=np.int64)
    need = {
        # 0 = pitcher ahead, 1 = even, 2 = pitcher behind
        "cnt_bucket": np.where(b > s, 2, np.where(b < s, 0, 1)),
        "cnt_exact": b * 3 + s,
        "on_base": ((df["runner_on_1b"].to_numpy(dtype=np.int64)
                     + df["runner_on_2b"].to_numpy(dtype=np.int64)
                     + df["runner_on_3b"].to_numpy(dtype=np.int64)) > 0).astype(np.int64),
        # early / middle / late, the usual starter-reliever fatigue bands
        "inn_bucket": np.where(inn <= 3, 0, np.where(inn <= 6, 1, 2)),
        # count x batter handedness: the axis the pitcher embedding factorises over.
        # Handedness is encoded 1/2 here, not "L"/"R".
        "emb_ctx": (b * 6 + s * 2
                    + (df["batter_hand"].to_numpy(dtype=np.int64) == 2).astype(np.int64)),
    }
    need = {k: v for k, v in need.items() if k not in df.columns}
    return df.assign(**need) if need else df


def apply_static(df, meta):
    """Plain dictionary lookup keyed by the row's own columns.

    Tables are built from TRAINING seasons only, so an evaluation row sees exactly
    what a 2025 row could legitimately know: everything through 2024, nothing about
    2025 and nothing about any other evaluation row.  `key` may be a single column or
    a list, in which case the lookup key is the joined string.
    """
    out = {}
    for spec in meta["static_specs"]:
        key, cols, table = spec["key"], spec["cols"], spec["table"]
        keys = key if isinstance(key, list) else [key]
        got = joined_key(df, keys).map(table)
        arr = np.full((len(df), len(cols)), np.nan, dtype=np.float64)
        hit = got.notna()
        if hit.any():
            arr[hit.values] = np.array(got[hit].to_list(), dtype=np.float64)
        for j, c in enumerate(cols):
            out[c] = arr[:, j]
    return pd.DataFrame(out, index=df.index)


def add_cross_features(X, meta):
    """Combine the year-to-date block with the historical pitch-type tables.

    The tables can only be built from completed seasons, which makes them stale (80%
    coverage, and a pitcher's level drifts).  But the CURRENT season already gives us
    his overall command (`p_ytd_succ`) and his overall mix (`p_ytd_fb/br/off`).  What
    the current season cannot give is the split by pitch type, because asof_* is not
    decomposable that way.

    So take the level from this season and only the SHAPE from history:

        command(type)  =  p_ytd_succ + (historical command for that type - his overall)
        mix(type)      =  p_ytd_mix  + (this count's mix            - his overall mix)
        E[success]     =  sum_t mix(t) * command(t)

    which inherits the year-to-date block's drift-immunity instead of fighting it.
    """
    if not meta.get("use_pitch_mix", False):
        return X
    need = ["cmd_all", "cmd_fb", "cmd_br", "cmd_os", "mix_fb", "mix_br", "mix_os",
            "n_fb_cmd", "n_br_cmd", "n_os_cmd", "p_ytd_succ"]
    if any(c not in X.columns for c in need):
        return X

    g = {t: X[f"cmd_{t}"].to_numpy(np.float64) - X["cmd_all"].to_numpy(np.float64)
         for t in ("fb", "br", "os")}
    base = X["p_ytd_succ"].to_numpy(np.float64)

    n = {t: X[f"n_{t}_cmd"].to_numpy(np.float64) for t in ("fb", "br", "os")}
    ntot = n["fb"] + n["br"] + n["os"]
    with np.errstate(invalid="ignore", divide="ignore"):
        prior_mix = {t: n[t] / np.where(ntot > 0, ntot, np.nan) for t in ("fb", "br", "os")}
        ctx = {t: X[f"mix_{t}"].to_numpy(np.float64) for t in ("fb", "br", "os")}
        ctot = ctx["fb"] + ctx["br"] + ctx["os"]
        ctx = {t: ctx[t] / np.where(ctot > 0, ctot, np.nan) for t in ("fb", "br", "os")}

    ytd_mix = {}
    for t, col in (("fb", "p_ytd_fb"), ("br", "p_ytd_br"), ("os", "p_ytd_off")):
        ytd_mix[t] = X[col].to_numpy(np.float64) if col in X.columns else prior_mix[t]

    mix_now, cmd_now = {}, {}
    for t in ("fb", "br", "os"):
        mix_now[t] = np.clip(ytd_mix[t] + (ctx[t] - prior_mix[t]), 0.0, 1.0)
        cmd_now[t] = base + g[t]
    s = mix_now["fb"] + mix_now["br"] + mix_now["os"]
    with np.errstate(invalid="ignore", divide="ignore"):
        for t in ("fb", "br", "os"):
            mix_now[t] = mix_now[t] / np.where(s > 0, s, np.nan)

    exp_now = sum(mix_now[t] * cmd_now[t] for t in ("fb", "br", "os"))
    X = X.copy()
    X["exp_cmd_now"] = exp_now
    X["exp_cmd_now_x"] = exp_now - base
    X["mix_now_fb"] = mix_now["fb"]
    X["mix_now_br"] = mix_now["br"]
    X["mix_shift_br"] = ctx["br"] - prior_mix["br"]
    X["cmd_gap_br"] = g["br"]
    X["cmd_gap_fb"] = g["fb"]
    return X


def add_situational(X, meta):
    """Anchor the situational GAPS onto the current season's level.

    The tables store gaps against the pitcher's own overall command, so a pitcher with
    no history in a slice contributes exactly zero and falls back on his own number.
    Adding them to `p_ytd_succ` -- this season's level -- is the round-4 anchoring that
    turned the pitch-mix block from a rejected feature into +6.2 on the leaderboard.

        command(situation) = p_ytd_succ + (that slice's gap)

    For the handedness x type block the two gaps compose, and the pitch-type mix that
    the row's own count implies converts it into an expectation:

        E[success] = sum_t P(type=t | pitcher, count, hand)
                     * (p_ytd_succ + hand gap + type-within-hand gap)
    """
    if not meta.get("use_situational", False) or "p_ytd_succ" not in X.columns:
        return X
    X = X.copy()
    base = X["p_ytd_succ"].to_numpy(np.float64)

    total = np.zeros(len(X), dtype=np.float64)
    seen = False
    for name in ("hand", "cnt", "base", "cntx", "hc", "gt", "inn", "bh"):
        col = f"{name}_gap"
        if col not in X.columns:
            continue
        gap = np.nan_to_num(X[col].to_numpy(np.float64))
        X[f"{name}_now"] = base + gap
        total += gap
        seen = True
    if seen:
        X["sit_gap_sum"] = total
        X["sit_now"] = base + total

    need = ["ht_hand_gap", "ht_gap_fb", "ht_gap_br", "ht_gap_os",
            "mix_now_fb", "mix_now_br"]
    if all(c in X.columns for c in need):
        mfb = X["mix_now_fb"].to_numpy(np.float64)
        mbr = X["mix_now_br"].to_numpy(np.float64)
        mos = np.clip(1.0 - mfb - mbr, 0.0, 1.0)
        hg = np.nan_to_num(X["ht_hand_gap"].to_numpy(np.float64))
        tg = (mfb * np.nan_to_num(X["ht_gap_fb"].to_numpy(np.float64))
              + mbr * np.nan_to_num(X["ht_gap_br"].to_numpy(np.float64))
              + mos * np.nan_to_num(X["ht_gap_os"].to_numpy(np.float64)))
        exp_h = base + hg + tg
        X["exp_cmd_hand_now"] = exp_h
        X["exp_cmd_hand_x"] = hg + tg
        if "exp_cmd_now" in X.columns:
            X["exp_hand_minus_now"] = exp_h - X["exp_cmd_now"].to_numpy(np.float64)
    return X


def add_embed_features(X, meta):
    """Reconstruct this row's contextual command deviation from the low-rank fit.

        deviation(pitcher, context) ~ sum_k  u[pitcher, k] * v[context, k]

    Round 6 estimated each (pitcher, count) cell on its own and the block lost real
    points -- those cells have season-to-season stability +0.099, i.e. noise.  The
    factorisation does not estimate cells independently: a pitcher's profile in a
    context he has barely faced comes from the global context factors and his own
    loadings, fitted across every context at once.  Measured, that lifts next-season
    cell prediction from +0.21 (raw cell) to +0.29 (rank 4).

    The dot product is the point -- loadings and factors on their own are just numbers,
    and a tree cannot multiply two of its own features together.
    """
    if not meta.get("use_embed", False):
        return X
    k = int(meta.get("embed_rank", 0))
    lc = [f"emb{j}" for j in range(k)]
    fc = [f"ctxf{j}" for j in range(k)]
    if not all(c in X.columns for c in lc + fc):
        return X
    X = X.copy()
    fit = np.zeros(len(X), dtype=np.float64)
    for a, b in zip(lc, fc):
        fit += np.nan_to_num(X[a].to_numpy(np.float64)) * np.nan_to_num(X[b].to_numpy(np.float64))
    X["emb_fit"] = fit
    if "p_ytd_succ" in X.columns:
        # anchored the same way every other historical block is: level from this season,
        # shape from the factorisation
        X["emb_now"] = X["p_ytd_succ"].to_numpy(np.float64) + fit
    return X


def pitch_mix_expectation(out):
    """E[command] under the pitch mix this pitcher actually throws in this situation.

    Baseball mechanism, and the one the lecture deck's own example describes
    ("in this count he throws the slider 80%"):

        count / batter  ->  which pitch he chooses  ->  how well he commands THAT pitch

    Measured on the recovered per-pitch types: fastball control 0.5451, breaking 0.4903,
    offspeed 0.5135 -- a 0.055 spread, wider than the entire count effect (0.034).  And
    selection swings hard with the count: the fastball share runs from 0.94 on 3-0 down
    to 0.43 on 1-2.  Knowing the actual type would be worth fold LB 1411 against 898 for
    pitcher identity alone, but it is a post-pitch fact; the mix probability is not.

        E[success] = sum_t P(type = t | pitcher, count, batter hand) * command(pitcher, t)
    """
    need = ("mix_fb", "mix_br", "mix_os", "cmd_fb", "cmd_br", "cmd_os")
    if any(k not in out for k in need):
        return out
    tot = out["mix_fb"] + out["mix_br"] + out["mix_os"]
    with np.errstate(invalid="ignore", divide="ignore"):
        fb = out["mix_fb"] / tot
        br = out["mix_br"] / tot
        os_ = out["mix_os"] / tot
        out["exp_cmd"] = fb * out["cmd_fb"] + br * out["cmd_br"] + os_ * out["cmd_os"]
        base = (out["cmd_fb"] * out.get("share_fb", fb) if False else None)
    _ = base
    # how much this situation's mix helps or hurts relative to the pitcher's own average
    if "cmd_all" in out:
        out["exp_cmd_x"] = out["exp_cmd"] - out["cmd_all"]
    out["cmd_gap_fb_br"] = out["cmd_fb"] - out["cmd_br"]
    out["mix_fb_ctx"] = fb
    out["mix_br_ctx"] = br
    return out


# --------------------------------------------------------------------------- #
# 3. categorical encoding
# --------------------------------------------------------------------------- #
def encode_categoricals(df, meta):
    """Map categories to the integer codes learned at training time.

    Unseen categories -> -1.  LightGBM treats negative categorical values as
    'missing category', which is exactly the desired behaviour for 2025 rookies
    (audit/data_quality_report.md section 5).
    """
    out = {}
    for col, mapping in meta["cat_maps"].items():
        codes = df[col].astype(str).map(mapping)
        out[col] = codes.fillna(-1).astype(np.float64).values
    return pd.DataFrame(out, index=df.index)


# --------------------------------------------------------------------------- #
# 4. full matrix assembly
# --------------------------------------------------------------------------- #
def apply_cmd_pca(X, spec):
    """Replace the 24-column command/mix block with its `k` principal components.

    The rotation is a constant fitted on training rows and stored in meta.json, so this is
    a fixed matrix multiply on the row's own columns -- no other evaluation row is touched
    and the result is identical for a lone row and for the full file.

    Measured at k = 6: fold 2024 +4.8 / +4.1 and fold 2023 +3.5 / +8.2 (refit / shipped
    calibration), with the feature count going 133 -> 115.  Keeping the raw columns AND
    adding the components instead scores -0.4 / -0.8, which is the dimension penalty that
    cost 39.4 when `rt_*` was added as 16 extra columns.
    """
    if not spec:
        return X
    cols = [c for c in spec["cols"] if c in X.columns]
    if len(cols) != len(spec["cols"]):
        raise ValueError(f"cmd_pca 대상 열 누락: {set(spec['cols']) - set(cols)}")
    A = X[cols].to_numpy(np.float64)
    A = np.where(np.isfinite(A), A, np.asarray(spec["impute"], dtype=np.float64))
    Z = ((A - np.asarray(spec["mu"])) / np.asarray(spec["sd"])) @ np.asarray(spec["W"])
    X = X.drop(columns=cols)
    for j in range(int(spec["k"])):
        X[f"cmdpc{j}"] = Z[:, j]
    return X


def build_matrix(df, meta):
    """Return (X, feature_names) exactly as the model was trained on."""
    parts = []

    passthrough = meta["passthrough_cols"]
    missing = [c for c in passthrough if c not in df.columns]
    if missing:
        raise ValueError(f"입력 데이터에 필수 컬럼이 없습니다: {missing}")
    parts.append(df[passthrough].astype(np.float64))

    if meta["cat_maps"]:
        parts.append(encode_categoricals(df, meta))
    if meta.get("use_derived", False):
        parts.append(add_derived(df, meta))
    if meta.get("ytd_specs"):
        parts.append(apply_ytd(df, meta))
    if meta.get("static_specs"):
        st = apply_static(with_context_cols(df), meta)
        if meta.get("use_pitch_mix", False):
            st = pd.DataFrame(pitch_mix_expectation({c: st[c].to_numpy() for c in st.columns}),
                              index=df.index)
        parts.append(st)
    if meta.get("te_specs"):
        parts.append(apply_te(df, meta))

    X = add_embed_features(
        add_situational(add_cross_features(pd.concat(parts, axis=1), meta), meta), meta)
    X = apply_cmd_pca(X, meta.get("cmd_pca"))
    names = meta["feature_names"]
    extra = [c for c in X.columns if c not in names]
    if extra:
        X = X.drop(columns=extra)
    absent = [c for c in names if c not in X.columns]
    if absent:
        raise ValueError(f"피처 생성 실패, 누락된 피처: {absent}")
    X = X[names]                                   # enforce training column order

    A = X.to_numpy(dtype=np.float64, copy=True)
    A[~np.isfinite(A)] = np.nan                    # inf -> NaN; LightGBM handles NaN natively
    return A, names


def impute_matrix(A, meta):
    """Median imputation for models that cannot consume NaN (forest, logistic)."""
    med = np.asarray(meta["impute_values"], dtype=np.float64)
    B = A.copy()
    idx = np.where(np.isnan(B))
    B[idx] = np.take(med, idx[1])
    return B


# --------------------------------------------------------------------------- #
# 5. version-neutral model runtimes
# --------------------------------------------------------------------------- #
def predict_forest(X, forest):
    """Vectorised inference for a scikit-learn forest exported to plain arrays.

    Avoids unpickling sklearn estimators, which is unsafe across the
    numpy 2.x (dev) -> numpy 1.26.4 (eval server) boundary.
    """
    n = X.shape[0]
    total = np.zeros(n, dtype=np.float64)
    rows = np.arange(n)
    for t in forest:
        feat = t["feature"]
        thr = t["threshold"]
        left = t["left"]
        right = t["right"]
        val = t["value"]
        node = np.zeros(n, dtype=np.int64)
        for _ in range(int(t["max_depth"]) + 2):
            f = feat[node]
            internal = f >= 0
            if not internal.any():
                break
            fi = np.where(internal, f, 0)
            xv = X[rows, fi]
            go_left = xv <= thr[node]
            nxt = np.where(go_left, left[node], right[node])
            node = np.where(internal, nxt, node)
        total += val[node]
    return total / float(len(forest))


def predict_logistic(X, coef, intercept, mean, scale):
    Z = (X - mean) / scale
    Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
    return _sigmoid(Z @ coef + intercept)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def _logit(p, eps=1e-6):
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


# --------------------------------------------------------------------------- #
# 6. calibration (all parameters are plain floats / arrays fitted on TRAIN folds)
# --------------------------------------------------------------------------- #
def combine_predictions(by_role, meta):
    """Turn per-role model predictions into one probability.

    "flat" alone reproduces the round-4 behaviour.  The factorised path uses the
    identity that falls out of the target's definition (audit/target_definition.md):
    control_success is exactly 0 whenever the pitch was a middle-course or an
    intent-reversed one, so with clean = (not middle and not reverse),

        E[success|x] = P(clean|x) * E[success|x, clean]

    and inside the clean set the outcome hinges on whether it was a ball
    (0.9405 against 0.5910), which is worth splitting again:

        E[success|x, clean] = P(not ball|x,clean)*g1(x) + P(ball|x,clean)*g0(x)

    No independence assumption is involved -- success is 0 off the clean set, so the
    first factorisation is an identity and the second is the law of total expectation.
    """
    comb = meta.get("combine", {"kind": "flat"})
    flat = _avg(by_role.get("flat"))
    if comb.get("kind") != "factorised":
        return flat

    # An L2-objective LightGBM predicts the probability directly and is not bounded by
    # a sigmoid, so a role can come back slightly outside [0,1].  Clamp each factor
    # before multiplying -- a -0.001 leaking through the product flips the sign of the
    # whole prediction.
    clean = np.clip(_avg(by_role["clean"]), 0.0, 1.0)
    nball = np.clip(_avg(by_role["nball"]), 0.0, 1.0)
    g1 = np.clip(_avg(by_role["g1"]), 0.0, 1.0)
    g0 = np.clip(_avg(by_role["g0"]), 0.0, 1.0)
    fact = clean * (nball * g1 + (1.0 - nball) * g0)

    a = float(comb.get("alpha", 1.0))
    out = fact if flat is None else a * fact + (1.0 - a) * flat

    # Optional CatBoost arm.  It is blended at the very end, against the finished
    # LightGBM prediction, because its diversity comes from a different treatment of
    # the categoricals rather than from a different target factorisation.
    cw = float(comb.get("cat_weight", 0.0))
    if cw > 0.0:
        cat = _avg(by_role.get("cat"))
        if cat is None:
            raise ValueError("cat_weight가 설정됐는데 'cat' 역할의 모델이 없습니다")
        time_cat = _avg(by_role.get("cat_time"))
        tw = float(comb.get("cat_time_weight", 0.0))
        if tw > 0.0:
            if time_cat is None:
                raise ValueError("cat_time_weight가 설정됐는데 'cat_time' 모델이 없습니다")
            cat = (1.0 - tw) * cat + tw * np.clip(time_cat, 0.0, 1.0)
        out = (1.0 - cw) * out + cw * np.clip(cat, 0.0, 1.0)

    # Optional neural arm, blended last against the finished tree prediction for the same
    # reason CatBoost is: its diversity comes from being a different function, not from a
    # different factorisation of the target.  Measured at weight 0.20: fold 2024 +6.4 over
    # the shipped blend, fold 2023 +48.6.
    nw = float(comb.get("nn_weight", 0.0))
    if nw > 0.0:
        nn = _avg(by_role.get("nn"))
        if nn is None:
            raise ValueError("nn_weight가 설정됐는데 'nn' 역할의 모델이 없습니다")
        out = (1.0 - nw) * out + nw * np.clip(nn, 0.0, 1.0)
    ow = float(comb.get("time_outer_weight", 0.0))
    if ow > 0.0:
        time_cat = _avg(by_role.get("cat_time"))
        if time_cat is None:
            raise ValueError("time_outer_weight가 설정됐는데 'cat_time' 모델이 없습니다")
        out = (1.0 - ow) * out + ow * np.clip(time_cat, 0.0, 1.0)
    return np.clip(out, 1e-6, 1 - 1e-6)


def _avg(preds):
    if not preds:
        return None
    return np.mean(np.column_stack(preds), axis=1)


def apply_calibration(p, cal):
    """Element-wise probability post-processing. Row-independent by construction.

    Order: isotonic/platt -> logit drift shift -> prior shrinkage -> clip.
    Every parameter was fitted on training-fold data only; none of them is
    derived from the evaluation set (competition rule section 5).
    """
    p = np.asarray(p, dtype=np.float64)

    kind = cal.get("kind", "none")
    if kind == "platt":
        p = _sigmoid(cal["a"] * _logit(p) + cal["b"])
    elif kind == "slope":
        # Rotate the logits about a FIXED stored centre, so the spread parameter and the
        # drift shift stay independent.  Plain Platt couples them -- changing `a` moves
        # the mean, which then needs `b` re-solved, and two versions differing "only in
        # a" would in fact differ in level too.
        #
        # Why a != 1 at all: the factorised arm multiplies three separately estimated
        # probabilities, and a product of noisy factors is biased toward zero; on top of
        # that the package averages seven LightGBM seeds and three CatBoost seeds, and
        # averaging shrinks spread.  Both under-disperse the prediction while barely
        # moving its mean, which is exactly the error a shift cannot reach.
        #
        # `centre` is a constant fitted offline on training folds -- never a statistic
        # of the evaluation set (competition rule section 5).
        z0 = float(cal.get("centre", 0.0))
        p = _sigmoid(z0 + float(cal["a"]) * (_logit(p) - z0))
    elif kind == "isotonic":
        xs = np.asarray(cal["x"], dtype=np.float64)
        ys = np.asarray(cal["y"], dtype=np.float64)
        p = np.interp(p, xs, ys)

    delta = float(cal.get("logit_shift", 0.0))
    if delta != 0.0:
        p = _sigmoid(_logit(p) + delta)

    lam = float(cal.get("shrink_lambda", 0.0))
    if lam > 0.0:
        p = (1.0 - lam) * p + lam * float(cal["shrink_target"])

    lo = float(cal.get("clip_lo", 0.0))
    hi = float(cal.get("clip_hi", 1.0))
    return np.clip(p, lo, hi)


def apply_group_calibration(p, df, cal):
    """Optional per-`game_type` calibration.

    audit/eda_report.md section 3: the Futures ('F') league changed regime in 2023,
    so its probability level must be corrected separately from the first team ('R').
    Rows are still transformed independently of one another.
    """
    out = apply_calibration(p, cal["default"])
    for gval, sub in cal.get("by_game_type", {}).items():
        m = (df["game_type"].astype(str) == str(gval)).values
        if m.any():
            out[m] = apply_calibration(p[m], sub)

    # Per-count-leverage intercept.  One global shift cannot fix a level that is off in
    # OPPOSITE directions between groups, and the residual splits cleanly on whether the
    # pitcher is ahead: fitted on fold 2024 the offsets are +0.021 / -0.004 / -0.015 and
    # on fold 2023 +0.014 / +0.006 / -0.024, correlation 0.863, and each fold's offsets
    # score positive on the OTHER fold (+3.8 and +2.8).  The finer 12-count version does
    # not survive that test (self +12.5, transfer -6.8), so it stays at three levels.
    #
    # This is not isotonic returning.  Isotonic died on extrapolation -- 2023's predicted
    # range failed to cover 2024's and it flattened onto the endpoints.  A logit-scale
    # intercept has no endpoints and cannot extrapolate.
    seg = cal.get("cnt_offsets")
    if seg:
        b = df["balls_before"].to_numpy(dtype=np.int64)
        s = df["strikes_before"].to_numpy(dtype=np.int64)
        bucket = np.where(b > s, 2, np.where(b < s, 0, 1))
        off = np.array([float(seg.get(str(k), seg.get(k, 0.0))) for k in (0, 1, 2)])
        d0 = cal["default"]
        out = np.clip(_sigmoid(_logit(out) + off[bucket]),
                      float(d0.get("clip_lo", 0.0)), float(d0.get("clip_hi", 1.0)))
    return out

# ===========================================================================
# end of inlined runtime
# ===========================================================================


# --------------------------------------------------------------------------- #
# data discovery
# --------------------------------------------------------------------------- #
def find_data_dir():
    cands = []
    for base in (HERE, os.getcwd(), os.path.dirname(HERE)):
        cands.append(os.path.join(base, "data"))
        cands.append(base)
    for p in cands:
        if os.path.isdir(p) and any(f.lower().endswith(".csv") for f in os.listdir(p)):
            return p
    raise FileNotFoundError(f"CSV를 담은 data 디렉터리를 찾지 못했습니다. 탐색 경로: {cands}")


def classify_csvs(data_dir):
    """Identify the test file and the sample submission by their HEADER, not by name."""
    test_path = sample_path = None
    for fn in sorted(os.listdir(data_dir)):
        if not fn.lower().endswith(".csv"):
            continue
        path = os.path.join(data_dir, fn)
        try:
            cols = list(pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns)
        except Exception as exc:
            log(f"  건너뜀 {fn}: 헤더를 읽을 수 없음 ({exc})")
            continue
        if ID_COL not in cols:
            continue
        if len(cols) == 2 and TARGET_COL in cols:
            sample_path = sample_path or path
        elif TARGET_COL not in cols and len(cols) > 2:
            if test_path is None or "test" in fn.lower():
                if test_path is None or "test" not in os.path.basename(test_path).lower():
                    test_path = path
    if test_path is None:
        raise FileNotFoundError(
            f"{data_dir} 안에서 test 데이터를 찾지 못했습니다. "
            f"(조건: '{ID_COL}' 포함, '{TARGET_COL}' 미포함, 컬럼 3개 이상)")
    return test_path, sample_path


def resolve_output_dir(data_dir):
    root = os.path.dirname(os.path.abspath(data_dir))
    for cand in (os.path.join(root, "output"), os.path.join(HERE, "output"),
                 os.path.join(os.getcwd(), "output")):
        if os.path.isdir(cand):
            return cand
    out = os.path.join(root, "output")
    os.makedirs(out, exist_ok=True)
    return out


# --------------------------------------------------------------------------- #
# model loading / prediction
# --------------------------------------------------------------------------- #
def load_forest_npz(path):
    z = np.load(path)
    n = int(z["n_trees"][0])
    return [{"feature": z[f"t{i}_feature"], "threshold": z[f"t{i}_threshold"],
             "left": z[f"t{i}_left"], "right": z[f"t{i}_right"],
             "value": z[f"t{i}_value"], "max_depth": int(z[f"t{i}_max_depth"][0])}
            for i in range(n)]


def _ndtri(u):
    """Inverse normal CDF, Acklam's rational approximation (~1e-9).  Inlined so the
    package needs nothing but numpy -- scipy is not in requirements.txt."""
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    u = np.clip(u, 1e-12, 1 - 1e-12)
    lo, hi = u < 0.02425, u > 1 - 0.02425
    mid = ~(lo | hi)
    out = np.empty_like(u)
    q = np.sqrt(-2 * np.log(u[lo]))
    out[lo] = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
              ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = np.sqrt(-2 * np.log(1 - u[hi]))
    out[hi] = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = u[mid] - 0.5
    r = q * q
    out[mid] = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
               (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
    return out


def predict_mlp(X, d):
    """Forward pass of an exported entity-embedding MLP.

    Level 0 of every embedding table means 'unseen or missing' and its row is held at
    zero during training, so a 2025 debutant contributes no identity term instead of
    borrowing someone else's.
    """
    num, emb = d["num"], d["emb"]
    if "knots" in d.files:
        knots = d["knots"]
        grid = np.linspace(0.0, 1.0, knots.shape[1])
        Z = np.empty((len(X), len(num)), dtype=np.float64)
        for k in range(len(num)):
            Z[:, k] = _ndtri(np.interp(X[:, num[k]], knots[k], grid))
    else:
        Z = np.clip(X[:, num], d["lo"], d["hi"])
        Z = (Z - d["mu"]) / d["sd"]
    bad = ~np.isfinite(Z)
    Z[bad] = 0.0
    if len(d["flag"]):
        Z = np.hstack([Z, bad[:, d["flag"]].astype(np.float64)])
    parts = [Z.astype(np.float64)]
    for k in range(int(d["n_emb"][0])):
        u = d[f"lv{k}"]
        v = X[:, emb[k]]
        pos = np.clip(np.searchsorted(u, v), 0, max(len(u) - 1, 0))
        hit = np.isfinite(v) & (len(u) > 0) & (u[pos] == v)
        parts.append(d[f"E{k}"][np.where(hit, pos + 1, 0)].astype(np.float64))
    h = np.hstack(parts)
    L = int(d["n_layer"][0])
    # float64 throughout: the trees come back bit-identical whatever the batch size, and
    # the net should too.  In float32 the BLAS blocking differs between a 1-row and a
    # 3000-row call and the prediction moved by 9e-08 -- harmless for the score, but it is
    # the one place the package was not exactly row-independent.
    for k in range(L - 1):
        h = np.maximum(h @ d[f"W{k}"].astype(np.float64)
                       + d[f"b{k}"].astype(np.float64), 0.0)
    z = (h @ d[f"W{L-1}"].astype(np.float64)
         + d[f"b{L-1}"].astype(np.float64)).ravel()
    return 1.0 / (1.0 + np.exp(-z))


def predict_all(A, meta):
    preds = {}
    for spec in meta["models"]:
        path = os.path.join(MODEL_DIR, spec["file"])
        if not os.path.exists(path):
            raise FileNotFoundError(f"모델 파일이 없습니다: {path}")
        kind = spec["type"]
        t = time.time()
        if kind == "lightgbm":
            import lightgbm as lgb
            booster = lgb.Booster(model_file=path)
            n_expected = booster.num_feature()
            if n_expected != A.shape[1]:
                raise ValueError(f"피처 수 불일치: 모델 {n_expected} vs 입력 {A.shape[1]}")
            base = spec.get("base_score")
            if base is None:
                p = booster.predict(A)
            else:
                # This model was trained against a per-game baseline, so what it stores is
                # a residual around `base_score`.  The game term itself is TRAINING-ONLY --
                # every evaluation row gets the same constant, because a game shock has
                # expectation zero and no test row carries game information.  Omitting the
                # add-back silently shifts every prediction (flat 900.3 -> 869.2).
                z = booster.predict(A, raw_score=True) + float(base)
                p = 1.0 / (1.0 + np.exp(-z))
        elif kind == "forest":
            p = predict_forest(impute_matrix(A, meta), load_forest_npz(path))
        elif kind == "logistic":
            with open(path, "r", encoding="utf-8") as f:
                m = json.load(f)
            p = predict_logistic(impute_matrix(A, meta), np.asarray(m["coef"], dtype=np.float64),
                                 float(m["intercept"]), np.asarray(m["mean"], dtype=np.float64),
                                 np.asarray(m["scale"], dtype=np.float64))
        elif kind == "catboost":
            # CatBoost is here for ONE reason: ordered target statistics on
            # `pitcher_id`.  LightGBM is deliberately not given the ids as categoricals
            # (792 levels overfit its splitter), so this model reaches signal the rest
            # of the ensemble cannot -- prediction correlation 0.945 against 0.980 for
            # XGBoost, and blending it in was worth +14.3 on fold 2024.
            from catboost import CatBoostClassifier, Pool
            idx = meta.get("cat_feature_idx", [])
            frame = pd.DataFrame(A, columns=meta["feature_names"])
            for j in idx:
                c = meta["feature_names"][j]
                frame[c] = np.nan_to_num(frame[c].to_numpy(), nan=-1.0) \
                    .astype(np.int64).astype(str)
            model = CatBoostClassifier()
            model.load_model(path)
            p = model.predict_proba(Pool(frame, cat_features=idx))[:, 1]
        elif kind == "mlp":
            # An entity-embedding neural net, exported as plain arrays.  It is the only
            # non-tree member of the blend and the only one that reads the SPACING of a
            # feature rather than its order, which is why its inputs go through a
            # rank-gauss transform the trees neither need nor see.  Inference is four
            # matrix multiplies, so it adds no dependency beyond the numpy already here.
            p = predict_mlp(A, np.load(path))
        else:
            raise ValueError(f"알 수 없는 모델 타입: {kind}")
        p = np.asarray(p, dtype=np.float64).ravel()
        if p.shape[0] != A.shape[0]:
            raise ValueError(f"{spec['file']} 예측 행 수 불일치: {p.shape[0]} vs {A.shape[0]}")
        role = spec.get("role", "flat")
        log(f"  {kind:9s} {spec['file']:<18} role={role:<6} {time.time()-t:6.2f}s "
            f"mean={p.mean():.4f}")
        preds.setdefault(role, []).append(p)
    return preds


# --------------------------------------------------------------------------- #
def main():
    log("start")
    with open(os.path.join(MODEL_DIR, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    log(f"meta loaded: version={meta.get('version')} features={len(meta['feature_names'])} "
        f"models={len(meta['models'])}")

    data_dir = find_data_dir()
    test_path, sample_path = classify_csvs(data_dir)
    log(f"data_dir={data_dir}")
    log(f"test={os.path.basename(test_path)} sample_submission="
        f"{os.path.basename(sample_path) if sample_path else 'None'}")

    test = pd.read_csv(test_path, encoding="utf-8-sig")
    log(f"test loaded: {test.shape}")
    if test[ID_COL].duplicated().any():
        raise ValueError("test 데이터에 중복된 row_id가 있습니다.")

    A, names = build_matrix(test, meta)
    log(f"features built: {A.shape}")

    preds = predict_all(A, meta)
    combine = meta.get("combine", {"kind": "flat"})
    if combine.get("kind") == "factorised":
        for role in ("clean", "nball", "g1", "g0"):
            if role not in preds:
                raise ValueError(f"분해 모델에 '{role}' 역할이 없습니다: {sorted(preds)}")
        p = combine_predictions(preds, meta)
    else:
        flat = preds.get("flat")
        if not flat:
            raise ValueError(f"'flat' 역할의 모델이 없습니다: {sorted(preds)}")
        w = np.asarray(meta["weights"], dtype=np.float64)
        if len(w) != len(flat):
            raise ValueError(f"가중치 {len(w)}개 vs flat 모델 {len(flat)}개")
        p = np.zeros(A.shape[0], dtype=np.float64)
        for wi, pi in zip(w, flat):
            p += wi * pi
    log(f"combined ({combine.get('kind')}, alpha={combine.get('alpha', '-')}): "
        f"mean={p.mean():.5f} std={p.std():.5f} [{p.min():.4f}, {p.max():.4f}]")

    p = apply_group_calibration(p, test, meta["calibration"])
    log(f"calibrated: mean={p.mean():.5f} std={p.std():.5f} [{p.min():.4f}, {p.max():.4f}]")

    # non-finite predictions must never be silently written out
    bad = ~np.isfinite(p)
    if bad.any():
        raise ValueError(f"예측값에 유한하지 않은 값이 {int(bad.sum())}건 있습니다.")
    p = np.clip(p, 0.0, 1.0)

    sub = pd.DataFrame({ID_COL: test[ID_COL].values, TARGET_COL: p})

    # honour the sample_submission row order / id set when one is provided
    if sample_path is not None:
        sample = pd.read_csv(sample_path, encoding="utf-8-sig")
        if list(sample.columns[:2]) != [ID_COL, TARGET_COL]:
            raise ValueError(f"sample_submission 컬럼이 예상과 다릅니다: {list(sample.columns)}")
        if len(sample) != len(test):
            raise ValueError(f"sample_submission 행 수({len(sample)}) != test 행 수({len(test)})")
        pred_map = pd.Series(p, index=test[ID_COL].values)
        aligned = pred_map.reindex(sample[ID_COL].values)
        n_missing = int(aligned.isna().sum())
        if n_missing:
            # a silent placeholder here is how a submission scores zero -- fail loudly
            raise ValueError(f"sample_submission의 row_id {n_missing}건이 test에 없습니다.")
        sub = pd.DataFrame({ID_COL: sample[ID_COL].values, TARGET_COL: aligned.to_numpy()})

    out_dir = resolve_output_dir(data_dir)
    out_path = os.path.join(out_dir, "submission.csv")

    assert len(sub) == len(test), f"행 수 불일치: {len(sub)} vs {len(test)}"
    assert list(sub.columns) == [ID_COL, TARGET_COL], f"컬럼 불일치: {list(sub.columns)}"
    assert sub[TARGET_COL].notna().all(), "예측값에 결측이 있습니다."
    assert np.isfinite(sub[TARGET_COL].to_numpy()).all(), "예측값에 inf가 있습니다."
    assert sub[TARGET_COL].between(0, 1).all(), "예측값이 [0,1] 범위를 벗어났습니다."
    assert sub[ID_COL].duplicated().sum() == 0, "제출 파일에 중복 row_id가 있습니다."

    sub[TARGET_COL] = np.round(sub[TARGET_COL].to_numpy(dtype=np.float64), 6)

    sub.to_csv(out_path, index=False, encoding="utf-8")
    log(f"saved {out_path} rows={len(sub)} mean={sub[TARGET_COL].mean():.5f}")
    log(f"done in {time.time() - _T0:.2f}s")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[FATAL] 추론 실패: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
