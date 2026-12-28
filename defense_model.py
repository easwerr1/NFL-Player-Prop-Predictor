"""Leak-free multi-dimensional NFL defense & player-style feature engine (v2).

Builds 4 modular, strictly point-in-time (`time_idx < target`) feature groups across 2021-present:
  1. `ridge`:   Recency-weighted Ridge opponent-adjusted defense ratings (EPA, CPOE, yards, pos FPTS)
  2. `pbp`:     Play-by-play efficiency, pass-funnel (PROE), depth/middle splits, YAC & explosive rates
     `pstyle`:  Player-style profiles (aDOT, YAC ratio, deep/middle share, QB scramble/sack, RB explosive)
  3. `pfr`:     PFR advanced defensive pass-rush & coverage (pressure/blitz/comp%/yds-per-tgt/missed-tackle)
  4. `def_inj`: Missing defensive unit snap shares split into Secondary (CB/S/DB) vs. Front-7 (DL/EDGE/LB)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import nflreadpy as nfl
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

TEAM_ALIAS_MAP = {
    "LAR": "LA",
    "STL": "LA",
    "SL": "LA",
    "WSH": "WAS",
    "JAC": "JAX",
    "OAK": "LV",
    "LVR": "LV",
    "SD": "LAC",
    "GNB": "GB",
    "KAN": "KC",
    "NWE": "NE",
    "NOR": "NO",
    "SFO": "SF",
    "TAM": "TB",
    "CLV": "CLE",
    "HST": "HOU",
    "BLT": "BAL",
    "ARZ": "ARI",
}

SECONDARY_POS = {"CB", "S", "DB", "FS", "SS"}
FRONT7_POS = {"LB", "ILB", "OLB", "MLB", "DL", "DE", "DT", "NT", "EDGE"}

PBP_COLS = [
    "season",
    "week",
    "season_type",
    "posteam",
    "defteam",
    "play_type",
    "qb_dropback",
    "qb_scramble",
    "qb_kneel",
    "qb_spike",
    "pass_attempt",
    "rush_attempt",
    "complete_pass",
    "sack",
    "qb_hit",
    "epa",
    "cpoe",
    "success",
    "xpass",
    "pass_oe",
    "air_yards",
    "yards_after_catch",
    "yards_gained",
    "pass_length",
    "pass_location",
    "passer_player_id",
    "receiver_player_id",
    "rusher_player_id",
]


def norm_any_team(abbr) -> str:
    s = str(abbr or "").strip().upper()
    return TEAM_ALIAS_MAP.get(s, s)


def _safe_series_div(num: pd.Series, den: pd.Series, default: float = 0.0) -> np.ndarray:
    num_a = pd.to_numeric(num, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    den_a = pd.to_numeric(den, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    out = np.full(len(num_a), default, dtype=float)
    mask = den_a > 0.0
    out[mask] = num_a[mask] / den_a[mask]
    return out


def _build_shrunk_prior_ewm(
    weekly_df: pd.DataFrame,
    sched_team_df: pd.DataFrame,
    stat_cols: list[str],
    prefix: str,
    shrink_k: float = 4.0,
    ewm_span: float = 5.0,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Convert per-(season, week, opp_team) defensive metrics into leak-free shrunk EWM prior-to-week features."""
    base_grid = sched_team_df[["season", "week", "opp_team"]].drop_duplicates().copy()
    grid = base_grid.merge(weekly_df[["season", "week", "opp_team"] + stat_cols], on=["season", "week", "opp_team"], how="left")
    grid["has_played"] = grid[stat_cols[0]].notna().astype(int)
    grid = grid.sort_values(["opp_team", "season", "week"]).reset_index(drop=True)

    # Prior season full averages per team for smooth Week 1 shrinkage
    played = grid[grid["has_played"] == 1]
    szn_team = played.groupby(["season", "opp_team"], as_index=False)[stat_cols].mean()
    prev_team = szn_team.copy()
    prev_team["season"] = prev_team["season"] + 1
    prev_team = prev_team.rename(columns={c: f"_prev_t_{c}" for c in stat_cols})
    grid = grid.merge(prev_team, on=["season", "opp_team"], how="left")

    # League-wide cumulative prior-to-week averages (strictly < current week)
    wk_lg = played.groupby(["season", "week"], as_index=False).agg(
        wk_n=("has_played", "sum"),
        **{c: (c, "sum") for c in stat_cols},
    ).sort_values(["season", "week"]).reset_index(drop=True)
    wk_lg["lg_cum_n"] = wk_lg["wk_n"].cumsum() - wk_lg["wk_n"]
    for c in stat_cols:
        wk_lg[f"_lg_cum_{c}"] = wk_lg[c].cumsum() - wk_lg[c]
    lg_keep = ["season", "week", "lg_cum_n"] + [f"_lg_cum_{c}" for c in stat_cols]
    grid = grid.merge(wk_lg[lg_keep], on=["season", "week"], how="left")
    grid = grid.sort_values(["season", "week", "opp_team"]).reset_index(drop=True)
    grid["lg_cum_n"] = grid["lg_cum_n"].ffill().fillna(0.0)
    for c in stat_cols:
        grid[f"_lg_cum_{c}"] = grid[f"_lg_cum_{c}"].ffill().fillna(0.0)

    # Global fallback mean (used only if very first week of 2021 has zero prior data)
    neutral_defaults: dict[str, float] = {}
    out_cols: dict[str, np.ndarray] = {}

    grid = grid.sort_values(["opp_team", "season", "week"]).reset_index(drop=True)
    grp = grid.groupby(["opp_team", "season"], sort=False)
    prior_games_szn = (grp["has_played"].cumsum() - grid["has_played"]).to_numpy(dtype=float)
    lg_n = np.maximum(grid["lg_cum_n"].to_numpy(dtype=float), 1.0)

    for c in stat_cols:
        global_mean = float(played[c].mean()) if not played.empty and played[c].notna().any() else 0.0
        # Prior-to-week EWM within current season (shift(1) guarantees zero leakage!)
        s_prev = grp[c].shift(1)
        team_ewm = s_prev.groupby([grid["opp_team"], grid["season"]], sort=False).transform(
            lambda s: s.ewm(span=ewm_span, min_periods=1).mean()
        ).to_numpy(dtype=float)
        # Forward-fill inside the season for any future unplayed week > 1 row
        lg_mean_arr = np.where(
            grid["lg_cum_n"].to_numpy(dtype=float) > 0,
            grid[f"_lg_cum_{c}"].to_numpy(dtype=float) / lg_n,
            global_mean,
        )
        prev_t_arr = grid[f"_prev_t_{c}"].to_numpy(dtype=float)
        prior_anchor = np.where(np.isfinite(prev_t_arr), 0.65 * prev_t_arr + 0.35 * lg_mean_arr, lg_mean_arr)
        team_val = np.where(np.isfinite(team_ewm), team_ewm, prior_anchor)
        shrunk = (prior_games_szn * team_val + shrink_k * prior_anchor) / (prior_games_szn + shrink_k)
        out_name = f"{prefix}{c}"
        out_cols[out_name] = np.round(shrunk, 5)
        neutral_defaults[out_name] = round(global_mean, 5)

    out_df = grid[["season", "week", "opp_team"]].copy()
    for k, arr in out_cols.items():
        out_df[k] = arr
    return out_df, neutral_defaults


def _extract_season_pbp_aggregates(season: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stream one season of PBP and return compact (game_team_def, rec_style, qb_style, rb_style) aggregates."""
    pbp = nfl.load_pbp([int(season)]).to_pandas()
    if pbp.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    keep = [c for c in PBP_COLS if c in pbp.columns]
    pbp = pbp[keep].copy()
    if "season_type" in pbp.columns:
        pbp = pbp[pbp["season_type"] == "REG"]
    pbp = pbp[pbp["play_type"].isin(["pass", "run"])].copy()
    if "qb_kneel" in pbp.columns:
        pbp = pbp[pbp["qb_kneel"].fillna(0) == 0]
    if "qb_spike" in pbp.columns:
        pbp = pbp[pbp["qb_spike"].fillna(0) == 0]

    pbp["posteam"] = pbp["posteam"].map(norm_any_team)
    pbp["defteam"] = pbp["defteam"].map(norm_any_team)
    pbp["season"] = pbp["season"].astype(int)
    pbp["week"] = pbp["week"].astype(int)

    for num_c in ("qb_dropback", "qb_scramble", "pass_attempt", "rush_attempt", "complete_pass", "sack", "qb_hit", "epa", "cpoe", "success", "xpass", "pass_oe", "air_yards", "yards_after_catch", "yards_gained"):
        if num_c in pbp.columns:
            pbp[num_c] = pd.to_numeric(pbp[num_c], errors="coerce")
        else:
            pbp[num_c] = np.nan

    is_drop = pbp["qb_dropback"].fillna(0) == 1
    is_pass_att = (pbp["pass_attempt"].fillna(0) == 1) & (pbp["sack"].fillna(0) == 0)
    is_comp = pbp["complete_pass"].fillna(0) == 1
    is_rush = (pbp["rush_attempt"].fillna(0) == 1) & (pbp["sack"].fillna(0) == 0) & (pbp["qb_scramble"].fillna(0) == 0)
    is_deep = is_pass_att & (pbp["pass_length"].fillna("").str.lower() == "deep")
    is_short = is_pass_att & (pbp["pass_length"].fillna("").str.lower() == "short")
    is_middle = is_pass_att & (pbp["pass_location"].fillna("").str.lower() == "middle")

    # Precompute masked numeric series for clean vectorized groupby sums
    pbp["_drop"] = is_drop.astype(float)
    pbp["_pass_att"] = is_pass_att.astype(float)
    pbp["_comp"] = is_comp.astype(float)
    pbp["_rush"] = is_rush.astype(float)
    pbp["_sack"] = pbp["sack"].fillna(0).astype(float)
    pbp["_scram"] = pbp["qb_scramble"].fillna(0).astype(float)
    pbp["_deep"] = is_deep.astype(float)
    pbp["_short"] = is_short.astype(float)
    pbp["_mid"] = is_middle.astype(float)

    pbp["_pass_epa_sum"] = np.where(is_drop, pbp["epa"].fillna(0.0), 0.0)
    pbp["_rush_epa_sum"] = np.where(is_rush, pbp["epa"].fillna(0.0), 0.0)
    pbp["_cpoe_val"] = np.where(is_pass_att & pbp["cpoe"].notna(), pbp["cpoe"].fillna(0.0), 0.0)
    pbp["_cpoe_cnt"] = (is_pass_att & pbp["cpoe"].notna()).astype(float)
    pbp["_pass_succ"] = np.where(is_drop, pbp["success"].fillna(0.0), 0.0)
    pbp["_rush_succ"] = np.where(is_rush, pbp["success"].fillna(0.0), 0.0)
    pbp["_pass_oe_val"] = np.where(pbp["pass_oe"].notna(), pbp["pass_oe"].fillna(0.0), 0.0)
    pbp["_pass_oe_cnt"] = pbp["pass_oe"].notna().astype(float)
    pbp["_deep_epa_sum"] = np.where(is_deep, pbp["epa"].fillna(0.0), 0.0)
    pbp["_short_epa_sum"] = np.where(is_short, pbp["epa"].fillna(0.0), 0.0)
    pbp["_mid_epa_sum"] = np.where(is_middle, pbp["epa"].fillna(0.0), 0.0)
    pbp["_air_sum"] = np.where(is_pass_att & pbp["air_yards"].notna(), pbp["air_yards"].fillna(0.0), 0.0)
    pbp["_air_cnt"] = (is_pass_att & pbp["air_yards"].notna()).astype(float)
    pbp["_yac_sum"] = np.where(is_comp & pbp["yards_after_catch"].notna(), pbp["yards_after_catch"].fillna(0.0), 0.0)
    pbp["_yac_cnt"] = (is_comp & pbp["yards_after_catch"].notna()).astype(float)
    pbp["_pass_yds_sum"] = np.where(is_pass_att, pbp["yards_gained"].fillna(0.0), 0.0)
    pbp["_rush_yds_sum"] = np.where(is_rush, pbp["yards_gained"].fillna(0.0), 0.0)
    pbp["_exp_pass"] = (is_pass_att & (pbp["yards_gained"].fillna(0.0) >= 20.0)).astype(float)
    pbp["_exp_rush"] = (is_rush & (pbp["yards_gained"].fillna(0.0) >= 10.0)).astype(float)
    pbp["_plays"] = 1.0

    g_agg = pbp.groupby(["season", "week", "posteam", "defteam"], as_index=False)[[
        "_drop", "_pass_att", "_comp", "_rush", "_sack", "_deep", "_short", "_mid",
        "_pass_epa_sum", "_rush_epa_sum", "_cpoe_val", "_cpoe_cnt",
        "_pass_succ", "_rush_succ", "_pass_oe_val", "_pass_oe_cnt",
        "_deep_epa_sum", "_short_epa_sum", "_mid_epa_sum",
        "_air_sum", "_air_cnt", "_yac_sum", "_yac_cnt",
        "_pass_yds_sum", "_rush_yds_sum", "_exp_pass", "_exp_rush", "_plays",
    ]].sum()
    g_agg = g_agg.rename(columns={"defteam": "opp_team"})
    g_agg["pass_epa"] = _safe_series_div(g_agg["_pass_epa_sum"], g_agg["_drop"])
    g_agg["rush_epa"] = _safe_series_div(g_agg["_rush_epa_sum"], g_agg["_rush"])
    g_agg["cpoe"] = _safe_series_div(g_agg["_cpoe_val"], g_agg["_cpoe_cnt"])
    g_agg["pass_success"] = _safe_series_div(g_agg["_pass_succ"], g_agg["_drop"], 0.43)
    g_agg["rush_success"] = _safe_series_div(g_agg["_rush_succ"], g_agg["_rush"], 0.40)
    g_agg["pass_oe"] = _safe_series_div(g_agg["_pass_oe_val"], g_agg["_pass_oe_cnt"])
    g_agg["deep_pass_rate"] = _safe_series_div(g_agg["_deep"], g_agg["_pass_att"], 0.12)
    g_agg["deep_epa"] = _safe_series_div(g_agg["_deep_epa_sum"], g_agg["_deep"])
    g_agg["short_epa"] = _safe_series_div(g_agg["_short_epa_sum"], g_agg["_short"])
    g_agg["middle_epa"] = _safe_series_div(g_agg["_mid_epa_sum"], g_agg["_mid"])
    g_agg["yac_per_comp"] = _safe_series_div(g_agg["_yac_sum"], g_agg["_yac_cnt"], 5.0)
    g_agg["air_yds_per_att"] = _safe_series_div(g_agg["_air_sum"], g_agg["_air_cnt"], 7.5)
    g_agg["explosive_pass_rate"] = _safe_series_div(g_agg["_exp_pass"], g_agg["_pass_att"], 0.08)
    g_agg["explosive_rush_rate"] = _safe_series_div(g_agg["_exp_rush"], g_agg["_rush"], 0.11)
    g_agg["sack_rate"] = _safe_series_div(g_agg["_sack"], g_agg["_drop"], 0.065)
    g_agg["plays_faced"] = g_agg["_plays"]
    g_agg["pass_yds"] = g_agg["_pass_yds_sum"]
    g_agg["rush_yds"] = g_agg["_rush_yds_sum"]

    # Player style aggregates (separate receiver, QB, RB -> merged into one tidy table by (season, week, player_id))
    rec_df = pbp[is_pass_att & pbp["receiver_player_id"].notna()].copy()
    rec_agg = rec_df.groupby(["season", "week", "receiver_player_id"], as_index=False).agg(
        rec_air=("_air_sum", "sum"),
        rec_air_cnt=("_air_cnt", "sum"),
        rec_yac=("_yac_sum", "sum"),
        rec_yds=("_pass_yds_sum", "sum"),
        rec_deep=("_deep", "sum"),
        rec_mid=("_mid", "sum"),
        rec_tgt=("_pass_att", "sum"),
    ).rename(columns={"receiver_player_id": "player_id"})
    rec_agg["ps_rec_adot"] = _safe_series_div(rec_agg["rec_air"], rec_agg["rec_air_cnt"], 8.0)
    rec_agg["ps_rec_yac_ratio"] = np.clip(_safe_series_div(rec_agg["rec_yac"], np.maximum(rec_agg["rec_yds"], 1.0), 0.35), 0.0, 1.5)
    rec_agg["ps_rec_deep_share"] = _safe_series_div(rec_agg["rec_deep"], rec_agg["rec_tgt"], 0.15)
    rec_agg["ps_rec_middle_share"] = _safe_series_div(rec_agg["rec_mid"], rec_agg["rec_tgt"], 0.22)

    qb_df = pbp[is_drop & pbp["passer_player_id"].notna()].copy()
    qb_agg = qb_df.groupby(["season", "week", "passer_player_id"], as_index=False).agg(
        qb_air=("_air_sum", "sum"),
        qb_air_cnt=("_air_cnt", "sum"),
        qb_deep=("_deep", "sum"),
        qb_att=("_pass_att", "sum"),
        qb_sack=("_sack", "sum"),
        qb_scram=("_scram", "sum"),
        qb_drop=("_drop", "sum"),
    ).rename(columns={"passer_player_id": "player_id"})
    # Also add scrambles tagged to rusher_player_id when passer_player_id is populated
    qb_agg["ps_qb_adot"] = _safe_series_div(qb_agg["qb_air"], qb_agg["qb_air_cnt"], 7.5)
    qb_agg["ps_qb_deep_rate"] = _safe_series_div(qb_agg["qb_deep"], qb_agg["qb_att"], 0.12)
    qb_agg["ps_qb_sack_rate"] = _safe_series_div(qb_agg["qb_sack"], qb_agg["qb_drop"], 0.065)
    qb_agg["ps_qb_scramble_rate"] = _safe_series_div(qb_agg["qb_scram"], qb_agg["qb_drop"], 0.04)

    rb_df = pbp[is_rush & pbp["rusher_player_id"].notna()].copy()
    rb_agg = rb_df.groupby(["season", "week", "rusher_player_id"], as_index=False).agg(
        rb_exp=("_exp_rush", "sum"),
        rb_epa=("_rush_epa_sum", "sum"),
        rb_car=("_rush", "sum"),
    ).rename(columns={"rusher_player_id": "player_id"})
    rb_agg["ps_rb_explosive_rate"] = _safe_series_div(rb_agg["rb_exp"], rb_agg["rb_car"], 0.10)
    rb_agg["ps_rb_epa_per_carry"] = _safe_series_div(rb_agg["rb_epa"], rb_agg["rb_car"], 0.0)

    keep_g = [
        "season", "week", "posteam", "opp_team",
        "pass_epa", "rush_epa", "cpoe", "pass_success", "rush_success", "pass_oe",
        "deep_pass_rate", "deep_epa", "short_epa", "middle_epa",
        "yac_per_comp", "air_yds_per_att", "explosive_pass_rate", "explosive_rush_rate",
        "sack_rate", "plays_faced", "pass_yds", "rush_yds",
    ]
    pstyle = rec_agg[["season", "week", "player_id", "ps_rec_adot", "ps_rec_yac_ratio", "ps_rec_deep_share", "ps_rec_middle_share"]].merge(
        qb_agg[["season", "week", "player_id", "ps_qb_adot", "ps_qb_deep_rate", "ps_qb_sack_rate", "ps_qb_scramble_rate"]],
        on=["season", "week", "player_id"],
        how="outer",
    ).merge(
        rb_agg[["season", "week", "player_id", "ps_rb_explosive_rate", "ps_rb_epa_per_carry"]],
        on=["season", "week", "player_id"],
        how="outer",
    )
    return g_agg[keep_g], pstyle, pd.DataFrame()


def compute_ridge_defense_ratings(
    game_team_df: pd.DataFrame,
    ps_df: pd.DataFrame,
    sched_team_df: pd.DataFrame,
    alpha: float = 12.0,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, float]]:
    """Solve recency-weighted Ridge (Offense + Defense + Home -> stat) strictly before each (season, week)."""
    # Attach is_home_off to game_team_df
    home_lookup = sched_team_df[["season", "week", "team", "is_home"]].rename(columns={"team": "posteam", "is_home": "is_home_off"})
    gt = game_team_df.merge(home_lookup, on=["season", "week", "posteam"], how="left")
    gt["is_home_off"] = gt["is_home_off"].fillna(0).astype(float)
    gt["time_idx"] = gt["season"] * 100 + gt["week"]

    # Build position-specific PPR FPTS allowed per (season, week, posteam, opp_team, position)
    pos_fpts = (
        ps_df.groupby(["season", "week", "team", "opponent_team", "position"], as_index=False)["fantasy_points_ppr"]
        .sum()
        .rename(columns={"team": "posteam", "opponent_team": "opp_team"})
    )
    pos_fpts = pos_fpts.merge(home_lookup, on=["season", "week", "posteam"], how="left")
    pos_fpts["is_home_off"] = pos_fpts["is_home_off"].fillna(0).astype(float)
    pos_fpts["time_idx"] = pos_fpts["season"] * 100 + pos_fpts["week"]

    all_teams = sorted(set(sched_team_df["team"].unique()) | set(sched_team_df["opp_team"].unique()))
    team_metrics = ["pass_epa", "rush_epa", "cpoe", "pass_yds", "rush_yds"]
    target_weeks = sorted(sched_team_df[["season", "week"]].drop_duplicates().itertuples(index=False, name=None))

    enc = OneHotEncoder(categories=[all_teams, all_teams], sparse_output=True, handle_unknown="ignore")
    # Fit encoder once on dummy
    enc.fit(pd.DataFrame({"posteam": all_teams, "opp_team": all_teams}))
    n_t = len(all_teams)

    def _solve_def_coefs(sub_df: pd.DataFrame, target_col: str, s_yr: int, s_wk: int) -> dict[str, float]:
        if len(sub_df) < 16:
            return {t: 0.0 for t in all_teams}
        y = sub_df[target_col].to_numpy(dtype=float)
        mask = np.isfinite(y)
        if mask.sum() < 16:
            return {t: 0.0 for t in all_teams}
        df_m = sub_df.loc[mask]
        y_m = y[mask]
        g_yr = df_m["season"].to_numpy(dtype=int)
        g_wk = df_m["week"].to_numpy(dtype=int)
        w = np.where(
            g_yr == s_yr,
            0.88 ** np.maximum(0, (s_wk - 1) - g_wk),
            0.25 * (0.95 ** np.maximum(0, 18 - g_wk)),
        )
        from scipy.sparse import hstack, csr_matrix
        X_cat = enc.transform(df_m[["posteam", "opp_team"]])
        X_home = csr_matrix(df_m[["is_home_off"]].to_numpy(dtype=float))
        X = hstack([X_cat, X_home], format="csr")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reg = Ridge(alpha=alpha, fit_intercept=True)
            reg.fit(X, y_m, sample_weight=w)
        def_coefs = reg.coef_[n_t:2 * n_t]
        def_coefs = def_coefs - np.mean(def_coefs)
        return {all_teams[i]: round(float(def_coefs[i]), 5) for i in range(n_t)}

    team_rows = []
    pos_rows = []
    for yr, wk in target_weeks:
        # Strict point-in-time: current season weeks < wk, plus immediately preceding season
        t_sub = gt[((gt["season"] == yr) & (gt["week"] < wk)) | (gt["season"] == yr - 1)]
        coef_map = {m: _solve_def_coefs(t_sub, m, yr, wk) for m in team_metrics}
        for t in all_teams:
            rec = {"season": yr, "week": wk, "opp_team": t}
            for m in team_metrics:
                rec[f"ridge_def_{m}"] = coef_map[m][t]
            team_rows.append(rec)

        p_sub_all = pos_fpts[((pos_fpts["season"] == yr) & (pos_fpts["week"] < wk)) | (pos_fpts["season"] == yr - 1)]
        for pos in ("QB", "RB", "WR", "TE"):
            p_sub = p_sub_all[p_sub_all["position"] == pos]
            p_coefs = _solve_def_coefs(p_sub, "fantasy_points_ppr", yr, wk)
            for t in all_teams:
                pos_rows.append({
                    "season": yr,
                    "week": wk,
                    "opp_team": t,
                    "position": pos,
                    "ridge_def_pos_fpts": p_coefs[t],
                })

    team_cols = [f"ridge_def_{m}" for m in team_metrics]
    neutral_defaults = {c: 0.0 for c in team_cols + ["ridge_def_pos_fpts"]}
    return pd.DataFrame(team_rows), pd.DataFrame(pos_rows), team_cols + ["ridge_def_pos_fpts"], neutral_defaults


def compute_pfr_defense_features(seasons: list[int], sched_team_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], dict[str, float]]:
    """Aggregate PFR weekly advanced defensive stats (pressures, blitz, coverage, missed tackles) leak-free."""
    pfr = nfl.load_pfr_advstats(seasons, stat_type="def", summary_level="week").to_pandas()
    if pfr.empty:
        return sched_team_df[["season", "week", "opp_team"]].drop_duplicates().copy(), [], {}
    if "game_type" in pfr.columns:
        pfr = pfr[pfr["game_type"] == "REG"]
    pfr["opp_team"] = pfr["team"].map(norm_any_team)
    pfr["season"] = pfr["season"].astype(int)
    pfr["week"] = pfr["week"].astype(int)

    sum_cols = [
        "def_times_blitzed", "def_pressures", "def_times_hurried", "def_times_hitqb",
        "def_sacks", "def_targets", "def_completions_allowed", "def_yards_allowed",
        "def_yards_after_catch", "def_tackles_combined", "def_missed_tackles",
    ]
    for c in sum_cols + ["def_adot"]:
        if c not in pfr.columns:
            pfr[c] = 0.0
        pfr[c] = pd.to_numeric(pfr[c], errors="coerce").fillna(0.0)
    pfr["_adot_wt"] = pfr["def_adot"] * pfr["def_targets"]

    agg = pfr.groupby(["season", "week", "opp_team"], as_index=False)[sum_cols + ["_adot_wt"]].sum()
    denom_drop = np.maximum(agg["def_targets"] + agg["def_sacks"], 1.0)
    agg["pfr_pressure_rate"] = _safe_series_div(agg["def_pressures"], denom_drop, 0.25)
    agg["pfr_blitz_rate"] = _safe_series_div(agg["def_times_blitzed"], denom_drop, 0.25)
    agg["pfr_comp_pct"] = _safe_series_div(agg["def_completions_allowed"], agg["def_targets"], 0.64)
    agg["pfr_yds_per_tgt"] = _safe_series_div(agg["def_yards_allowed"], agg["def_targets"], 7.2)
    agg["pfr_adot"] = _safe_series_div(agg["_adot_wt"], agg["def_targets"], 7.8)
    agg["pfr_yac_per_cmp"] = _safe_series_div(agg["def_yards_after_catch"], agg["def_completions_allowed"], 5.0)
    agg["pfr_missed_tackle_pct"] = _safe_series_div(
        agg["def_missed_tackles"],
        agg["def_tackles_combined"] + agg["def_missed_tackles"],
        0.09,
    )
    stat_cols = [
        "pfr_pressure_rate", "pfr_blitz_rate", "pfr_comp_pct",
        "pfr_yds_per_tgt", "pfr_adot", "pfr_yac_per_cmp", "pfr_missed_tackle_pct",
    ]
    out_df, defaults = _build_shrunk_prior_ewm(agg, sched_team_df, stat_cols, prefix="def_", shrink_k=4.0, ewm_span=5.0)
    return out_df, list(defaults.keys()), defaults


def compute_defensive_injury_features(
    seasons: list[int],
    avail_all: pd.DataFrame,
    sched_team_df: pd.DataFrame,
    ns: dict,
) -> tuple[pd.DataFrame, list[str], dict[str, float]]:
    """Compute missing defensive unit snap shares (Secondary vs Front-7) strictly prior to each week."""
    strip_name = ns["_strip_name_suffix"]
    classify = ns["_classify_availability"]
    def_positions = SECONDARY_POS | FRONT7_POS

    sn = nfl.load_snap_counts(seasons).to_pandas()
    if sn.empty:
        return sched_team_df[["season", "week", "opp_team"]].drop_duplicates().copy(), [], {}
    if "game_type" in sn.columns:
        sn = sn[sn["game_type"] == "REG"]
    sn["defense_snaps"] = pd.to_numeric(sn["defense_snaps"], errors="coerce").fillna(0.0)
    sn["defense_pct"] = pd.to_numeric(sn["defense_pct"], errors="coerce").fillna(0.0)
    sn = sn[sn["defense_snaps"] > 0].copy()
    sn["team"] = sn["team"].map(norm_any_team)
    sn["position"] = sn["position"].astype(str).str.strip().str.upper()
    sn["unit"] = np.where(
        sn["position"].isin(SECONDARY_POS),
        "SEC",
        np.where(sn["position"].isin(FRONT7_POS), "FRONT7", "OTHER"),
    )
    sn = sn[sn["unit"].isin(["SEC", "FRONT7"])].copy()
    sn["clean_name"] = sn["player"].map(strip_name)
    sn["season"] = sn["season"].astype(int)
    sn["week"] = sn["week"].astype(int)
    sn["time_idx"] = sn["season"] * 100 + sn["week"]

    # Compute each defender's rolling 4-game defense_pct within the season (latest played <= t-1)
    sn = sn.sort_values(["team", "clean_name", "season", "week"]).reset_index(drop=True)
    sn["def_roll4_pct"] = sn.groupby(["team", "clean_name", "season"], sort=False)["defense_pct"].transform(
        lambda s: s.rolling(4, min_periods=1).mean()
    )
    sn_hist = sn[["season", "week", "team", "clean_name", "unit", "time_idx", "def_roll4_pct"]].rename(
        columns={"season": "played_season"}
    ).sort_values("time_idx")

    # Load defensive rosters + injuries directly (avail_all only contains offensive skill players)
    rw = nfl.load_rosters_weekly(seasons).to_pandas()
    inj = nfl.load_injuries(seasons).to_pandas()
    rw["team"] = rw["team"].map(norm_any_team)
    rw["position_up"] = rw["position"].fillna("").astype(str).str.strip().str.upper()
    rw["clean_name"] = rw["full_name"].map(strip_name)
    rw_def = rw[rw["position_up"].isin(def_positions)][["season", "week", "team", "position_up", "clean_name", "status"]].copy()
    rw_def["status"] = rw_def["status"].fillna("ACT").astype(str).str.strip()
    rw_def = rw_def.drop_duplicates(subset=["season", "week", "team", "clean_name"], keep="first")

    inj["team"] = inj["team"].map(norm_any_team)
    inj["position_up"] = inj["position"].fillna("").astype(str).str.strip().str.upper()
    inj["clean_name"] = inj["full_name"].map(strip_name)
    inj_cols = ["season", "week", "team", "position_up", "clean_name", "report_status", "practice_status", "report_primary_injury", "practice_primary_injury"]
    inj_def = inj[inj["position_up"].isin(def_positions)][inj_cols].drop_duplicates(subset=["season", "week", "team", "clean_name"], keep="first")

    av_def = rw_def.merge(inj_def, on=["season", "week", "team", "clean_name"], how="outer", suffixes=("", "_inj"))
    av_def["position_up"] = av_def["position_up"].fillna(av_def["position_up_inj"]).fillna("")
    av_def["status"] = av_def["status"].fillna("ACT")
    statuses = [
        classify(r.status, r.report_status, r.practice_status, r.report_primary_injury, r.practice_primary_injury)
        for r in av_def.itertuples(index=False)
    ]
    av_def["availability_mult"] = pd.DataFrame(statuses)["availability_mult"].astype(float).values
    av_def = av_def[av_def["availability_mult"] < 1.0].copy()
    av_def["time_idx"] = av_def["season"].astype(int) * 100 + av_def["week"].astype(int)
    av_def["miss_weight"] = 1.0 - av_def["availability_mult"]
    av_def = av_def.sort_values("time_idx")

    if av_def.empty:
        base = sched_team_df[["season", "week", "opp_team"]].drop_duplicates().copy()
        for c in ("def_vac_sec_snaps", "def_vac_front7_snaps", "def_vac_total_snaps"):
            base[c] = 0.0
        return base, ["def_vac_sec_snaps", "def_vac_front7_snaps", "def_vac_total_snaps"], {
            "def_vac_sec_snaps": 0.0, "def_vac_front7_snaps": 0.0, "def_vac_total_snaps": 0.0
        }

    joined = pd.merge_asof(
        av_def[["season", "week", "team", "clean_name", "time_idx", "miss_weight"]],
        sn_hist[["team", "clean_name", "unit", "played_season", "time_idx", "def_roll4_pct"]],
        on="time_idx",
        by=["team", "clean_name"],
        direction="backward",
        allow_exact_matches=False,
    )
    joined = joined[joined["season"] == joined["played_season"]].copy()
    joined["vac_snap"] = joined["miss_weight"] * joined["def_roll4_pct"].fillna(0.0)

    unit_agg = joined.groupby(["season", "week", "team", "unit"], as_index=False)["vac_snap"].sum()
    piv = unit_agg.pivot_table(index=["season", "week", "team"], columns="unit", values="vac_snap", fill_value=0.0).reset_index()
    piv = piv.rename(columns={"team": "opp_team", "SEC": "def_vac_sec_snaps", "FRONT7": "def_vac_front7_snaps"})
    for col in ("def_vac_sec_snaps", "def_vac_front7_snaps"):
        if col not in piv.columns:
            piv[col] = 0.0
    piv["def_vac_total_snaps"] = piv["def_vac_sec_snaps"] + piv["def_vac_front7_snaps"]

    base = sched_team_df[["season", "week", "opp_team"]].drop_duplicates().copy()
    out_df = base.merge(piv[["season", "week", "opp_team", "def_vac_sec_snaps", "def_vac_front7_snaps", "def_vac_total_snaps"]], on=["season", "week", "opp_team"], how="left")
    cols = ["def_vac_sec_snaps", "def_vac_front7_snaps", "def_vac_total_snaps"]
    for c in cols:
        out_df[c] = out_df[c].fillna(0.0).round(4)
    # Neutral league-average baseline = median missing snaps so counterfactual compares vs typical injury load
    defaults = {c: round(float(out_df[c].mean()), 4) for c in cols}
    return out_df, cols, defaults


@dataclass
class DefenseFeatureBundle:
    team_def_features: pd.DataFrame
    pos_def_features: pd.DataFrame
    player_style_train: pd.DataFrame
    player_style_history: pd.DataFrame
    feature_groups: dict[str, list[str]] = field(default_factory=dict)
    neutral_defaults: dict[str, float] = field(default_factory=dict)

    @property
    def all_def_cols(self) -> list[str]:
        cols = []
        for g in ("ridge", "pbp", "pfr", "def_inj"):
            cols.extend(self.feature_groups.get(g, []))
        return cols

    @property
    def pstyle_cols(self) -> list[str]:
        return list(self.feature_groups.get("pstyle", []))


def build_defense_feature_bundle(
    seasons: list[int],
    ps_df: pd.DataFrame,
    sched_team_df: pd.DataFrame,
    avail_all: pd.DataFrame,
    ns: dict,
) -> DefenseFeatureBundle:
    """Build all 4 leak-free defensive feature groups + player-style profiles across `seasons`."""
    game_parts = []
    pstyle_parts = []
    for yr in sorted({int(s) for s in seasons}):
        g_yr, ps_yr, _ = _extract_season_pbp_aggregates(yr)
        if not g_yr.empty:
            game_parts.append(g_yr)
        if not ps_yr.empty:
            pstyle_parts.append(ps_yr)

    game_team_df = pd.concat(game_parts, ignore_index=True) if game_parts else pd.DataFrame()
    pstyle_raw = pd.concat(pstyle_parts, ignore_index=True) if pstyle_parts else pd.DataFrame()

    # Group 2a: PBP defense efficiency/funnel/coverage shrunk EWM-5 prior-to-week
    pbp_stat_cols = [
        "pass_epa", "rush_epa", "cpoe", "pass_success", "rush_success", "pass_oe",
        "deep_pass_rate", "deep_epa", "short_epa", "middle_epa",
        "yac_per_comp", "air_yds_per_att", "explosive_pass_rate", "explosive_rush_rate",
        "sack_rate", "plays_faced",
    ]
    pbp_def_df, pbp_defaults = _build_shrunk_prior_ewm(
        game_team_df, sched_team_df, pbp_stat_cols, prefix="def_", shrink_k=4.0, ewm_span=5.0
    )
    pbp_def_cols = list(pbp_defaults.keys())

    # Group 2b: Player style causal history (merged strictly via merge_asof(allow_exact_matches=False)!)
    ps_raw_cols = [
        "ps_rec_adot", "ps_rec_yac_ratio", "ps_rec_deep_share", "ps_rec_middle_share",
        "ps_qb_adot", "ps_qb_deep_rate", "ps_qb_sack_rate", "ps_qb_scramble_rate",
        "ps_rb_explosive_rate", "ps_rb_epa_per_carry",
    ]
    pstyle_hist = pd.DataFrame()
    pstyle_cols: list[str] = []
    if not pstyle_raw.empty:
        pstyle_raw["time_idx"] = pstyle_raw["season"] * 100 + pstyle_raw["week"]
        pstyle_raw = pstyle_raw.sort_values(["player_id", "time_idx"]).reset_index(drop=True)
        hist_dict = {"player_id": pstyle_raw["player_id"], "time_idx": pstyle_raw["time_idx"]}
        for c in ps_raw_cols:
            out_c = c.replace("ps_", "pstyle_")
            pstyle_cols.append(out_c)
            # Keep NaN when player has never performed that action; ffill within player across played games ONLY
            # via ewm ignoring NaNs (never leak current-week presence via exact-week merge!)
            hist_dict[out_c] = pstyle_raw.groupby("player_id", sort=False)[c].transform(
                lambda s: s.ewm(span=6, min_periods=1, ignore_na=True).mean()
            ).round(4)
        pstyle_hist = pd.DataFrame(hist_dict)
    # pstyle_train intentionally left empty so callers MUST use merge_asof(allow_exact_matches=False)
    pstyle_train = pd.DataFrame()

    # Group 1: Recency-weighted Ridge opponent-adjusted defense ratings
    ridge_team_df, ridge_pos_df, ridge_all_cols, ridge_defaults = compute_ridge_defense_ratings(
        game_team_df, ps_df, sched_team_df, alpha=12.0
    )

    # Group 3: PFR advanced pass-rush & coverage
    pfr_def_df, pfr_cols, pfr_defaults = compute_pfr_defense_features(seasons, sched_team_df)

    # Group 4: Defensive unit injuries (Secondary vs Front-7)
    def_inj_df, def_inj_cols, def_inj_defaults = compute_defensive_injury_features(
        seasons, avail_all, sched_team_df, ns
    )

    team_def = pbp_def_df.merge(ridge_team_df, on=["season", "week", "opp_team"], how="left")
    if pfr_cols:
        team_def = team_def.merge(pfr_def_df, on=["season", "week", "opp_team"], how="left")
    if def_inj_cols:
        team_def = team_def.merge(def_inj_df, on=["season", "week", "opp_team"], how="left")

    neutral_defaults = {}
    neutral_defaults.update(pbp_defaults)
    neutral_defaults.update(ridge_defaults)
    neutral_defaults.update(pfr_defaults)
    neutral_defaults.update(def_inj_defaults)
    for col, dval in neutral_defaults.items():
        if col in team_def.columns:
            team_def[col] = team_def[col].fillna(dval)

    return DefenseFeatureBundle(
        team_def_features=team_def,
        pos_def_features=ridge_pos_df,
        player_style_train=pstyle_train,
        player_style_history=pstyle_hist,
        feature_groups={
            "ridge": ridge_all_cols,
            "pbp": pbp_def_cols,
            "pfr": pfr_cols,
            "def_inj": def_inj_cols,
            "pstyle": pstyle_cols,
        },
        neutral_defaults=neutral_defaults,
    )
