"""Global multi-season LightGBM & Rolling Baseline NFL stat prediction models (v2).

Keeps FinalProject.ipynb untouched while reusing its read-only team/name/injury/depth-chart helpers.
"""

from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")

import lightgbm as lgb
import nflreadpy as nfl
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from defense_model import build_defense_feature_bundle  # noqa: E402
from run_week_predictions import load_notebook_namespace  # noqa: E402

# Winning pruned defense feature groups verified via 11-week leak-free ablation (L3_pfr_def_inj: 4.2835 MAE vs 4.3018 M0)
ACTIVE_DEFENSE_GROUPS = ("pfr", "def_inj")

DEFENSE_DISPLAY_COLS = [
    "Matchup_PPR_Delta",
    "Matchup_Yds_Delta",
    "Matchup_Grade",
    "Opp_Ridge_Pos_FPTS",
    "Opp_Def_Pass_EPA",
    "Opp_Def_Rush_EPA",
    "Def_Pfr_Pressure_Rate",
    "Def_Pfr_Comp_Pct",
    "Def_Pfr_Missed_Tackle_Pct",
    "Def_Vac_Sec",
    "Def_Vac_Front7",
]


def _calc_full_ppr_dict(pos: str, d: dict[str, float]) -> float:
    if pos == "QB":
        return (
            d.get("passing_yards", 0.0) / 25.0
            + d.get("passing_tds", 0.0) * 4.0
            - d.get("passing_interceptions", 0.0) * 2.0
            + d.get("rushing_yards", 0.0) / 10.0
            + d.get("rushing_tds", 0.0) * 6.0
        )
    if pos == "RB":
        return (
            d.get("rushing_yards", 0.0) / 10.0
            + d.get("rushing_tds", 0.0) * 6.0
            + d.get("receptions", 0.0)
            + d.get("receiving_yards", 0.0) / 10.0
            + d.get("receiving_tds", 0.0) * 6.0
        )
    return (
        d.get("receptions", 0.0)
        + d.get("receiving_yards", 0.0) / 10.0
        + d.get("receiving_tds", 0.0) * 6.0
    )


def _calc_primary_yds_dict(pos: str, d: dict[str, float]) -> float:
    if pos == "QB":
        return d.get("passing_yards", 0.0)
    if pos == "RB":
        return d.get("rushing_yards", 0.0) + d.get("receiving_yards", 0.0)
    return d.get("receiving_yards", 0.0)

LGBM_TARGET_COLS = {
    "QB": ["completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions", "rushing_yards", "rushing_tds"],
    "RB": ["carries", "rushing_yards", "rushing_tds", "receptions", "receiving_yards", "receiving_tds"],
    "WR": ["targets", "receptions", "receiving_yards", "receiving_tds"],
    "TE": ["targets", "receptions", "receiving_yards", "receiving_tds"],
}

BASELINE_DEF_COL = {
    "QB": {
        "completions": "completions",
        "attempts": "attempts",
        "passing_yards": "passing_yards",
        "passing_tds": "passing_tds",
        "passing_interceptions": "passing_interceptions",
        "rushing_yards": "rushing_yards",
        "rushing_tds": "rushing_tds",
    },
    "RB": {
        "carries": "carries",
        "rushing_yards": "rushing_yards",
        "rushing_tds": "rushing_tds",
        "receptions": "receptions",
        "receiving_yards": "receiving_yards",
        "receiving_tds": "receiving_tds",
    },
    "WR": {
        "targets": "targets",
        "receptions": "receptions",
        "receiving_yards": "receiving_yards",
        "receiving_tds": "receiving_tds",
    },
    "TE": {
        "targets": "targets",
        "receptions": "receptions",
        "receiving_yards": "receiving_yards",
        "receiving_tds": "receiving_tds",
    },
}

ALL_TARGET_STATS = sorted({col for cols in LGBM_TARGET_COLS.values() for col in cols})
USAGE_STATS = [
    "fantasy_points_ppr",
    "offense_snaps",
    "offense_pct",
    "target_share",
    "air_yards_share",
    "wopr",
    "receiving_air_yards",
    "carry_share",
    "passing_air_yards",
    "passing_epa",
    "passing_cpoe",
    "rushing_epa",
    "receiving_epa",
]
ROLL_METRICS = ALL_TARGET_STATS + USAGE_STATS

DEF_TRACK_COLS = sorted(set(ALL_TARGET_STATS + ["targets", "fantasy_points_ppr"]))


def _safe_float(val, default: float = 0.0) -> float:
    if val is None or pd.isna(val):
        return default
    return float(val)


def _norm_dc_all(seasons: list[int], sched_df: pd.DataFrame, ns: dict) -> pd.DataFrame:
    """Load and standardize depth charts across 2021-2026+ for depth_rank lookups."""
    norm_team = ns["normalize_team_abbr"]
    norm_pos = ns["normalize_position"]
    strip_name = ns["_strip_name_suffix"]
    frames = []

    legacy_seasons = [s for s in seasons if s <= 2024]
    espn_seasons = [s for s in seasons if s >= 2025]

    if legacy_seasons:
        dc_leg = nfl.load_depth_charts(legacy_seasons).to_pandas()
        if not dc_leg.empty and "club_code" in dc_leg.columns:
            if "formation" in dc_leg.columns:
                dc_leg = dc_leg[dc_leg["formation"] != "Defense"]
            if "depth_position" in dc_leg.columns:
                dc_leg = dc_leg[~dc_leg["depth_position"].isin(["KR", "PR"])]
            dc_leg["position"] = dc_leg["position"].map(norm_pos)
            dc_leg = dc_leg[dc_leg["position"].isin(["QB", "RB", "WR", "TE"])]
            frames.append(pd.DataFrame({
                "season": dc_leg["season"].astype(int),
                "week": pd.to_numeric(dc_leg["week"], errors="coerce").fillna(1).astype(int),
                "team": dc_leg["club_code"].map(norm_team),
                "position": dc_leg["position"],
                "gsis_id": dc_leg["gsis_id"].fillna("").astype(str).str.strip(),
                "clean_name": dc_leg["full_name"].map(strip_name),
                "depth_rank": pd.to_numeric(dc_leg["depth_team"], errors="coerce").fillna(99).astype(int),
            }))

    if espn_seasons:
        dc_espn = nfl.load_depth_charts(espn_seasons).to_pandas()
        if not dc_espn.empty and "dt" in dc_espn.columns:
            if "pos_grp" in dc_espn.columns:
                dc_espn = dc_espn[dc_espn["pos_grp"] != "Special Teams"]
            dc_espn["position"] = dc_espn["pos_abb"].map(norm_pos)
            dc_espn = dc_espn[dc_espn["position"].isin(["QB", "RB", "WR", "TE"])]
            dc_espn["team"] = dc_espn["team"].map(norm_team)
            dc_espn["dt_parsed"] = pd.to_datetime(dc_espn["dt"], utc=True, errors="coerce")
            dc_espn = dc_espn.dropna(subset=["dt_parsed"])
            dc_espn["season_dc"] = dc_espn["dt_parsed"].dt.year

            for yr in espn_seasons:
                yr_sched = sched_df[sched_df["season"] == yr]
                if yr_sched.empty:
                    continue
                yr_dc = dc_espn[dc_espn["season_dc"].isin([yr, yr + 1])].copy()
                if yr_dc.empty:
                    continue
                for wk, wg in yr_sched.groupby("week"):
                    wk_int = int(wk)
                    target_dt = pd.to_datetime(wg["gameday"], utc=True, errors="coerce").min() + pd.Timedelta(days=1)
                    snaps = []
                    for _, tgrp in yr_dc.groupby("team"):
                        prior = tgrp[tgrp["dt_parsed"] <= target_dt]
                        chosen = prior["dt_parsed"].max() if not prior.empty else tgrp["dt_parsed"].min()
                        snaps.append(tgrp[tgrp["dt_parsed"] == chosen])
                    if not snaps:
                        continue
                    wk_df = pd.concat(snaps, ignore_index=True)
                    frames.append(pd.DataFrame({
                        "season": yr,
                        "week": wk_int,
                        "team": wk_df["team"],
                        "position": wk_df["position"],
                        "gsis_id": wk_df["gsis_id"].fillna("").astype(str).str.strip(),
                        "clean_name": wk_df["player_name"].map(strip_name),
                        "depth_rank": pd.to_numeric(wk_df["pos_rank"], errors="coerce").fillna(99).astype(int),
                    }))

    if not frames:
        return pd.DataFrame(columns=["season", "week", "team", "position", "gsis_id", "clean_name", "depth_rank"])
    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["season", "week", "team", "depth_rank"]).reset_index(drop=True)
    return out


def _build_schedule_team_context(sched_df: pd.DataFrame, ns: dict) -> pd.DataFrame:
    """Expand NFL schedules into per-(season, week, team) Vegas, rest, and weather features."""
    norm_team = ns["normalize_team_abbr"]
    reg = sched_df[sched_df["game_type"] == "REG"].copy()
    reg["home_team"] = reg["home_team"].map(norm_team)
    reg["away_team"] = reg["away_team"].map(norm_team)

    rows = []
    for _, g in reg.iterrows():
        season = int(g["season"])
        week = int(g["week"])
        gid = str(g["game_id"])
        spread = _safe_float(g.get("spread_line"), 0.0)  # + = home favored
        total = _safe_float(g.get("total_line"), 44.0)
        if total <= 0:
            total = 44.0
        home_rest = _safe_float(g.get("home_rest"), 7.0)
        away_rest = _safe_float(g.get("away_rest"), 7.0)
        div_game = int(_safe_float(g.get("div_game"), 0.0))
        roof_str = str(g.get("roof") or "").strip().lower()
        is_dome = 1 if roof_str in {"dome", "closed"} else 0
        raw_temp = g.get("temp")
        raw_wind = g.get("wind")
        temp = 70.0 if (is_dome or pd.isna(raw_temp)) else float(raw_temp)
        wind = 0.0 if (is_dome or pd.isna(raw_wind)) else float(raw_wind)

        # Home row
        rows.append({
            "season": season,
            "week": week,
            "team": g["home_team"],
            "opp_team": g["away_team"],
            "game_id": gid,
            "gameday": str(g.get("gameday", "")),
            "gametime": str(g.get("gametime", "")),
            "away_score": g.get("away_score"),
            "home_score": g.get("home_score"),
            "is_home": 1,
            "team_spread": spread,
            "total_line": total,
            "implied_team_total": total / 2.0 + spread / 2.0,
            "implied_opp_total": total / 2.0 - spread / 2.0,
            "team_rest": home_rest,
            "opp_rest": away_rest,
            "rest_diff": home_rest - away_rest,
            "div_game": div_game,
            "is_dome": is_dome,
            "temp": temp,
            "wind": wind,
        })
        # Away row
        rows.append({
            "season": season,
            "week": week,
            "team": g["away_team"],
            "opp_team": g["home_team"],
            "game_id": gid,
            "gameday": str(g.get("gameday", "")),
            "gametime": str(g.get("gametime", "")),
            "away_score": g.get("away_score"),
            "home_score": g.get("home_score"),
            "is_home": 0,
            "team_spread": -spread,
            "total_line": total,
            "implied_team_total": total / 2.0 - spread / 2.0,
            "implied_opp_total": total / 2.0 + spread / 2.0,
            "team_rest": away_rest,
            "opp_rest": home_rest,
            "rest_diff": away_rest - home_rest,
            "div_game": div_game,
            "is_dome": is_dome,
            "temp": temp,
            "wind": wind,
        })
    return pd.DataFrame(rows).drop_duplicates(subset=["season", "week", "team"], keep="first").reset_index(drop=True)


def _compute_opp_defense_lookup(ps_df: pd.DataFrame, sched_team_df: pd.DataFrame, shrink_k: float = 4.0) -> pd.DataFrame:
    """Compute strictly leak-free, position-specific shrunk opponent defensive allowance multipliers."""
    # Aggregate actual allowed per (season, week, opp_team, position)
    agg = (
        ps_df.groupby(["season", "week", "opponent_team", "position"], as_index=False)[DEF_TRACK_COLS]
        .sum()
        .rename(columns={"opponent_team": "opp_team"})
    )

    # Full grid of all scheduled (season, week, opp_team, position) so unplayed/future weeks also get multipliers
    base_games = sched_team_df[["season", "week", "opp_team"]].drop_duplicates().copy()
    pos_df = pd.DataFrame({"position": ["QB", "RB", "WR", "TE"]})
    grid = base_games.merge(pos_df, how="cross")
    grid = grid.merge(agg, on=["season", "week", "opp_team", "position"], how="left")
    grid["has_played"] = grid[DEF_TRACK_COLS[0]].notna().astype(int)
    for col in DEF_TRACK_COLS:
        grid[col] = grid[col].fillna(0.0)
    grid = grid.sort_values(["opp_team", "position", "season", "week"]).reset_index(drop=True)

    # Cumulative allowed within season strictly before current week
    grp = grid.groupby(["opp_team", "position", "season"], sort=False)
    grid["prior_games_szn"] = grp["has_played"].cumsum() - grid["has_played"]
    for col in DEF_TRACK_COLS:
        grid[f"_team_cum_{col}"] = grp[col].cumsum() - grid[col]

    # Prior season full averages per (opp_team, position) for Week 1 / low-sample shrinkage
    szn_totals = grid[grid["has_played"] == 1].groupby(["season", "opp_team", "position"], as_index=False).agg(
        szn_games=("has_played", "sum"),
        **{col: (col, "mean") for col in DEF_TRACK_COLS},
    )
    prev_szn = szn_totals.copy()
    prev_szn["season"] = prev_szn["season"] + 1
    prev_szn = prev_szn.rename(columns={col: f"_prev_team_{col}" for col in DEF_TRACK_COLS}).drop(columns=["szn_games"])
    grid = grid.merge(prev_szn, on=["season", "opp_team", "position"], how="left")

    # League-wide average per (season, week, position) strictly prior to current week
    wk_league = (
        grid[grid["has_played"] == 1]
        .groupby(["season", "week", "position"], as_index=False)
        .agg(wk_games=("has_played", "sum"), **{col: (col, "sum") for col in DEF_TRACK_COLS})
    )
    wk_league = wk_league.sort_values(["position", "season", "week"]).reset_index(drop=True)
    # Use rolling prior across all seasons so Week 1 still has league average
    lgrp = wk_league.groupby("position", sort=False)
    wk_league["lg_cum_games"] = lgrp["wk_games"].cumsum() - wk_league["wk_games"]
    for col in DEF_TRACK_COLS:
        wk_league[f"_lg_cum_{col}"] = lgrp[col].cumsum() - wk_league[col]

    prev_lg_szn = szn_totals.groupby(["season", "position"], as_index=False)[DEF_TRACK_COLS].mean()
    prev_lg_szn["season"] = prev_lg_szn["season"] + 1
    prev_lg_szn = prev_lg_szn.rename(columns={col: f"_prev_lg_{col}" for col in DEF_TRACK_COLS})

    wk_league_cols = ["season", "week", "position", "lg_cum_games"] + [f"_lg_cum_{c}" for c in DEF_TRACK_COLS]
    grid = grid.merge(wk_league[wk_league_cols], on=["season", "week", "position"], how="left")
    grid = grid.sort_values(["position", "season", "week", "opp_team"]).reset_index(drop=True)
    # Propagate latest cumulative league totals into unplayed/future weeks within each position
    grid["lg_cum_games"] = grid.groupby("position", sort=False)["lg_cum_games"].ffill().fillna(0.0)
    for col in DEF_TRACK_COLS:
        grid[f"_lg_cum_{col}"] = grid.groupby("position", sort=False)[f"_lg_cum_{col}"].ffill().fillna(0.0)

    grid = grid.merge(prev_lg_szn, on=["season", "position"], how="left")

    n_games = grid["prior_games_szn"].to_numpy(dtype=float)
    lg_games = np.maximum(grid["lg_cum_games"].to_numpy(dtype=float), 1.0)
    for col in DEF_TRACK_COLS:
        lg_mean = grid[f"_lg_cum_{col}"].to_numpy(dtype=float) / lg_games
        prev_lg = grid[f"_prev_lg_{col}"].fillna(0.0).to_numpy(dtype=float)
        # Earliest games of first season fallback: use non-zero prior or dataset mean
        fallback_lg = np.where(lg_mean > 0, lg_mean, prev_lg)
        global_fallback = float(grid.loc[grid["has_played"] == 1, col].mean() or 1.0)
        fallback_lg = np.where(fallback_lg > 0, fallback_lg, global_fallback)

        prior_team = grid[f"_prev_team_{col}"].to_numpy(dtype=float)
        prior_anchor = np.where(np.isnan(prior_team) | (prior_team <= 0), fallback_lg, 0.5 * prior_team + 0.5 * fallback_lg)

        team_mean = np.where(n_games > 0, grid[f"_team_cum_{col}"].to_numpy(dtype=float) / np.maximum(n_games, 1.0), prior_anchor)
        shrunk_allowed = (n_games * team_mean + shrink_k * prior_anchor) / (n_games + shrink_k)
        mult = np.where(fallback_lg > 0, shrunk_allowed / fallback_lg, 1.0)
        grid[f"opp_def_{col}_mult"] = np.clip(mult, 0.5, 1.8)

    keep_cols = ["season", "week", "opp_team", "position"] + [f"opp_def_{c}_mult" for c in DEF_TRACK_COLS]
    return grid[keep_cols].drop_duplicates(subset=["season", "week", "opp_team", "position"], keep="first").reset_index(drop=True)


def _compute_availability_and_vacated(
    seasons: list[int],
    ps_df: pd.DataFrame,
    ns: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute per-(season, week, gsis_id/team_name) availability and team vacated workload."""
    norm_team = ns["normalize_team_abbr"]
    norm_pos = ns["normalize_position"]
    strip_name = ns["_strip_name_suffix"]
    classify = ns["_classify_availability"]
    clean_str = ns["_clean_str"]

    rw = nfl.load_rosters_weekly(seasons).to_pandas()
    inj = nfl.load_injuries(seasons).to_pandas()

    rw["team"] = rw["team"].map(norm_team)
    rw["position"] = rw["position"].map(norm_pos)
    rw["clean_name"] = rw["full_name"].map(strip_name)
    rw["gsis_id_clean"] = rw["gsis_id"].fillna("").astype(str).str.strip()
    rw_skill = rw[rw["position"].isin(["QB", "RB", "WR", "TE"])].copy()

    inj["team"] = inj["team"].map(norm_team)
    inj["position"] = inj["position"].map(norm_pos)
    inj["clean_name"] = inj["full_name"].map(strip_name)
    inj["gsis_id_clean"] = inj["gsis_id"].fillna("").astype(str).str.strip()
    inj_skill = inj[inj["position"].isin(["QB", "RB", "WR", "TE"])].copy()

    # Merge weekly rosters & injuries per (season, week, team, player)
    rw_sub = rw_skill[["season", "week", "team", "position", "gsis_id_clean", "clean_name", "status"]].copy()
    rw_sub["status"] = rw_sub["status"].fillna("ACT").astype(str).str.strip()
    rw_sub = rw_sub.drop_duplicates(subset=["season", "week", "team", "clean_name"], keep="first")

    inj_cols = ["season", "week", "team", "position", "gsis_id_clean", "clean_name", "report_status", "practice_status", "report_primary_injury", "practice_primary_injury"]
    inj_sub = inj_skill[inj_cols].drop_duplicates(subset=["season", "week", "team", "clean_name"], keep="first")

    avail = rw_sub.merge(
        inj_sub,
        on=["season", "week", "team", "clean_name"],
        how="outer",
        suffixes=("", "_inj"),
    )
    avail["position"] = avail["position"].fillna(avail["position_inj"]).fillna("WR")
    avail["gsis_id_clean"] = np.where(
        avail["gsis_id_clean"].fillna("") != "",
        avail["gsis_id_clean"].fillna(""),
        avail["gsis_id_clean_inj"].fillna(""),
    )
    avail["status"] = avail["status"].fillna("ACT")

    statuses = [
        classify(
            r.status,
            r.report_status,
            r.practice_status,
            r.report_primary_injury,
            r.practice_primary_injury,
        )
        for r in avail.itertuples(index=False)
    ]
    st_df = pd.DataFrame(statuses)
    avail["roster_status"] = st_df["roster_status"].values
    avail["injury_status"] = st_df["injury_status"].values
    avail["injury"] = st_df["injury"].values
    avail["availability_mult"] = st_df["availability_mult"].astype(float).values
    avail["is_limited"] = (avail["injury_status"] == "Limited").astype(int)
    avail["is_dnp_practice"] = avail["injury_status"].isin(["DNP (Practice)", "Questionable (DNP)"]).astype(int)
    avail["is_questionable"] = avail["injury_status"].isin(["Questionable", "Questionable (DNP)", "Doubtful"]).astype(int)
    avail["is_rest_day"] = (avail["injury_status"] == "Active (Rest)").astype(int)
    avail["time_idx"] = avail["season"].astype(int) * 100 + avail["week"].astype(int)

    # Vacated workload from teammates with av < 1.0 using strictly prior roll5 shares
    vac_candidates = avail[(avail["availability_mult"] < 1.0) & (avail["gsis_id_clean"] != "")].copy()
    vac_candidates["miss_weight"] = 1.0 - vac_candidates["availability_mult"]

    # Build strict chronological rolling5 shares on played games
    played_hist = ps_df[["player_id", "season", "week", "target_share", "carry_share", "air_yards_share"]].copy()
    played_hist = played_hist.sort_values(["player_id", "season", "week"]).reset_index(drop=True)
    pgrp = played_hist.groupby(["player_id", "season"], sort=False)
    played_hist["szn_roll5_tgt"] = pgrp["target_share"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    played_hist["szn_roll5_car"] = pgrp["carry_share"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    played_hist["szn_roll5_ay"] = pgrp["air_yards_share"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    played_hist["time_idx"] = played_hist["season"].astype(int) * 100 + played_hist["week"].astype(int)
    played_hist = played_hist.rename(columns={"player_id": "gsis_id_clean", "season": "played_season"}).sort_values("time_idx")

    vac_candidates = vac_candidates.sort_values("time_idx")
    vac_joined = pd.merge_asof(
        vac_candidates,
        played_hist[["gsis_id_clean", "played_season", "time_idx", "szn_roll5_tgt", "szn_roll5_car", "szn_roll5_ay"]],
        on="time_idx",
        by="gsis_id_clean",
        direction="backward",
        allow_exact_matches=False,
    )
    # Only count shares from earlier in the same season so long-term IR players aren't double-counted
    same_szn = vac_joined["season"] == vac_joined["played_season"]
    vac_joined = vac_joined[same_szn].copy()
    vac_joined["vac_tgt"] = vac_joined["miss_weight"] * vac_joined["szn_roll5_tgt"].fillna(0.0)
    vac_joined["vac_car"] = vac_joined["miss_weight"] * vac_joined["szn_roll5_car"].fillna(0.0)
    vac_joined["vac_ay"] = vac_joined["miss_weight"] * vac_joined["szn_roll5_ay"].fillna(0.0)

    team_vac = (
        vac_joined.groupby(["season", "week", "team"], as_index=False)[["vac_tgt", "vac_car", "vac_ay"]]
        .sum()
        .rename(columns={
            "vac_tgt": "vacated_team_target_share",
            "vac_car": "vacated_team_carry_share",
            "vac_ay": "vacated_team_air_yards_share",
        })
    )
    pos_vac = (
        vac_joined.groupby(["season", "week", "team", "position"], as_index=False)[["vac_tgt", "vac_car"]]
        .sum()
        .rename(columns={
            "vac_tgt": "vacated_same_pos_target_share",
            "vac_car": "vacated_same_pos_carry_share",
        })
    )
    avail_keep = avail[[
        "season", "week", "team", "position", "gsis_id_clean", "clean_name",
        "roster_status", "injury_status", "injury", "availability_mult",
        "is_limited", "is_dnp_practice", "is_questionable", "is_rest_day",
    ]].copy()
    return avail_keep, team_vac, pos_vac


class FeatureContext:
    """Cached multi-season leak-free feature dataset across 2021-present."""

    def __init__(self, seasons: list[int], ns: dict | None = None):
        self.seasons = sorted({int(s) for s in seasons})
        self.ns = ns or load_notebook_namespace(PROJECT_DIR / "FinalProject.ipynb")
        self._build()

    def _build(self) -> None:
        norm_team = self.ns["normalize_team_abbr"]
        norm_pos = self.ns["normalize_position"]
        strip_name = self.ns["_strip_name_suffix"]

        ps = nfl.load_player_stats(self.seasons, summary_level="week").to_pandas()
        ps = ps[ps["season_type"] == "REG"].copy()
        ps["position"] = ps["position"].map(norm_pos)
        ps = ps[ps["position"].isin(["QB", "RB", "WR", "TE"])].copy()
        ps["team"] = ps["team"].map(norm_team)
        ps["opponent_team"] = ps["opponent_team"].map(norm_team)
        ps["clean_name"] = ps["player_display_name"].map(strip_name)
        ps["player_id"] = ps["player_id"].fillna("").astype(str).str.strip()
        ps["season"] = ps["season"].astype(int)
        ps["week"] = ps["week"].astype(int)

        for col in ROLL_METRICS + ["targets"]:
            if col not in ps.columns:
                ps[col] = 0.0
            else:
                ps[col] = pd.to_numeric(ps[col], errors="coerce").fillna(0.0)

        # Per-team carry share
        team_carries = ps.groupby(["season", "week", "team"])["carries"].transform("sum")
        ps["carry_share"] = np.where(team_carries > 0, ps["carries"] / team_carries, 0.0)

        # Merge snap counts
        sn = nfl.load_snap_counts(self.seasons).to_pandas()
        sn = sn[sn["game_type"] == "REG"].copy()
        sn["team"] = sn["team"].map(norm_team)
        sn["clean_name"] = sn["player"].map(strip_name)
        sn["offense_snaps"] = pd.to_numeric(sn["offense_snaps"], errors="coerce").fillna(0.0)
        sn["offense_pct"] = pd.to_numeric(sn["offense_pct"], errors="coerce").fillna(0.0)
        sn_agg = (
            sn.sort_values("offense_snaps", ascending=False)
            .drop_duplicates(subset=["season", "week", "team", "clean_name"], keep="first")[
                ["season", "week", "team", "clean_name", "offense_snaps", "offense_pct"]
            ]
        )
        ps = ps.merge(sn_agg, on=["season", "week", "team", "clean_name"], how="left", suffixes=("_drop", ""))
        ps["offense_snaps"] = ps["offense_snaps"].fillna(0.0)
        ps["offense_pct"] = ps["offense_pct"].fillna(0.0)

        # Sort chronologically per player
        ps["time_idx"] = ps["season"] * 100 + ps["week"]
        ps = ps.sort_values(["player_id", "time_idx"]).reset_index(drop=True)
        self.ps_raw = ps[["season", "week", "team", "opponent_team", "position", "fantasy_points_ppr"]].copy()

        # Compute strictly prior shifted rolling features (shift(1)!)
        pgrp_all = ps.groupby("player_id", sort=False)
        pgrp_szn = ps.groupby(["player_id", "season"], sort=False)

        ps["career_games"] = pgrp_all.cumcount()
        ps["games_played_season"] = pgrp_szn.cumcount()
        ps["prev_time_idx"] = pgrp_all["time_idx"].shift(1).fillna(0).astype(int)
        ps["played_last_week"] = ((ps["time_idx"] - ps["prev_time_idx"]) == 1).astype(int)

        roll_feat_cols = ["career_games", "games_played_season", "played_last_week"]
        feat_dict = {}
        for col in ROLL_METRICS:
            s_prev = pgrp_all[col].shift(1)
            feat_dict[f"roll3_{col}"] = s_prev.groupby(ps["player_id"], sort=False).transform(lambda s: s.rolling(3, min_periods=1).mean())
            feat_dict[f"roll5_{col}"] = s_prev.groupby(ps["player_id"], sort=False).transform(lambda s: s.rolling(5, min_periods=1).mean())
            feat_dict[f"roll8_{col}"] = s_prev.groupby(ps["player_id"], sort=False).transform(lambda s: s.rolling(8, min_periods=1).mean())
            feat_dict[f"ewm4_{col}"] = s_prev.groupby(ps["player_id"], sort=False).transform(lambda s: s.ewm(span=4, min_periods=1).mean())
            szn_prev = pgrp_szn[col].shift(1)
            feat_dict[f"szn_mean_{col}"] = szn_prev.groupby([ps["player_id"], ps["season"]], sort=False).transform(lambda s: s.expanding(min_periods=1).mean())
            if col in ALL_TARGET_STATS or col in ("fantasy_points_ppr", "offense_pct", "target_share", "carry_share"):
                feat_dict[f"lag1_{col}"] = s_prev

        feat_df = pd.DataFrame(feat_dict, index=ps.index)
        ps = pd.concat([ps, feat_df], axis=1)
        self.roll_feature_names = list(feat_dict.keys()) + roll_feat_cols

        # Also precompute CURRENT (inclusive of latest played row) rolling vectors for future inference rows
        latest_dict = {}
        for col in ROLL_METRICS:
            s_cur = ps[col]
            latest_dict[f"cur_roll3_{col}"] = s_cur.groupby(ps["player_id"], sort=False).transform(lambda s: s.rolling(3, min_periods=1).mean())
            latest_dict[f"cur_roll5_{col}"] = s_cur.groupby(ps["player_id"], sort=False).transform(lambda s: s.rolling(5, min_periods=1).mean())
            latest_dict[f"cur_roll8_{col}"] = s_cur.groupby(ps["player_id"], sort=False).transform(lambda s: s.rolling(8, min_periods=1).mean())
            latest_dict[f"cur_ewm4_{col}"] = s_cur.groupby(ps["player_id"], sort=False).transform(lambda s: s.ewm(span=4, min_periods=1).mean())
            latest_dict[f"cur_szn_mean_{col}"] = s_cur.groupby([ps["player_id"], ps["season"]], sort=False).transform(lambda s: s.expanding(min_periods=1).mean())
            if col in ALL_TARGET_STATS or col in ("fantasy_points_ppr", "offense_pct", "target_share", "carry_share"):
                latest_dict[f"cur_lag1_{col}"] = s_cur
        latest_df = pd.DataFrame(latest_dict, index=ps.index)
        self.ps_history = pd.concat([ps[["player_id", "clean_name", "position", "season", "week", "time_idx", "career_games", "games_played_season"]], latest_df], axis=1)

        # Schedules, opponent defense (shrunk multipliers + PFR + defensive unit injuries + display context)
        self.sched_df = nfl.load_schedules(self.seasons).to_pandas()
        self.sched_team = _build_schedule_team_context(self.sched_df, self.ns)
        self.opp_def = _compute_opp_defense_lookup(ps, self.sched_team, shrink_k=4.0)
        self.dc_all = _norm_dc_all(self.seasons, self.sched_df, self.ns)
        self.avail_all, self.team_vac, self.pos_vac = _compute_availability_and_vacated(self.seasons, ps, self.ns)
        self.def_bundle = build_defense_feature_bundle(self.seasons, self.ps_raw, self.sched_team, self.avail_all, self.ns)
        self.active_def_cols = [
            c for g in ACTIVE_DEFENSE_GROUPS for c in self.def_bundle.feature_groups.get(g, [])
        ]
        self.all_model_def_cols = [f"opp_def_{c}_mult" for c in DEF_TRACK_COLS] + self.active_def_cols
        self.def_neutral_defaults = {
            **{f"opp_def_{c}_mult": 1.0 for c in DEF_TRACK_COLS},
            **{c: self.def_bundle.neutral_defaults[c] for c in self.active_def_cols},
        }

        # Assemble training DataFrame (only rows where career_games >= 1 so shift(1) is defined)
        train_df = ps[ps["career_games"] >= 1].copy()

        # Join schedule/Vegas context
        sched_cols = [
            "season", "week", "team", "is_home", "team_spread", "total_line",
            "implied_team_total", "implied_opp_total", "team_rest", "opp_rest",
            "rest_diff", "div_game", "is_dome", "temp", "wind",
        ]
        train_df = train_df.merge(self.sched_team[sched_cols], on=["season", "week", "team"], how="left")

        # Join position-specific shrunk opponent defense multipliers + winning advanced defense features (PFR + def_inj)
        train_df = train_df.merge(
            self.opp_def.rename(columns={"opp_team": "opponent_team"}),
            on=["season", "week", "opponent_team", "position"],
            how="left",
        )
        tdef_keep = ["season", "week", "opp_team"] + self.active_def_cols
        train_df = train_df.merge(
            self.def_bundle.team_def_features[tdef_keep].rename(columns={"opp_team": "opponent_team"}),
            on=["season", "week", "opponent_team"],
            how="left",
        )

        # Join depth_rank
        dc_id = self.dc_all[self.dc_all["gsis_id"] != ""].drop_duplicates(["season", "week", "team", "gsis_id"])
        train_df = train_df.merge(
            dc_id[["season", "week", "team", "gsis_id", "depth_rank"]].rename(columns={"gsis_id": "player_id"}),
            on=["season", "week", "team", "player_id"],
            how="left",
        )
        train_df["depth_rank"] = train_df["depth_rank"].fillna(99).astype(float)

        # Join player's own availability flags & vacated teammate workload
        av_id = self.avail_all[self.avail_all["gsis_id_clean"] != ""].drop_duplicates(["season", "week", "team", "gsis_id_clean"])
        train_df = train_df.merge(
            av_id[["season", "week", "team", "gsis_id_clean", "is_limited", "is_dnp_practice", "is_questionable", "is_rest_day"]].rename(columns={"gsis_id_clean": "player_id"}),
            on=["season", "week", "team", "player_id"],
            how="left",
        )
        for c in ("is_limited", "is_dnp_practice", "is_questionable", "is_rest_day"):
            train_df[c] = train_df[c].fillna(0).astype(int)

        train_df = train_df.merge(self.team_vac, on=["season", "week", "team"], how="left")
        train_df = train_df.merge(self.pos_vac, on=["season", "week", "team", "position"], how="left")
        vac_cols = [
            "vacated_team_target_share",
            "vacated_team_carry_share",
            "vacated_team_air_yards_share",
            "vacated_same_pos_target_share",
            "vacated_same_pos_carry_share",
        ]
        for c in vac_cols:
            train_df[c] = train_df[c].fillna(0.0)

        # Fill any missing context/defense columns
        for col, dval in self.def_neutral_defaults.items():
            train_df[col] = train_df[col].fillna(dval)
        for col in ("is_home", "team_spread", "total_line", "implied_team_total", "implied_opp_total", "team_rest", "opp_rest", "rest_diff", "div_game", "is_dome", "temp", "wind"):
            train_df[col] = train_df[col].fillna(train_df[col].median() if train_df[col].notna().any() else 0.0)

        self.context_feature_names = [
            "is_home", "team_spread", "total_line", "implied_team_total", "implied_opp_total",
            "team_rest", "opp_rest", "rest_diff", "div_game", "is_dome", "temp", "wind",
            "depth_rank", "is_limited", "is_dnp_practice", "is_questionable", "is_rest_day",
        ] + vac_cols + [f"opp_def_{c}_mult" for c in DEF_TRACK_COLS] + self.active_def_cols

        self.feature_cols = self.roll_feature_names + self.context_feature_names
        for col in self.feature_cols:
            train_df[col] = pd.to_numeric(train_df[col], errors="coerce").fillna(0.0)

        self.train_df = train_df.sort_values(["time_idx", "player_id"]).reset_index(drop=True)

    def build_inference_frame(self, season: int, week: int) -> pd.DataFrame:
        """Build leak-free feature matrix for every eligible offensive player in (season, week)."""
        target_idx = int(season) * 100 + int(week)
        dc = self.ns["get_depth_chart"](season, week).copy()
        strip_name = self.ns["_strip_name_suffix"]
        team_abbr_fn = self.ns["team_name_to_abbr"]

        # Map each depth-chart player to their latest played row strictly BEFORE (season, week)
        prior_hist = self.ps_history[self.ps_history["time_idx"] < target_idx].copy()
        latest_by_id = prior_hist.sort_values("time_idx").drop_duplicates("player_id", keep="last").set_index("player_id")
        latest_by_name = prior_hist.sort_values("time_idx").drop_duplicates(["clean_name", "position"], keep="last").set_index(["clean_name", "position"])

        week_sched = self.sched_team[(self.sched_team["season"] == season) & (self.sched_team["week"] == week)].set_index("team")
        opp_def_wk = self.opp_def[(self.opp_def["season"] == season) & (self.opp_def["week"] == week)].set_index(["opp_team", "position"])
        tdef_wk = self.def_bundle.team_def_features[
            (self.def_bundle.team_def_features["season"] == season) & (self.def_bundle.team_def_features["week"] == week)
        ].set_index("opp_team")
        pdef_wk = self.def_bundle.pos_def_features[
            (self.def_bundle.pos_def_features["season"] == season) & (self.def_bundle.pos_def_features["week"] == week)
        ].set_index(["opp_team", "position"]) if not self.def_bundle.pos_def_features.empty else pd.DataFrame()
        tvac_wk = self.team_vac[(self.team_vac["season"] == season) & (self.team_vac["week"] == week)].set_index("team")
        pvac_wk = self.pos_vac[(self.pos_vac["season"] == season) & (self.pos_vac["week"] == week)].set_index(["team", "position"])

        rows = []
        for _, r in dc.iterrows():
            team = str(r["team"])
            if team not in week_sched.index:
                continue
            pos = str(r["position"])
            if pos not in LGBM_TARGET_COLS:
                continue
            name = str(r["full_name"]).strip()
            clean = strip_name(name)
            gid = "" if pd.isna(r["gsis_id"]) else str(r["gsis_id"]).strip()

            hist_row = None
            if gid and gid in latest_by_id.index:
                hist_row = latest_by_id.loc[gid]
            elif (clean, pos) in latest_by_name.index:
                hist_row = latest_by_name.loc[(clean, pos)]

            if hist_row is None:
                continue

            g_info = week_sched.loc[team]
            opp_abbr = str(g_info["opp_team"])
            opp_full = self.ns["nfl_teams"].get(opp_abbr, opp_abbr)
            avail = self.ns["lookup_player_availability"](season, week, name, team=team, player_id=gid)

            rec = {
                "Name": name,
                "Position": pos,
                "Team": team,
                "Opponent": opp_full,
                "Opp_Abbr": opp_abbr,
                "Roster_Status": avail["roster_status"],
                "Injury_Status": avail["injury_status"],
                "Injury": avail["injury"],
                "Availability_Mult": float(avail["availability_mult"]),
                "game_id": str(g_info["game_id"]),
                "gameday": str(g_info["gameday"]),
                "gametime": str(g_info["gametime"]),
                "is_home": bool(g_info["is_home"]),
                "gsis_id": gid or str(hist_row["player_id"]),
                "depth_rank": float(r["depth_rank"]) if pd.notna(r["depth_rank"]) else 99.0,
                "career_games": float(hist_row["career_games"]) + 1.0,
                "games_played_season": (float(hist_row["games_played_season"]) + 1.0) if int(hist_row["season"]) == int(season) else 0.0,
                "played_last_week": 1.0 if (target_idx - int(hist_row["time_idx"])) == 1 else 0.0,
            }

            same_season = int(hist_row["season"]) == int(season)
            for col in ROLL_METRICS:
                rec[f"roll3_{col}"] = float(hist_row[f"cur_roll3_{col}"])
                rec[f"roll5_{col}"] = float(hist_row[f"cur_roll5_{col}"])
                rec[f"roll8_{col}"] = float(hist_row[f"cur_roll8_{col}"])
                rec[f"ewm4_{col}"] = float(hist_row[f"cur_ewm4_{col}"])
                rec[f"szn_mean_{col}"] = float(hist_row[f"cur_szn_mean_{col}"]) if same_season else float(hist_row[f"cur_roll5_{col}"])
                if f"cur_lag1_{col}" in hist_row.index:
                    rec[f"lag1_{col}"] = float(hist_row[f"cur_lag1_{col}"])

            for c in ("team_spread", "total_line", "implied_team_total", "implied_opp_total", "team_rest", "opp_rest", "rest_diff", "div_game", "is_dome", "temp", "wind"):
                rec[c] = float(g_info[c])

            rec["is_limited"] = 1 if avail["injury_status"] == "Limited" else 0
            rec["is_dnp_practice"] = 1 if avail["injury_status"] in ("DNP (Practice)", "Questionable (DNP)") else 0
            rec["is_questionable"] = 1 if avail["injury_status"] in ("Questionable", "Questionable (DNP)", "Doubtful") else 0
            rec["is_rest_day"] = 1 if avail["injury_status"] == "Active (Rest)" else 0

            # Vacated workload
            if team in tvac_wk.index:
                tvrow = tvac_wk.loc[team]
                for c in ("vacated_team_target_share", "vacated_team_carry_share", "vacated_team_air_yards_share"):
                    rec[c] = float(tvrow[c])
            else:
                for c in ("vacated_team_target_share", "vacated_team_carry_share", "vacated_team_air_yards_share"):
                    rec[c] = 0.0
            if (team, pos) in pvac_wk.index:
                pvrow = pvac_wk.loc[(team, pos)]
                for c in ("vacated_same_pos_target_share", "vacated_same_pos_carry_share"):
                    rec[c] = float(pvrow[c])
            else:
                for c in ("vacated_same_pos_target_share", "vacated_same_pos_carry_share"):
                    rec[c] = 0.0

            # Opponent defense multipliers + pruned PFR & defensive injury features + display context
            if (opp_abbr, pos) in opp_def_wk.index:
                drow = opp_def_wk.loc[(opp_abbr, pos)]
                for c in DEF_TRACK_COLS:
                    rec[f"opp_def_{c}_mult"] = float(drow[f"opp_def_{c}_mult"])
            else:
                for c in DEF_TRACK_COLS:
                    rec[f"opp_def_{c}_mult"] = 1.0

            if opp_abbr in tdef_wk.index:
                tdr = tdef_wk.loc[opp_abbr]
                for c in self.active_def_cols:
                    rec[c] = float(tdr[c])
                rec["Opp_Def_Pass_EPA"] = round(float(tdr.get("def_pass_epa", 0.0)), 3)
                rec["Opp_Def_Rush_EPA"] = round(float(tdr.get("def_rush_epa", 0.0)), 3)
                rec["Def_Pfr_Pressure_Rate"] = round(float(tdr.get("def_pfr_pressure_rate", 0.25)), 3)
                rec["Def_Pfr_Comp_Pct"] = round(float(tdr.get("def_pfr_comp_pct", 0.64)), 3)
                rec["Def_Pfr_Missed_Tackle_Pct"] = round(float(tdr.get("def_pfr_missed_tackle_pct", 0.09)), 3)
                rec["Def_Vac_Sec"] = round(float(tdr.get("def_vac_sec_snaps", 0.0)), 2)
                rec["Def_Vac_Front7"] = round(float(tdr.get("def_vac_front7_snaps", 0.0)), 2)
            else:
                for c in self.active_def_cols:
                    rec[c] = float(self.def_neutral_defaults[c])
                rec["Opp_Def_Pass_EPA"] = 0.0
                rec["Opp_Def_Rush_EPA"] = 0.0
                rec["Def_Pfr_Pressure_Rate"] = 0.25
                rec["Def_Pfr_Comp_Pct"] = 0.64
                rec["Def_Pfr_Missed_Tackle_Pct"] = 0.09
                rec["Def_Vac_Sec"] = 0.0
                rec["Def_Vac_Front7"] = 0.0

            if not pdef_wk.empty and (opp_abbr, pos) in pdef_wk.index:
                rec["Opp_Ridge_Pos_FPTS"] = round(float(pdef_wk.loc[(opp_abbr, pos), "ridge_def_pos_fpts"]), 2)
            else:
                rec["Opp_Ridge_Pos_FPTS"] = 0.0

            rows.append(rec)

        inf_df = pd.DataFrame(rows)
        if inf_df.empty:
            return inf_df
        for col in self.feature_cols:
            if col not in inf_df.columns:
                inf_df[col] = 0.0
            inf_df[col] = pd.to_numeric(inf_df[col], errors="coerce").fillna(0.0)
        return inf_df.reset_index(drop=True)


def _format_output_df(
    inf_df: pd.DataFrame,
    pred_matrix: dict[int, dict[str, float]],
    matchup_matrix: dict[int, dict] | None = None,
) -> pd.DataFrame:
    """Format predictions to the exact column order used by run_week_predictions.py, plus counterfactual defense metrics."""
    all_stat_cols = [
        "completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions",
        "carries", "rushing_yards", "rushing_tds",
        "targets", "receptions", "receiving_yards", "receiving_tds",
    ]
    meta_cols = [
        "Name", "Position", "Team", "Opponent",
        "Roster_Status", "Injury_Status", "Injury", "Availability_Mult",
        "game_id", "gameday", "gametime", "is_home",
    ]
    extra_cols = DEFENSE_DISPLAY_COLS if matchup_matrix is not None else []
    rows = []
    for idx, r in inf_df.iterrows():
        out = {c: r[c] for c in meta_cols}
        pos = r["Position"]
        pos_targets = set(LGBM_TARGET_COLS[pos])
        preds = pred_matrix[idx]
        for c in all_stat_cols:
            if c in pos_targets:
                out[c] = round(max(0.0, float(preds.get(c, 0.0))), 2)
            else:
                out[c] = np.nan
        if matchup_matrix is not None:
            mm = matchup_matrix.get(idx, {})
            for ec in DEFENSE_DISPLAY_COLS:
                if ec in mm:
                    out[ec] = mm[ec]
                elif ec in r.index:
                    out[ec] = r[ec]
                else:
                    out[ec] = "Neutral" if ec == "Matchup_Grade" else 0.0
        rows.append(out)
    df = pd.DataFrame(rows)
    return df[meta_cols + all_stat_cols + extra_cols]


def predict_rolling_baseline(
    ctx: FeatureContext,
    season: int,
    week: int,
    inf_df: pd.DataFrame | None = None,
    use_injury_adjustment: bool = True,
) -> pd.DataFrame:
    """Simple recency-weighted rolling baseline (0.6*roll5 + 0.4*szn_mean) * shrunk defense * availability."""
    if inf_df is None:
        inf_df = ctx.build_inference_frame(season, week)
    if inf_df.empty:
        return inf_df

    pred_matrix = {}
    for idx, r in inf_df.iterrows():
        pos = r["Position"]
        av = float(r["Availability_Mult"]) if use_injury_adjustment else 1.0
        preds = {}
        for col in LGBM_TARGET_COLS[pos]:
            if av == 0.0:
                preds[col] = 0.0
                continue
            r5 = float(r[f"roll5_{col}"])
            sm = float(r[f"szn_mean_{col}"])
            base_val = 0.6 * r5 + 0.4 * sm
            def_mult = float(r.get(f"opp_def_{col}_mult", 1.0))
            preds[col] = max(0.0, base_val * def_mult * av)
        pred_matrix[idx] = preds
    return _format_output_df(inf_df, pred_matrix)


def predict_lgbm_week(
    ctx: FeatureContext,
    season: int,
    week: int,
    inf_df: pd.DataFrame | None = None,
    seed: int = 42,
    use_injury_adjustment: bool = True,
    return_importances: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict]:
    """Train global per-(position, stat) LightGBM models strictly before (season, week) and predict."""
    if inf_df is None:
        inf_df = ctx.build_inference_frame(season, week)
    if inf_df.empty:
        return (inf_df, {}) if return_importances else inf_df

    target_idx = int(season) * 100 + int(week)
    prior_train = ctx.train_df[ctx.train_df["time_idx"] < target_idx]
    feature_cols = ctx.feature_cols
    pred_matrix = {idx: {} for idx in inf_df.index}
    neutral_matrix = {idx: {} for idx in inf_df.index}
    importances = {}

    for pos, targets in LGBM_TARGET_COLS.items():
        pos_train = prior_train[prior_train["position"] == pos].sort_values("time_idx")
        pos_inf_idx = inf_df.index[inf_df["Position"] == pos].tolist()
        if not pos_inf_idx or pos_train.empty:
            continue

        # Chronological 85/15 validation split for early stopping
        split = max(1, int(len(pos_train) * 0.85))
        X_tr = pos_train.iloc[:split][feature_cols].to_numpy(dtype=np.float32)
        X_va = pos_train.iloc[split:][feature_cols].to_numpy(dtype=np.float32)
        inf_slice = inf_df.loc[pos_inf_idx, feature_cols]
        X_inf = inf_slice.to_numpy(dtype=np.float32)
        inf_neutral = inf_slice.copy()
        for dcol, dval in ctx.def_neutral_defaults.items():
            if dcol in inf_neutral.columns:
                inf_neutral[dcol] = float(dval)
        X_inf_neutral = inf_neutral.to_numpy(dtype=np.float32)
        importances[pos] = {}

        for stat in targets:
            y_tr = pos_train.iloc[:split][stat].to_numpy(dtype=np.float32)
            y_va = pos_train.iloc[split:][stat].to_numpy(dtype=np.float32)

            model = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=400,
                learning_rate=0.035,
                num_leaves=31,
                min_child_samples=40,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=1.0,
                reg_lambda=5.0,
                random_state=seed,
                n_jobs=4,
                verbose=-1,
            )
            if len(X_va) >= 30:
                model.fit(
                    X_tr,
                    y_tr,
                    eval_set=[(X_va, y_va)],
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
            else:
                model.fit(X_tr, y_tr)

            raw_preds = np.maximum(0.0, model.predict(X_inf))
            neut_preds = np.maximum(0.0, model.predict(X_inf_neutral))
            for k, row_idx in enumerate(pos_inf_idx):
                av = float(inf_df.at[row_idx, "Availability_Mult"]) if use_injury_adjustment else 1.0
                pred_matrix[row_idx][stat] = 0.0 if av == 0.0 else float(raw_preds[k]) * av
                neutral_matrix[row_idx][stat] = 0.0 if av == 0.0 else float(neut_preds[k]) * av

            imp = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False).head(12)
            importances[pos][stat] = {str(k): int(v) for k, v in imp.items()}

    # Compute exact non-linear counterfactual Matchup Impact vs. league-average defense
    matchup_matrix: dict[int, dict] = {}
    for row_idx in inf_df.index:
        pos = str(inf_df.at[row_idx, "Position"])
        av = float(inf_df.at[row_idx, "Availability_Mult"]) if use_injury_adjustment else 1.0
        if av == 0.0:
            ppr_d = 0.0
            yds_d = 0.0
        else:
            ppr_d = round(_calc_full_ppr_dict(pos, pred_matrix[row_idx]) - _calc_full_ppr_dict(pos, neutral_matrix[row_idx]), 2)
            yds_d = round(_calc_primary_yds_dict(pos, pred_matrix[row_idx]) - _calc_primary_yds_dict(pos, neutral_matrix[row_idx]), 1)
        grade = "Favorable" if ppr_d >= 0.6 else ("Tough" if ppr_d <= -0.6 else "Neutral")
        matchup_matrix[row_idx] = {
            "Matchup_PPR_Delta": ppr_d,
            "Matchup_Yds_Delta": yds_d,
            "Matchup_Grade": grade,
        }

    out_df = _format_output_df(inf_df, pred_matrix, matchup_matrix=matchup_matrix)
    return (out_df, importances) if return_importances else out_df


def save_v2_outputs(df: pd.DataFrame, output_dir: Path, ns: dict) -> None:
    """Save all_predictions.csv and position-split CSVs using project schema."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rate_3dec = {"Opp_Def_Pass_EPA", "Opp_Def_Rush_EPA", "Def_Pfr_Pressure_Rate", "Def_Pfr_Comp_Pct", "Def_Pfr_Missed_Tackle_Pct"}
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != "is_home"]
    out_rounded = df.copy()
    for col in numeric_cols:
        out_rounded[col] = out_rounded[col].round(3 if col in rate_3dec else 2)
    out_rounded.to_csv(output_dir / "all_predictions.csv", index=False)

    sort_col_map = {
        "QB": "passing_yards",
        "RB": "rushing_yards",
        "WR": "receiving_yards",
        "TE": "receiving_yards",
    }
    pos_dfs = ns["separate_by_position_and_clean"](df)
    for pos in ["QB", "RB", "WR", "TE"]:
        pdf = pos_dfs.get(pos, pd.DataFrame()).copy()
        if pdf.empty:
            continue
        sc = sort_col_map.get(pos)
        if sc and sc in pdf.columns:
            pdf = pdf.sort_values(sc, ascending=False).reset_index(drop=True)
        for col in LGBM_TARGET_COLS[pos]:
            if col in pdf.columns:
                pdf[col] = pd.to_numeric(pdf[col], errors="coerce").fillna(0.0).round(2)
        pdf.to_csv(output_dir / f"{pos.lower()}_predictions.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Global LightGBM (& Rolling Baseline) NFL weekly predictions.")
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--week", type=int, default=14)
    parser.add_argument("--train-start", type=int, default=2021)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--also-baseline", action="store_true")
    parser.add_argument("--baseline-dir", type=Path, default=None)
    parser.add_argument("--no-injury-adjustment", action="store_true")
    args = parser.parse_args()

    out_dir = args.output_dir or (PROJECT_DIR / "outputs" / f"week_{args.week}_{args.season}" / "lgbm")
    seasons = list(range(int(args.train_start), int(args.season) + 1))

    ns = load_notebook_namespace(PROJECT_DIR / "FinalProject.ipynb")
    print(f"Building multi-season feature context ({seasons[0]}-{seasons[-1]}) for {args.season} Week {args.week}...")
    ctx = FeatureContext(seasons, ns=ns)
    inf_df = ctx.build_inference_frame(args.season, args.week)
    use_inj = not args.no_injury_adjustment

    lgbm_df = predict_lgbm_week(ctx, args.season, args.week, inf_df=inf_df, seed=args.seed, use_injury_adjustment=use_inj)
    save_v2_outputs(lgbm_df, out_dir, ns)
    print(
        f"LightGBM saved to {out_dir} | games={lgbm_df['game_id'].nunique()} | "
        f"players={len(lgbm_df)} | statuses={lgbm_df['Injury_Status'].value_counts().to_dict()}"
    )

    if args.also_baseline:
        b_dir = args.baseline_dir or (PROJECT_DIR / "outputs" / f"week_{args.week}_{args.season}" / "baseline")
        base_df = predict_rolling_baseline(ctx, args.season, args.week, inf_df=inf_df, use_injury_adjustment=use_inj)
        save_v2_outputs(base_df, b_dir, ns)
        print(f"Rolling Baseline saved to {b_dir} | players={len(base_df)}")


if __name__ == "__main__":
    main()
