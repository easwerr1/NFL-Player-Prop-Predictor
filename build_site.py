"""Build static JSON datasets and manifest for the week-by-week GitHub Pages dashboard."""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from run_week_predictions import load_notebook_namespace  # noqa: E402

WEEK_DIR_RE = re.compile(r"^week_(\d+)_(\d{4})$")

STAT_COLS = {
    "QB": ["completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions", "rushing_yards", "rushing_tds"],
    "RB": ["carries", "rushing_yards", "rushing_tds", "receptions", "receiving_yards", "receiving_tds"],
    "WR": ["targets", "receptions", "receiving_yards", "receiving_tds"],
    "TE": ["targets", "receptions", "receiving_yards", "receiving_tds"],
}

V1_STAT_COLS = {
    "QB": ["completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions"],
    "RB": ["carries", "rushing_yards", "rushing_tds", "receptions", "receiving_yards", "receiving_tds"],
    "WR": ["targets", "receptions", "receiving_yards", "receiving_tds"],
    "TE": ["targets", "receptions", "receiving_yards", "receiving_tds"],
}

HEADLINE_STAT = {
    "QB": "passing_yards",
    "RB": "rushing_yards",
    "WR": "receiving_yards",
    "TE": "receiving_yards",
}

STAT_LABELS = {
    "completions": "Completions",
    "attempts": "Pass Attempts",
    "passing_yards": "Passing Yards",
    "passing_tds": "Passing TDs",
    "passing_interceptions": "Interceptions",
    "carries": "Carries",
    "rushing_yards": "Rushing Yards",
    "rushing_tds": "Rushing TDs",
    "targets": "Targets",
    "receptions": "Receptions",
    "receiving_yards": "Receiving Yards",
    "receiving_tds": "Receiving TDs",
}

KEY_COLS = ["Name", "Position", "Team", "game_id"]
META_COLS = ["Opponent", "Roster_Status", "Injury_Status", "Injury", "Availability_Mult", "gameday", "gametime", "is_home"]
MERGE_COLS = [
    "Name", "Position", "Team", "Opponent",
    "Roster_Status", "Injury_Status", "Injury", "Availability_Mult",
    "game_id", "gameday", "gametime", "is_home",
]


def safe_num(val) -> float:
    return 0.0 if pd.isna(val) else round(float(val), 2)


def compute_fpts(pos: str, arr: list[float], include_qb_rush: bool = False) -> float:
    """Compute PPR FPTS from a player's positional stat array (passing-only QB by default for v1 fairness)."""
    if pos == "QB":
        pass_yds, pass_td, pass_int = arr[2], arr[3], arr[4]
        pts = pass_yds / 25.0 + pass_td * 4.0 - pass_int * 2.0
        if include_qb_rush and len(arr) >= 7:
            pts += arr[5] / 10.0 + arr[6] * 6.0
        return pts
    if pos == "RB":
        rush_yds, rush_td, rec, rec_yds, rec_td = arr[1], arr[2], arr[3], arr[4], arr[5]
        return rush_yds / 10.0 + rush_td * 6.0 + rec + rec_yds / 10.0 + rec_td * 6.0
    if pos in ("WR", "TE"):
        rec, rec_yds, rec_td = arr[1], arr[2], arr[3]
        return rec + rec_yds / 10.0 + rec_td * 6.0
    return 0.0


def safe_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    if len(y_true) < 2:
        return None
    if float(np.std(y_true)) == 0.0 or float(np.std(y_pred)) == 0.0:
        return None
    val = float(np.corrcoef(y_true, y_pred)[0, 1])
    return None if np.isnan(val) else round(val, 4)


def calc_error_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    if len(y_true) == 0:
        return {"meanActual": 0.0, "meanPred": 0.0, "mae": 0.0, "rmse": 0.0, "bias": 0.0, "r": None}
    diff = y_pred - y_true
    return {
        "meanActual": round(float(np.mean(y_true)), 2),
        "meanPred": round(float(np.mean(y_pred)), 2),
        "mae": round(float(np.mean(np.abs(diff))), 2),
        "rmse": round(float(np.sqrt(np.mean(diff ** 2))), 2),
        "bias": round(float(np.mean(diff)), 2),
        "r": safe_pearson(y_true, y_pred),
    }


def compare_series(
    y_true: np.ndarray,
    y_lstm: np.ndarray,
    y_rnn: np.ndarray,
    y_lgbm: np.ndarray | None = None,
) -> dict:
    """Compute LSTM, SimpleRNN, Consensus Avg, and optional LightGBM metrics plus H2H counts."""
    y_avg = 0.5 * (y_lstm + y_rnn)
    ml = calc_error_metrics(y_true, y_lstm)
    mr = calc_error_metrics(y_true, y_rnn)
    ma = calc_error_metrics(y_true, y_avg)

    el = np.abs(y_lstm - y_true)
    er = np.abs(y_rnn - y_true)
    tol = 1e-6
    lstm_wins = int(np.sum(el + tol < er))
    rnn_wins = int(np.sum(er + tol < el))
    ties = int(len(y_true) - lstm_wins - rnn_wins)

    out = {
        "n": int(len(y_true)),
        "actualMean": ml["meanActual"],
        "lstmMean": ml["meanPred"],
        "lstmMae": ml["mae"],
        "lstmRmse": ml["rmse"],
        "lstmBias": ml["bias"],
        "lstmR": ml["r"],
        "rnnMean": mr["meanPred"],
        "rnnMae": mr["mae"],
        "rnnRmse": mr["rmse"],
        "rnnBias": mr["bias"],
        "rnnR": mr["r"],
        "avgMean": ma["meanPred"],
        "avgMae": ma["mae"],
        "avgRmse": ma["rmse"],
        "avgBias": ma["bias"],
        "avgR": ma["r"],
        "lstmWins": lstm_wins,
        "rnnWins": rnn_wins,
        "ties": ties,
    }
    if y_lgbm is not None:
        mlg = calc_error_metrics(y_true, y_lgbm)
        elg = np.abs(y_lgbm - y_true)
        ea = np.abs(y_avg - y_true)
        lgbm_wins = int(np.sum(elg + tol < ea))
        avg_wins = int(np.sum(ea + tol < elg))
        lgbm_ties = int(len(y_true) - lgbm_wins - avg_wins)
        out.update({
            "lgbmMean": mlg["meanPred"],
            "lgbmMae": mlg["mae"],
            "lgbmRmse": mlg["rmse"],
            "lgbmBias": mlg["bias"],
            "lgbmR": mlg["r"],
            "lgbmWins": lgbm_wins,
            "avgVsLgbWins": avg_wins,
            "lgbmTies": lgbm_ties,
        })
    return out


def compute_backtest_summary(players_list: list[dict], final_game_ids: set[str], completed_games: int, total_games: int) -> dict | None:
    if completed_games == 0:
        return None

    in_final = [p for p in players_list if p["g"] in final_game_ids]
    active_played = [p for p in in_final if p["pl"] == 1 and p["av"] > 0.0]
    has_lgbm = any(p.get("lg") is not None for p in players_list)
    shared_active = [
        p for p in active_played
        if p["l"] is not None and p["r"] is not None and (not has_lgbm or p.get("lg") is not None)
    ]

    yt_all = np.array([compute_fpts(p["p"], p["a"]) for p in shared_active], dtype=float)
    yl_all = np.array([compute_fpts(p["p"], p["l"]) for p in shared_active], dtype=float)
    yr_all = np.array([compute_fpts(p["p"], p["r"]) for p in shared_active], dtype=float)
    ylg_all = np.array([compute_fpts(p["p"], p["lg"]) for p in shared_active], dtype=float) if has_lgbm else None
    overall = compare_series(yt_all, yl_all, yr_all, ylg_all)

    extra_lgbm = [p for p in active_played if p["l"] is None and p.get("lg") is not None]
    if extra_lgbm:
        ex_t = np.array([compute_fpts(p["p"], p["a"], include_qb_rush=True) for p in extra_lgbm], dtype=float)
        ex_p = np.array([compute_fpts(p["p"], p["lg"], include_qb_rush=True) for p in extra_lgbm], dtype=float)
        ex_m = calc_error_metrics(ex_t, ex_p)
        overall["lgbmExtraCount"] = len(extra_lgbm)
        overall["lgbmExtraMae"] = ex_m["mae"]
        overall["lgbmExtraR"] = ex_m["r"]

    by_position = {}
    for pos in ("QB", "RB", "WR", "TE"):
        sub = [p for p in shared_active if p["p"] == pos]
        h_stat = HEADLINE_STAT[pos]
        h_idx = STAT_COLS[pos].index(h_stat)
        yt = np.array([compute_fpts(pos, p["a"]) for p in sub], dtype=float)
        yl = np.array([compute_fpts(pos, p["l"]) for p in sub], dtype=float)
        yr = np.array([compute_fpts(pos, p["r"]) for p in sub], dtype=float)
        ylg = np.array([compute_fpts(pos, p["lg"]) for p in sub], dtype=float) if has_lgbm else None
        fpts_summary = compare_series(yt, yl, yr, ylg)

        ht = np.array([p["a"][h_idx] for p in sub], dtype=float)
        hl = np.array([p["l"][h_idx] for p in sub], dtype=float)
        hr = np.array([p["r"][h_idx] for p in sub], dtype=float)
        hm_l = calc_error_metrics(ht, hl)
        hm_r = calc_error_metrics(ht, hr)
        hm_lg = calc_error_metrics(ht, np.array([p["lg"][h_idx] for p in sub], dtype=float)) if has_lgbm else None

        stat_rows = []
        for s_idx, stat_key in enumerate(V1_STAT_COLS[pos]):
            st_true = np.array([p["a"][s_idx] for p in sub], dtype=float)
            st_l = np.array([p["l"][s_idx] for p in sub], dtype=float)
            st_r = np.array([p["r"][s_idx] for p in sub], dtype=float)
            st_lg = np.array([p["lg"][s_idx] for p in sub], dtype=float) if has_lgbm else None
            stat_entry = {
                "key": stat_key,
                "label": STAT_LABELS.get(stat_key, stat_key),
                **compare_series(st_true, st_l, st_r, st_lg),
            }
            stat_rows.append(stat_entry)

        pos_extra = {}
        if pos == "QB" and has_lgbm:
            sub_lg = [p for p in active_played if p["p"] == "QB" and p.get("lg") is not None]
            if sub_lg:
                full_t = np.array([compute_fpts("QB", p["a"], include_qb_rush=True) for p in sub_lg], dtype=float)
                full_lg = np.array([compute_fpts("QB", p["lg"], include_qb_rush=True) for p in sub_lg], dtype=float)
                fm_lg = calc_error_metrics(full_t, full_lg)
                pos_extra["qbFullLgbmMae"] = fm_lg["mae"]
                pos_extra["qbFullLgbmR"] = fm_lg["r"]
                for s_idx in (5, 6):
                    stat_key = STAT_COLS["QB"][s_idx]
                    rt = np.array([p["a"][s_idx] for p in sub_lg], dtype=float)
                    rlg = np.array([p["lg"][s_idx] for p in sub_lg], dtype=float)
                    rm = calc_error_metrics(rt, rlg)
                    stat_rows.append({
                        "key": stat_key,
                        "label": f"{STAT_LABELS.get(stat_key, stat_key)} (QB)",
                        "n": len(sub_lg),
                        "actualMean": rm["meanActual"],
                        "lstmMean": None, "lstmMae": None, "lstmRmse": None, "lstmBias": None, "lstmR": None,
                        "rnnMean": None, "rnnMae": None, "rnnRmse": None, "rnnBias": None, "rnnR": None,
                        "avgMean": None, "avgMae": None, "avgRmse": None, "avgBias": None, "avgR": None,
                        "lstmWins": None, "rnnWins": None, "ties": None,
                        "lgbmMean": rm["meanPred"],
                        "lgbmMae": rm["mae"],
                        "lgbmRmse": rm["rmse"],
                        "lgbmBias": rm["bias"],
                        "lgbmR": rm["r"],
                        "lgbmWins": None, "avgVsLgbWins": None, "lgbmTies": None,
                    })

        by_position[pos] = {
            **fpts_summary,
            "headlineStat": h_stat,
            "lstmHeadlineMae": hm_l["mae"],
            "rnnHeadlineMae": hm_r["mae"],
            **({"lgbmHeadlineMae": hm_lg["mae"]} if hm_lg is not None else {}),
            **pos_extra,
            "stats": stat_rows,
        }

    # Injury audit across players in completed games
    zeroed = [p for p in in_final if p["av"] == 0.0]
    false_zeros = sum(1 for p in zeroed if p["pl"] == 1 and any(abs(v) > 0.0 for v in (p["a"] or [])))
    zeroed_true_neg = len(zeroed) - false_zeros

    scaled = [p for p in in_final if 0.0 < p["av"] < 1.0 and p["l"] is not None and p["r"] is not None]
    if scaled:
        s_act = np.array([compute_fpts(p["p"], p["a"]) for p in scaled], dtype=float)
        s_l = np.array([compute_fpts(p["p"], p["l"]) for p in scaled], dtype=float)
        s_r = np.array([compute_fpts(p["p"], p["r"]) for p in scaled], dtype=float)
        av_arr = np.array([p["av"] for p in scaled], dtype=float)
        lstm_scaled_mae = round(float(np.mean(np.abs(s_l - s_act))), 2)
        lstm_unscaled_mae = round(float(np.mean(np.abs((s_l / av_arr) - s_act))), 2)
        rnn_scaled_mae = round(float(np.mean(np.abs(s_r - s_act))), 2)
        rnn_unscaled_mae = round(float(np.mean(np.abs((s_r / av_arr) - s_act))), 2)
        scaled_lg = [p for p in in_final if 0.0 < p["av"] < 1.0 and p.get("lg") is not None]
        if scaled_lg:
            slg_act = np.array([compute_fpts(p["p"], p["a"]) for p in scaled_lg], dtype=float)
            slg_p = np.array([compute_fpts(p["p"], p["lg"]) for p in scaled_lg], dtype=float)
            slg_av = np.array([p["av"] for p in scaled_lg], dtype=float)
            lgbm_scaled_mae = round(float(np.mean(np.abs(slg_p - slg_act))), 2)
            lgbm_unscaled_mae = round(float(np.mean(np.abs((slg_p / slg_av) - slg_act))), 2)
        else:
            lgbm_scaled_mae = lgbm_unscaled_mae = None
    else:
        lstm_scaled_mae = lstm_unscaled_mae = rnn_scaled_mae = rnn_unscaled_mae = lgbm_scaled_mae = lgbm_unscaled_mae = None

    injury_audit = {
        "zeroedTotal": len(zeroed),
        "zeroedTrueNeg": zeroed_true_neg,
        "falseZeros": false_zeros,
        "scaledTotal": len(scaled),
        "lstmScaledMae": lstm_scaled_mae,
        "lstmUnscaledMae": lstm_unscaled_mae,
        "rnnScaledMae": rnn_scaled_mae,
        "rnnUnscaledMae": rnn_unscaled_mae,
        "lgbmScaledMae": lgbm_scaled_mae,
        "lgbmUnscaledMae": lgbm_unscaled_mae,
    }

    return {
        "completedGames": completed_games,
        "totalGames": total_games,
        "hasLgbm": has_lgbm,
        "activePlayedCount": len(shared_active),
        "overall": overall,
        "byPosition": by_position,
        "injuryAudit": injury_audit,
    }


def build_week_payload(season: int, week: int, week_dir: Path, ns: dict) -> tuple[dict, dict]:
    lstm_df = pd.read_csv(week_dir / "all_predictions.csv")
    rnn_df = pd.read_csv(week_dir / "rnn" / "all_predictions.csv")
    for df in (lstm_df, rnn_df):
        df["Injury"] = df["Injury"].fillna("")

    merged = pd.merge(
        lstm_df,
        rnn_df,
        on=MERGE_COLS,
        suffixes=("_lstm", "_rnn"),
        how="inner",
        validate="one_to_one",
    )
    assert len(merged) == len(lstm_df), f"Week {season}-{week}: LSTM/RNN merge mismatch ({len(merged)} vs {len(lstm_df)})"

    lgbm_csv = week_dir / "lgbm" / "all_predictions.csv"
    has_lgbm = lgbm_csv.exists()
    all_stat_union = sorted({c for cols in STAT_COLS.values() for c in cols})

    if has_lgbm:
        lgbm_df = pd.read_csv(lgbm_csv)
        lgbm_df["Injury"] = lgbm_df["Injury"].fillna("")
        lg_extra_cols = [
            "Matchup_PPR_Delta", "Matchup_Yds_Delta", "Matchup_Grade",
            "Opp_Ridge_Pos_FPTS", "Opp_Def_Pass_EPA", "Opp_Def_Rush_EPA",
            "Def_Pfr_Pressure_Rate", "Def_Pfr_Comp_Pct", "Def_Pfr_Missed_Tackle_Pct",
            "Def_Vac_Sec", "Def_Vac_Front7",
        ]
        lgbm_renames = {c: f"{c}_lgbm" for c in META_COLS + all_stat_union + lg_extra_cols if c in lgbm_df.columns}
        merged["_has_v1"] = True
        lgbm_sub = lgbm_df[KEY_COLS + list(lgbm_renames.keys())].rename(columns=lgbm_renames)
        lgbm_sub["_has_lgbm"] = True
        merged = pd.merge(merged, lgbm_sub, on=KEY_COLS, how="outer", validate="one_to_one")
        for mc in META_COLS:
            lg_mc = f"{mc}_lgbm"
            if lg_mc in merged.columns:
                merged[mc] = merged[mc].combine_first(merged[lg_mc])
        merged["Injury"] = merged["Injury"].fillna("")
        merged["_has_v1"] = merged["_has_v1"].fillna(False).astype(bool)
        merged["_has_lgbm"] = merged["_has_lgbm"].fillna(False).astype(bool)
    else:
        merged["_has_v1"] = True
        merged["_has_lgbm"] = False

    vegas_path = week_dir / "vegas_lines.json"
    has_vegas = vegas_path.exists()
    vegas_bundle = json.loads(vegas_path.read_text(encoding="utf-8")) if has_vegas else None
    vegas_games = (vegas_bundle or {}).get("games", {})

    def_mult_df = ns["get_defensive_multipliers"](season, max(1, week - 1))
    games_df = ns["get_nfl_games"](season, week)
    nfl_teams = ns["nfl_teams"]
    team_name_to_abbr = ns["team_name_to_abbr"]
    strip_name = ns["_strip_name_suffix"]

    games_list = []
    final_game_ids = set()
    for _, g in games_df.iterrows():
        away_sc = None if pd.isna(g.get("away_score")) else int(round(float(g["away_score"])))
        home_sc = None if pd.isna(g.get("home_score")) else int(round(float(g["home_score"])))
        is_final = away_sc is not None and home_sc is not None
        gid = str(g["game_id"])
        if is_final:
            final_game_ids.add(gid)
        vg = vegas_games.get(gid)
        v_obj = None
        if vg:
            v_obj = {
                "sl": vg.get("spreadLabel"),
                "hs": vg.get("homeSpread"),
                "tot": vg.get("total"),
                "hml": vg.get("homeMl"),
                "aml": vg.get("awayMl"),
                "oo": vg.get("overOdds"),
                "uo": vg.get("underOdds"),
                "os": vg.get("openHomeSpread"),
                "ot": vg.get("openTotal"),
                "hi": vg.get("homeImplied"),
                "ai": vg.get("awayImplied"),
                "pv": vg.get("provider") or "DraftKings",
            }
        games_list.append({
            "id": gid,
            "day": str(g["gameday"]),
            "time": str(g["gametime"]),
            "away": str(g["away_team"]),
            "home": str(g["home_team"]),
            "awayScore": away_sc,
            "homeScore": home_sc,
            "final": is_final,
            "v": v_obj,
        })

    # Load depth chart + player stats for any completed games in this week
    actual_by_id = {}
    actual_by_team_clean = {}
    dc_by_exact = {}
    dc_by_clean = {}

    if final_game_ids:
        dc = ns["get_depth_chart"](season, week)
        for _, r in dc.iterrows():
            t = r["team"]
            pos = r["position"]
            name = str(r["full_name"]).strip()
            clean = strip_name(name)
            gid = "" if pd.isna(r["gsis_id"]) else str(r["gsis_id"]).strip()
            dc_by_exact.setdefault((t, pos, name), gid)
            dc_by_clean.setdefault((t, clean), gid)

        ps_all = ns["load_player_stats_df"](season)
        if not ps_all.empty:
            w_ps = ps_all[(ps_all["season_type"] == "REG") & (ps_all["week"] == week)].copy()
            if not w_ps.empty:
                w_ps["clean_name"] = w_ps["player_display_name"].map(strip_name)
                for _, r in w_ps.iterrows():
                    pid = "" if pd.isna(r.get("player_id")) else str(r["player_id"]).strip()
                    if pid:
                        actual_by_id[pid] = r
                    actual_by_team_clean[(r["team"], r["clean_name"])] = r

    props_by_player_key: dict[tuple[str, str, str], list[dict]] = {}
    player_id_by_key: dict[tuple[str, str, str], int] = {}
    if vegas_bundle:
        for pr in vegas_bundle.get("recommendations", []):
            pkey = (str(pr["gameId"]), str(pr["team"]), str(pr["name"]))
            props_by_player_key.setdefault(pkey, []).append({
                "k": pr["statKey"],
                "lb": pr["statLabel"],
                "ln": pr["line"],
                "ol": pr.get("openLine"),
                "pd": pr["lgbmPred"],
                "ed": pr["edge"],
                "z": pr["z"],
                "pk": pr["pick"],
                "wp": pr["winProb"],
                "ev": pr["evPct"],
                "tr": pr["tier"],
                "ag": 1 if pr.get("v1Agree") else 0,
                "ac": pr.get("actual"),
                "rs": pr.get("result"),
            })

    players_list = []
    for idx, r in merged.iterrows():
        pos = str(r["Position"])
        team = str(r["Team"])
        opp_abbr = team_name_to_abbr(str(r["Opponent"]))
        game_id = str(r["game_id"])
        v1_cols = V1_STAT_COLS[pos]
        full_cols = STAT_COLS[pos]

        has_v1 = bool(r["_has_v1"])
        has_lgbm_row = bool(r["_has_lgbm"])
        l_arr = [safe_num(r.get(f"{c}_lstm")) for c in v1_cols] if has_v1 else None
        r_arr = [safe_num(r.get(f"{c}_rnn")) for c in v1_cols] if has_v1 else None
        lg_arr = [safe_num(r.get(f"{c}_lgbm")) for c in full_cols] if has_lgbm_row else None

        av = round(float(r["Availability_Mult"]), 2)
        av_lg = round(float(r["Availability_Mult_lgbm"]), 2) if (has_lgbm_row and pd.notna(r.get("Availability_Mult_lgbm"))) else av
        if has_v1 and av == 0.0:
            assert all(v == 0.0 for v in (l_arr or []) + (r_arr or [])), f"Non-zero v1 stat for ruled-out player {r['Name']}"
        if has_lgbm_row and av_lg == 0.0:
            assert all(v == 0.0 for v in (lg_arr or [])), f"Non-zero LightGBM stat for ruled-out player {r['Name']}"
        all_vals = (l_arr or []) + (r_arr or []) + (lg_arr or [])
        assert all(v >= 0.0 for v in all_vals), f"Negative stat on {r['Name']}"

        mult_col = "rushing_yards" if pos == "RB" else "passing_yards"
        if not def_mult_df.empty and opp_abbr in def_mult_df.index and mult_col in def_mult_df.columns:
            def_mult = round(float(def_mult_df.loc[opp_abbr, mult_col]), 2)
        else:
            def_mult = 1.0

        a_arr = None
        played_flag = None
        if game_id in final_game_ids:
            name_str = str(r["Name"]).strip()
            clean = strip_name(name_str)
            gsis_id = dc_by_exact.get((team, pos, name_str)) or dc_by_clean.get((team, clean), "")
            act_row = actual_by_id.get(gsis_id) if gsis_id else None
            if act_row is None:
                act_row = actual_by_team_clean.get((team, clean))

            if act_row is not None:
                played_flag = 1
                a_arr = [safe_num(act_row.get(c, 0.0)) for c in full_cols]
            else:
                played_flag = 0
                a_arr = [0.0 for _ in full_cols]

        pid_int = int(idx)
        player_name_str = str(r["Name"])
        pkey = (game_id, team, player_name_str)
        player_id_by_key[pkey] = pid_int

        md_val = None
        myd_val = None
        mg_val = None
        od_obj = None
        if has_lgbm_row and pd.notna(r.get("Matchup_PPR_Delta_lgbm")):
            md_val = round(float(r["Matchup_PPR_Delta_lgbm"]), 2)
            myd_val = round(float(r["Matchup_Yds_Delta_lgbm"]), 1) if pd.notna(r.get("Matchup_Yds_Delta_lgbm")) else 0.0
            mg_val = str(r.get("Matchup_Grade_lgbm") or "Neutral")
            od_obj = {
                "pe": round(float(r["Opp_Def_Pass_EPA_lgbm"]), 3) if pd.notna(r.get("Opp_Def_Pass_EPA_lgbm")) else 0.0,
                "re": round(float(r["Opp_Def_Rush_EPA_lgbm"]), 3) if pd.notna(r.get("Opp_Def_Rush_EPA_lgbm")) else 0.0,
                "rp": round(float(r["Opp_Ridge_Pos_FPTS_lgbm"]), 2) if pd.notna(r.get("Opp_Ridge_Pos_FPTS_lgbm")) else 0.0,
                "pr": round(float(r["Def_Pfr_Pressure_Rate_lgbm"]), 3) if pd.notna(r.get("Def_Pfr_Pressure_Rate_lgbm")) else 0.25,
                "cp": round(float(r["Def_Pfr_Comp_Pct_lgbm"]), 3) if pd.notna(r.get("Def_Pfr_Comp_Pct_lgbm")) else 0.64,
                "mt": round(float(r["Def_Pfr_Missed_Tackle_Pct_lgbm"]), 3) if pd.notna(r.get("Def_Pfr_Missed_Tackle_Pct_lgbm")) else 0.09,
                "vs": round(float(r["Def_Vac_Sec_lgbm"]), 2) if pd.notna(r.get("Def_Vac_Sec_lgbm")) else 0.0,
                "vf": round(float(r["Def_Vac_Front7_lgbm"]), 2) if pd.notna(r.get("Def_Vac_Front7_lgbm")) else 0.0,
            }

        players_list.append({
            "id": pid_int,
            "n": player_name_str,
            "p": pos,
            "t": team,
            "o": opp_abbr,
            "g": game_id,
            "h": 1 if bool(r["is_home"]) else 0,
            "m": def_mult,
            "md": md_val,
            "myd": myd_val,
            "mg": mg_val,
            "od": od_obj,
            "rs": str(r["Roster_Status"]),
            "st": str(r["Injury_Status"]),
            "inj": "" if pd.isna(r["Injury"]) else str(r["Injury"]),
            "av": av,
            "l": l_arr,
            "r": r_arr,
            "lg": lg_arr,
            "a": a_arr,
            "pl": played_flag,
            "pr": props_by_player_key.get(pkey),
        })

    vegas_payload = None
    if vegas_bundle:
        compact_recs = []
        for pr in vegas_bundle.get("recommendations", []):
            pkey = (str(pr["gameId"]), str(pr["team"]), str(pr["name"]))
            compact_recs.append({
                "pid": player_id_by_key.get(pkey),
                "gid": pr["gameId"],
                "mu": pr["matchup"],
                "n": pr["name"],
                "p": pr["pos"],
                "t": pr["team"],
                "o": pr["opp"],
                "h": 1 if pr.get("isHome") else 0,
                "st": pr["injuryStatus"],
                "av": pr["av"],
                "k": pr["statKey"],
                "lb": pr["statLabel"],
                "ln": pr["line"],
                "ol": pr.get("openLine"),
                "pd": pr["lgbmPred"],
                "v1": pr.get("v1Avg"),
                "sg": pr["sigma"],
                "ed": pr["edge"],
                "ep": pr["edgePct"],
                "z": pr["z"],
                "pk": pr["pick"],
                "wp": pr["winProb"],
                "ev": pr["evPct"],
                "tr": pr["tier"],
                "ag": 1 if pr.get("v1Agree") else 0,
                "ac": pr.get("actual"),
                "rs": pr.get("result"),
            })
        vegas_payload = {
            "provider": vegas_bundle.get("provider"),
            "updatedAt": vegas_bundle.get("updatedAt"),
            "sigmas": vegas_bundle.get("sigmas"),
            "totalProps": vegas_bundle.get("totalProps", 0),
            "strongCount": vegas_bundle.get("strongCount", 0),
            "valueCount": vegas_bundle.get("valueCount", 0),
            "leanCount": vegas_bundle.get("leanCount", 0),
            "injuryRiskCount": vegas_bundle.get("injuryRiskCount", 0),
            "propBacktest": vegas_bundle.get("propBacktest"),
            "recommendations": compact_recs,
        }

    completed_games = len(final_game_ids)
    has_actuals = completed_games > 0
    backtest = compute_backtest_summary(players_list, final_game_ids, completed_games, len(games_list))

    week_id = f"{season}-{week}"
    payload = {
        "id": week_id,
        "season": season,
        "week": week,
        "label": f"{season} Week {week}",
        "teams": nfl_teams,
        "games": games_list,
        "hasActuals": has_actuals,
        "hasLgbm": has_lgbm,
        "hasVegas": has_vegas,
        "completedGames": completed_games,
        "backtest": backtest,
        "vegas": vegas_payload,
        "players": players_list,
    }

    meta = {
        "id": week_id,
        "season": season,
        "week": week,
        "label": f"{season} Week {week}",
        "file": f"week_{week}_{season}.json",
        "games": len(games_list),
        "completedGames": completed_games,
        "players": len(players_list),
        "hasActuals": has_actuals,
        "hasLgbm": has_lgbm,
        "hasVegas": has_vegas,
    }
    return payload, meta


def main() -> None:
    outputs_root = PROJECT_DIR / "outputs"
    docs_dir = PROJECT_DIR / "docs"
    data_dir = docs_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / ".nojekyll").write_text("", encoding="utf-8")

    discovered = []
    for entry in outputs_root.iterdir():
        if not entry.is_dir():
            continue
        m = WEEK_DIR_RE.match(entry.name)
        if not m:
            continue
        week, season = int(m.group(1)), int(m.group(2))
        if (entry / "all_predictions.csv").exists() and (entry / "rnn" / "all_predictions.csv").exists():
            discovered.append((season, week, entry))

    if not discovered:
        raise RuntimeError(f"No valid week_*_* prediction directories found under {outputs_root}")

    discovered.sort(key=lambda x: (x[0], x[1]), reverse=True)
    ns = load_notebook_namespace(PROJECT_DIR / "FinalProject.ipynb")

    weeks_meta = []
    for season, week, week_dir in discovered:
        payload, meta = build_week_payload(season, week, week_dir, ns)
        out_file = data_dir / meta["file"]
        out_text = json.dumps(payload, separators=(",", ":"))
        out_file.write_text(out_text, encoding="utf-8")
        weeks_meta.append(meta)
        print(
            f"Built {meta['label']} -> {out_file.name} ({len(out_text):,} bytes) | "
            f"games={meta['games']} (final={meta['completedGames']}) | players={meta['players']}"
        )

    manifest = {
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "defaultWeekId": weeks_meta[0]["id"],
        "weeks": weeks_meta,
    }
    manifest_file = data_dir / "manifest.json"
    manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote manifest: {manifest_file} ({len(weeks_meta)} weeks, default={manifest['defaultWeekId']})")


if __name__ == "__main__":
    main()
