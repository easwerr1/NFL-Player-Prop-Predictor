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

MERGE_COLS = [
    "Name", "Position", "Team", "Opponent",
    "Roster_Status", "Injury_Status", "Injury", "Availability_Mult",
    "game_id", "gameday", "gametime", "is_home",
]


def safe_num(val) -> float:
    return 0.0 if pd.isna(val) else round(float(val), 2)


def compute_fpts(pos: str, arr: list[float]) -> float:
    """Compute apples-to-apples PPR FPTS strictly from a player's positional stat array."""
    if pos == "QB":
        pass_yds, pass_td, pass_int = arr[2], arr[3], arr[4]
        return pass_yds / 25.0 + pass_td * 4.0 - pass_int * 2.0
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


def compare_series(y_true: np.ndarray, y_lstm: np.ndarray, y_rnn: np.ndarray) -> dict:
    """Compute LSTM, SimpleRNN, and Consensus Avg metrics plus head-to-head proximity counts."""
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

    return {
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


def compute_backtest_summary(players_list: list[dict], final_game_ids: set[str], completed_games: int, total_games: int) -> dict | None:
    if completed_games == 0:
        return None

    in_final = [p for p in players_list if p["g"] in final_game_ids]
    active_played = [p for p in in_final if p["pl"] == 1 and p["av"] > 0.0]

    yt_all = np.array([compute_fpts(p["p"], p["a"]) for p in active_played], dtype=float)
    yl_all = np.array([compute_fpts(p["p"], p["l"]) for p in active_played], dtype=float)
    yr_all = np.array([compute_fpts(p["p"], p["r"]) for p in active_played], dtype=float)
    overall = compare_series(yt_all, yl_all, yr_all)

    by_position = {}
    for pos in ("QB", "RB", "WR", "TE"):
        sub = [p for p in active_played if p["p"] == pos]
        h_stat = HEADLINE_STAT[pos]
        h_idx = STAT_COLS[pos].index(h_stat)
        yt = np.array([compute_fpts(pos, p["a"]) for p in sub], dtype=float)
        yl = np.array([compute_fpts(pos, p["l"]) for p in sub], dtype=float)
        yr = np.array([compute_fpts(pos, p["r"]) for p in sub], dtype=float)
        fpts_summary = compare_series(yt, yl, yr)

        ht = np.array([p["a"][h_idx] for p in sub], dtype=float)
        hl = np.array([p["l"][h_idx] for p in sub], dtype=float)
        hr = np.array([p["r"][h_idx] for p in sub], dtype=float)
        hm_l = calc_error_metrics(ht, hl)
        hm_r = calc_error_metrics(ht, hr)

        stat_rows = []
        for s_idx, stat_key in enumerate(STAT_COLS[pos]):
            st_true = np.array([p["a"][s_idx] for p in sub], dtype=float)
            st_l = np.array([p["l"][s_idx] for p in sub], dtype=float)
            st_r = np.array([p["r"][s_idx] for p in sub], dtype=float)
            stat_entry = {
                "key": stat_key,
                "label": STAT_LABELS.get(stat_key, stat_key),
                **compare_series(st_true, st_l, st_r),
            }
            stat_rows.append(stat_entry)

        by_position[pos] = {
            **fpts_summary,
            "headlineStat": h_stat,
            "lstmHeadlineMae": hm_l["mae"],
            "rnnHeadlineMae": hm_r["mae"],
            "stats": stat_rows,
        }

    # Injury audit across players in completed games
    zeroed = [p for p in in_final if p["av"] == 0.0]
    false_zeros = sum(1 for p in zeroed if p["pl"] == 1 and any(abs(v) > 0.0 for v in (p["a"] or [])))
    zeroed_true_neg = len(zeroed) - false_zeros

    scaled = [p for p in in_final if 0.0 < p["av"] < 1.0]
    if scaled:
        s_act = np.array([compute_fpts(p["p"], p["a"]) for p in scaled], dtype=float)
        s_l = np.array([compute_fpts(p["p"], p["l"]) for p in scaled], dtype=float)
        s_r = np.array([compute_fpts(p["p"], p["r"]) for p in scaled], dtype=float)
        av_arr = np.array([p["av"] for p in scaled], dtype=float)
        lstm_scaled_mae = round(float(np.mean(np.abs(s_l - s_act))), 2)
        lstm_unscaled_mae = round(float(np.mean(np.abs((s_l / av_arr) - s_act))), 2)
        rnn_scaled_mae = round(float(np.mean(np.abs(s_r - s_act))), 2)
        rnn_unscaled_mae = round(float(np.mean(np.abs((s_r / av_arr) - s_act))), 2)
    else:
        lstm_scaled_mae = lstm_unscaled_mae = rnn_scaled_mae = rnn_unscaled_mae = None

    injury_audit = {
        "zeroedTotal": len(zeroed),
        "zeroedTrueNeg": zeroed_true_neg,
        "falseZeros": false_zeros,
        "scaledTotal": len(scaled),
        "lstmScaledMae": lstm_scaled_mae,
        "lstmUnscaledMae": lstm_unscaled_mae,
        "rnnScaledMae": rnn_scaled_mae,
        "rnnUnscaledMae": rnn_unscaled_mae,
    }

    return {
        "completedGames": completed_games,
        "totalGames": total_games,
        "activePlayedCount": len(active_played),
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
        games_list.append({
            "id": gid,
            "day": str(g["gameday"]),
            "time": str(g["gametime"]),
            "away": str(g["away_team"]),
            "home": str(g["home_team"]),
            "awayScore": away_sc,
            "homeScore": home_sc,
            "final": is_final,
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

    players_list = []
    for idx, r in merged.iterrows():
        pos = str(r["Position"])
        team = str(r["Team"])
        opp_abbr = team_name_to_abbr(str(r["Opponent"]))
        game_id = str(r["game_id"])
        cols = STAT_COLS[pos]

        l_arr = [safe_num(r.get(f"{c}_lstm")) for c in cols]
        r_arr = [safe_num(r.get(f"{c}_rnn")) for c in cols]
        av = round(float(r["Availability_Mult"]), 2)
        if av == 0.0:
            assert all(v == 0.0 for v in l_arr + r_arr), f"Non-zero stat for ruled-out player {r['Name']}"
        assert all(v >= 0.0 for v in l_arr + r_arr), f"Negative stat on {r['Name']}"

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
                a_arr = [safe_num(act_row.get(c, 0.0)) for c in cols]
            else:
                played_flag = 0
                a_arr = [0.0 for _ in cols]

        players_list.append({
            "id": idx,
            "n": str(r["Name"]),
            "p": pos,
            "t": team,
            "o": opp_abbr,
            "g": game_id,
            "h": 1 if bool(r["is_home"]) else 0,
            "m": def_mult,
            "rs": str(r["Roster_Status"]),
            "st": str(r["Injury_Status"]),
            "inj": "" if pd.isna(r["Injury"]) else str(r["Injury"]),
            "av": av,
            "l": l_arr,
            "r": r_arr,
            "a": a_arr,
            "pl": played_flag,
        })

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
        "completedGames": completed_games,
        "backtest": backtest,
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
