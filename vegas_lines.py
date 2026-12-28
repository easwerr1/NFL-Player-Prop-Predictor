"""Fetch Vegas game lines & DraftKings (ESPN public API) NFL player props, score LightGBM edges, and backtest picks."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import nflreadpy as nfl
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from run_week_predictions import load_notebook_namespace  # noqa: E402

ESPN_TO_NFLVERSE_TEAM = {
    "LAR": "LA",
    "WSH": "WAS",
    "JAC": "JAX",
}

NFLVERSE_TO_ESPN_TEAM = {v: k for k, v in ESPN_TO_NFLVERSE_TEAM.items()}

ESPN_PROP_TYPE_MAP = {
    "8": ("passing_yards", "Passing Yards"),
    "9": ("completions", "Completions"),
    "10": ("passing_tds", "Passing TDs"),
    "11": ("carries", "Carries"),
    "12": ("rushing_yards", "Rushing Yards"),
    "13": ("receiving_yards", "Receiving Yards"),
    "14": ("receptions", "Receptions"),
    "15": ("passing_interceptions", "Interceptions"),
    "16": ("attempts", "Pass Attempts"),
    "20": ("scrimmage_yards", "Rush + Rec Yards"),
}

POS_ALLOWED_PROPS = {
    "QB": {"passing_yards", "completions", "attempts", "passing_tds", "passing_interceptions", "rushing_yards"},
    "RB": {"carries", "rushing_yards", "receptions", "receiving_yards", "scrimmage_yards"},
    "WR": {"receptions", "receiving_yards"},
    "TE": {"receptions", "receiving_yards"},
}

DEFAULT_PROP_SIGMAS = {
    "QB": {
        "completions": 6.94,
        "attempts": 10.14,
        "passing_yards": 79.96,
        "passing_tds": 1.07,
        "passing_interceptions": 0.87,
        "rushing_yards": 16.92,
    },
    "RB": {
        "carries": 4.69,
        "rushing_yards": 28.08,
        "receptions": 1.48,
        "receiving_yards": 15.65,
        "scrimmage_yards": 32.15,
    },
    "WR": {
        "receptions": 1.79,
        "receiving_yards": 28.60,
    },
    "TE": {
        "receptions": 1.62,
        "receiving_yards": 20.69,
    },
}

DEFAULT_ODDS = -110
PAYOUT_AT_110 = 100.0 / 110.0


def _http_get_json(url: str, timeout: int = 12) -> dict:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; NFL-Player-Prop-Predictor/2.0)",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _norm_team(abbr: str | None) -> str:
    s = str(abbr or "").strip().upper()
    return ESPN_TO_NFLVERSE_TEAM.get(s, s)


def _norm_espn_id(val) -> str:
    if val is None or pd.isna(val):
        return ""
    s = str(val).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return "" if s.lower() in ("nan", "none", "") else s


def _safe_float(val) -> float | None:
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
    except TypeError:
        pass
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _safe_int(val) -> int | None:
    f = _safe_float(val)
    return None if f is None else int(round(f))


def load_empirical_sigmas() -> dict[str, dict[str, float]]:
    """Load out-of-sample LightGBM RMSE per (position, stat) from latest ablation/benchmark JSON."""
    sigmas = {pos: dict(vals) for pos, vals in DEFAULT_PROP_SIGMAS.items()}
    lean_file = PROJECT_DIR / "outputs" / "benchmarks" / "defense_lean_combos_2026.json"
    if lean_file.exists():
        try:
            ldata = json.loads(lean_file.read_text(encoding="utf-8"))
            by_pos = (ldata.get("L3_pfr_def_inj", {}).get("metrics", {}) or {}).get("by_position", {})
            for pos, pdata in by_pos.items():
                if pos not in sigmas:
                    continue
                for stat, sm in (pdata.get("props") or {}).items():
                    rmse = _safe_float(sm.get("rmse"))
                    if rmse and rmse > 0.1:
                        sigmas[pos][stat] = round(rmse, 2)
            if "rushing_yards" in sigmas["RB"] and "receiving_yards" in sigmas["RB"]:
                sigmas["RB"]["scrimmage_yards"] = round(
                    math.sqrt(sigmas["RB"]["rushing_yards"] ** 2 + sigmas["RB"]["receiving_yards"] ** 2),
                    2,
                )
            return sigmas
        except Exception:
            pass
    bench_file = PROJECT_DIR / "outputs" / "benchmarks" / "model_benchmark_2026_w6_w13.json"
    if bench_file.exists():
        try:
            data = json.loads(bench_file.read_text(encoding="utf-8"))
            by_pos = data.get("w6_w13_by_position", {})
            for pos, pdata in by_pos.items():
                if pos not in sigmas:
                    continue
                props = pdata.get("props", {})
                for stat, sm in props.items():
                    rmse = _safe_float(sm.get("lgbRmse"))
                    if rmse and rmse > 0.1:
                        sigmas[pos][stat] = round(rmse, 2)
            # Derived RB Rush + Rec Yards RMSE
            if "rushing_yards" in sigmas["RB"] and "receiving_yards" in sigmas["RB"]:
                sigmas["RB"]["scrimmage_yards"] = round(
                    math.sqrt(sigmas["RB"]["rushing_yards"] ** 2 + sigmas["RB"]["receiving_yards"] ** 2),
                    2,
                )
        except Exception:
            pass
    return sigmas


def fetch_week_game_lines(season: int, week: int, ns: dict) -> dict[str, dict]:
    """Build per-game Vegas lines keyed by game_id, merging nflreadpy schedules with ESPN DraftKings odds."""
    sched_df = nfl.load_schedules([int(season)]).to_pandas()
    type_col = "game_type" if "game_type" in sched_df.columns else "season_type"
    if type_col in sched_df.columns:
        sched_df = sched_df[sched_df[type_col] == "REG"]
    w_sched = sched_df[(sched_df["season"] == int(season)) & (sched_df["week"] == int(week))].copy()
    if w_sched.empty:
        return {}

    # Query ESPN scoreboard (gives espn_event_id + DraftKings live/open odds)
    espn_by_matchup: dict[tuple[str, str], dict] = {}
    try:
        sb_url = (
            f"https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
            f"?seasontype=2&week={int(week)}&dates={int(season)}"
        )
        sb = _http_get_json(sb_url, timeout=15)
        for ev in sb.get("events", []):
            eid = str(ev.get("id", ""))
            comp = (ev.get("competitions") or [{}])[0]
            away_t = home_t = ""
            for c in comp.get("competitors", []):
                ab = _norm_team(c.get("team", {}).get("abbreviation"))
                if c.get("homeAway") == "home":
                    home_t = ab
                elif c.get("homeAway") == "away":
                    away_t = ab
            if not (away_t and home_t and eid):
                continue

            odds_item = (comp.get("odds") or [{}])[0]
            provider_name = str(odds_item.get("provider", {}).get("name") or "DraftKings")
            open_spread = open_total = None
            cur_home_ml = cur_away_ml = cur_over_odds = cur_under_odds = None
            cur_total = _safe_float(odds_item.get("overUnder"))
            cur_details = str(odds_item.get("details") or "").strip()

            # Fetch detailed event DraftKings odds node to get open vs current spread/total & moneylines
            try:
                od = _http_get_json(
                    f"https://sports.core.api.espn.com/v2/sports/football/leagues/nfl/events/{eid}/competitions/{eid}/odds/100",
                    timeout=10,
                )
                provider_name = str(od.get("provider", {}).get("name") or provider_name)
                cur_total = _safe_float(od.get("overUnder")) or cur_total
                cur_details = str(od.get("details") or cur_details).strip()
                cur_over_odds = _safe_int(od.get("overOdds"))
                cur_under_odds = _safe_int(od.get("underOdds"))
                cur_home_ml = _safe_int(od.get("homeTeamOdds", {}).get("moneyLine"))
                cur_away_ml = _safe_int(od.get("awayTeamOdds", {}).get("moneyLine"))
                open_obj = od.get("open", {}) or {}
                open_total = _safe_float((open_obj.get("total") or {}).get("american"))
                if open_total is None:
                    # Sometimes ESPN nests over/under open line as alternate displayValue
                    open_total = _safe_float((od.get("total") or {}).get("over", {}).get("open", {}).get("line"))
                # Open spread if available in pointSpread.home.open.line
                ps_node = od.get("pointSpread") or {}
                open_home_sp = _safe_float((ps_node.get("home") or {}).get("open", {}).get("line"))
                open_sp_alt = _safe_float((od.get("homeTeamOdds") or {}).get("open", {}).get("pointSpread", {}).get("american"))
                open_home_fav = (od.get("homeTeamOdds") or {}).get("open", {}).get("favorite")
                open_cur_fav = (od.get("homeTeamOdds") or {}).get("favorite")
                if open_home_sp is not None:
                    open_spread = open_home_sp
                elif open_sp_alt is not None and open_home_fav == open_cur_fav:
                    open_spread = open_sp_alt
                elif open_sp_alt is not None:
                    open_spread = round(-open_sp_alt, 1)
                else:
                    open_spread = None
            except Exception:
                pass

            espn_by_matchup[(away_t, home_t)] = {
                "espnEventId": eid,
                "provider": provider_name,
                "espnTotal": cur_total,
                "espnDetails": cur_details,
                "espnOverOdds": cur_over_odds,
                "espnUnderOdds": cur_under_odds,
                "espnHomeMl": cur_home_ml,
                "espnAwayMl": cur_away_ml,
                "openHomeSpread": open_spread,
                "openTotal": open_total,
            }
    except Exception as exc:
        print(f"Warning: ESPN scoreboard fetch failed for {season} Week {week}: {exc}")

    game_lines: dict[str, dict] = {}
    for _, r in w_sched.iterrows():
        gid = str(r["game_id"])
        away = str(r["away_team"])
        home = str(r["home_team"])
        espn = espn_by_matchup.get((away, home), {})

        # nflreadpy sign convention: spread_line > 0 => home favored by spread_line
        raw_spread = _safe_float(r.get("spread_line"))
        total_line = _safe_float(espn.get("espnTotal")) or _safe_float(r.get("total_line"))
        home_ml = espn.get("espnHomeMl") if espn.get("espnHomeMl") is not None else _safe_int(r.get("home_moneyline"))
        away_ml = espn.get("espnAwayMl") if espn.get("espnAwayMl") is not None else _safe_int(r.get("away_moneyline"))
        over_odds = espn.get("espnOverOdds") if espn.get("espnOverOdds") is not None else (_safe_int(r.get("over_odds")) or DEFAULT_ODDS)
        under_odds = espn.get("espnUnderOdds") if espn.get("espnUnderOdds") is not None else (_safe_int(r.get("under_odds")) or DEFAULT_ODDS)

        # Parse signed homeSpread: negative means home favored, positive means away favored
        home_spread = None
        if raw_spread is not None:
            home_spread = round(-raw_spread, 1)

        fav_team = None
        fav_spread = None
        spread_label = "PK"
        if home_spread is not None:
            if abs(home_spread) < 1e-6:
                fav_team = "PK"
                fav_spread = 0.0
                spread_label = "PK"
            elif home_spread < 0:
                fav_team = home
                fav_spread = round(home_spread, 1)
                spread_label = f"{home} {fav_spread:+.1f}"
            else:
                fav_team = away
                fav_spread = round(-home_spread, 1)
                spread_label = f"{away} {fav_spread:+.1f}"

        home_imp = away_imp = None
        if total_line is not None and home_spread is not None:
            # home_spread is negative when home is favored => home_imp = (total - home_spread)/2
            home_imp = round((total_line - home_spread) / 2.0, 1)
            away_imp = round((total_line + home_spread) / 2.0, 1)

        game_lines[gid] = {
            "gameId": gid,
            "away": away,
            "home": home,
            "espnEventId": espn.get("espnEventId"),
            "provider": espn.get("provider") or "DraftKings",
            "favTeam": fav_team,
            "favSpread": fav_spread,
            "homeSpread": home_spread,
            "spreadLabel": espn.get("espnDetails") or spread_label,
            "total": round(total_line, 1) if total_line is not None else None,
            "openHomeSpread": espn.get("openHomeSpread"),
            "openTotal": espn.get("openTotal"),
            "homeMl": home_ml,
            "awayMl": away_ml,
            "overOdds": over_odds,
            "underOdds": under_odds,
            "homeSpreadOdds": _safe_int(r.get("home_spread_odds")) or DEFAULT_ODDS,
            "awaySpreadOdds": _safe_int(r.get("away_spread_odds")) or DEFAULT_ODDS,
            "homeImplied": home_imp,
            "awayImplied": away_imp,
        }
    return game_lines


def _fetch_single_event_props(gid: str, eid: str) -> tuple[str, list[dict]]:
    """Fetch offensive DraftKings propBets items for one ESPN event."""
    dedup: dict[tuple[str, str], dict] = {}
    url_base = f"https://sports.core.api.espn.com/v2/sports/football/leagues/nfl/events/{eid}/competitions/{eid}/odds/100/propBets?limit=500"
    page = 1
    page_count = 1
    while page <= page_count and page <= 4:
        data = _http_get_json(f"{url_base}&page={page}", timeout=15)
        page_count = int(data.get("pageCount") or 1)
        items = data.get("items") or []
        found_on_page = 0
        for it in items:
            t_info = it.get("type") or {}
            tid = str(t_info.get("id") or "")
            if tid not in ESPN_PROP_TYPE_MAP:
                continue
            ref = str((it.get("athlete") or {}).get("$ref") or "")
            m = re.search(r"/athletes/(\d+)", ref)
            if not m:
                continue
            espn_athlete_id = m.group(1)
            cur_val = _safe_float(((it.get("current") or {}).get("target") or {}).get("value"))
            if cur_val is None:
                continue
            open_val = _safe_float(((it.get("open") or {}).get("target") or {}).get("value"))
            found_on_page += 1
            stat_key, stat_label = ESPN_PROP_TYPE_MAP[tid]
            dedup[(espn_athlete_id, stat_key)] = {
                "gameId": gid,
                "espnAthleteId": espn_athlete_id,
                "statKey": stat_key,
                "statLabel": stat_label,
                "line": round(cur_val, 2),
                "openLine": round(open_val, 2) if open_val is not None else None,
                "lastUpdated": it.get("lastUpdated"),
            }
        # ESPN groups offensive prop markets on page 1; stop early if subsequent page yields none
        if page >= 1 and found_on_page == 0:
            break
        page += 1
    return gid, list(dedup.values())


def fetch_week_player_props(game_lines: dict[str, dict]) -> list[dict]:
    """Fetch DraftKings player prop lines concurrently across all games with ESPN event IDs."""
    tasks = [
        (gid, gl["espnEventId"])
        for gid, gl in game_lines.items()
        if gl.get("espnEventId")
    ]
    if not tasks:
        return []

    all_props: list[dict] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(_fetch_single_event_props, gid, eid): gid for gid, eid in tasks}
        for fut in as_completed(futs):
            gid = futs[fut]
            try:
                _, items = fut.result()
                all_props.extend(items)
            except Exception as exc:
                print(f"Warning: propBets fetch failed for {gid}: {exc}")
    return all_props


def fetch_odds_api_props_optional(api_key: str | None = None) -> list[dict]:
    """Optional hook for The Odds API if a user ever provides ODDS_API_KEY; DraftKings/ESPN needs no key."""
    key = api_key or os.environ.get("ODDS_API_KEY")
    if not key:
        return []
    return []


def compute_bet_metrics(pred: float, line: float, sigma: float, odds: int = DEFAULT_ODDS, avail_mult: float = 1.0) -> dict:
    """Compute calibrated Normal edge, z-score, win probability, EV%, pick, and tier."""
    sigma = max(float(sigma), 0.25)
    edge = round(float(pred) - float(line), 2)
    edge_pct = round((edge / max(float(line), 0.5)) * 100.0, 1)
    z = round(edge / sigma, 3)
    p_over = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    pick = "OVER" if edge >= 0.0 else "UNDER"
    win_prob = round(max(p_over, 1.0 - p_over), 4)
    dec_profit = (100.0 / abs(odds)) if odds < 0 else (odds / 100.0)
    ev_pct = round((win_prob * dec_profit - (1.0 - win_prob)) * 100.0, 1)

    if avail_mult < 0.85:
        tier = "Injury Risk"
    elif win_prob >= 0.62:
        tier = "Strong Play"
    elif win_prob >= 0.57:
        tier = "Value Play"
    elif win_prob >= 0.54:
        tier = "Lean"
    else:
        tier = "Pass"

    return {
        "edge": edge,
        "edgePct": edge_pct,
        "z": z,
        "pick": pick,
        "winProb": win_prob,
        "evPct": ev_pct,
        "tier": tier,
    }


def _summarize_graded_picks(rows: list[dict], label: str) -> dict:
    wins = sum(1 for r in rows if r.get("result") == "WIN")
    losses = sum(1 for r in rows if r.get("result") == "LOSS")
    pushes = sum(1 for r in rows if r.get("result") == "PUSH")
    decided = wins + losses
    win_rate = round((wins / decided) * 100.0, 1) if decided > 0 else None
    profit_units = round(wins * PAYOUT_AT_110 - losses, 2)
    roi_pct = round((profit_units / decided) * 100.0, 1) if decided > 0 else None
    return {
        "label": label,
        "total": len(rows),
        "graded": decided + pushes,
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "winRate": win_rate,
        "profitUnits": profit_units,
        "roiPct": roi_pct,
    }


def build_vegas_bundle(
    season: int,
    week: int,
    week_dir: Path,
    ns: dict,
) -> dict:
    """Fetch game & DraftKings prop lines, match to LightGBM/v1 predictions, score edges & grade finals."""
    lgbm_csv = week_dir / "lgbm" / "all_predictions.csv"
    if not lgbm_csv.exists():
        raise FileNotFoundError(f"Missing LightGBM predictions: {lgbm_csv}")

    lgbm_df = pd.read_csv(lgbm_csv)
    lgbm_df["Injury"] = lgbm_df["Injury"].fillna("")

    lstm_csv = week_dir / "all_predictions.csv"
    rnn_csv = week_dir / "rnn" / "all_predictions.csv"
    v1_lookup: dict[tuple[str, str, str, str], dict] = {}
    if lstm_csv.exists() and rnn_csv.exists():
        lstm_df = pd.read_csv(lstm_csv)
        rnn_df = pd.read_csv(rnn_csv)
        v1_m = lstm_df.merge(
            rnn_df,
            on=["Name", "Position", "Team", "game_id"],
            suffixes=("_lstm", "_rnn"),
            how="inner",
        )
        for _, r in v1_m.iterrows():
            v1_lookup[(str(r["Name"]), str(r["Position"]), str(r["Team"]), str(r["game_id"]))] = r.to_dict()

    strip_name = ns["_strip_name_suffix"]
    dc = ns["get_depth_chart"](season, week)
    dc_by_exact = {}
    dc_by_clean = {}
    for _, r in dc.iterrows():
        gid_s = "" if pd.isna(r["gsis_id"]) else str(r["gsis_id"]).strip()
        nm = str(r["full_name"]).strip()
        dc_by_exact.setdefault((str(r["team"]), str(r["position"]), nm), gid_s)
        dc_by_clean.setdefault((str(r["team"]), strip_name(nm)), gid_s)

    # Index LightGBM predictions by (gsis_id, game_id) and (game_id, clean_name)
    lgbm_by_gsis_game: dict[tuple[str, str], dict] = {}
    lgbm_by_name_game: dict[tuple[str, str], dict] = {}
    for _, r in lgbm_df.iterrows():
        nm = str(r["Name"]).strip()
        pos = str(r["Position"]).strip()
        tm = str(r["Team"]).strip()
        g_id = str(r["game_id"]).strip()
        cln = strip_name(nm)
        gsis_id = dc_by_exact.get((tm, pos, nm)) or dc_by_clean.get((tm, cln), "")
        rec = r.to_dict()
        rec["_gsis_id"] = gsis_id
        rec["_v1"] = v1_lookup.get((nm, pos, tm, g_id))
        if gsis_id:
            lgbm_by_gsis_game[(gsis_id, g_id)] = rec
        lgbm_by_name_game[(g_id, cln)] = rec

    # Map ESPN athlete id -> (gsis_id, clean_display_name)
    players_master = nfl.load_players().to_pandas()
    espn_to_player: dict[str, tuple[str, str]] = {}
    for _, r in players_master.iterrows():
        eid_str = _norm_espn_id(r.get("espn_id"))
        if not eid_str:
            continue
        gsis_id = "" if pd.isna(r.get("gsis_id")) else str(r["gsis_id"]).strip()
        dname = str(r.get("display_name") or "").strip()
        espn_to_player[eid_str] = (gsis_id, strip_name(dname))

    game_lines = fetch_week_game_lines(season, week, ns)
    raw_props = fetch_week_player_props(game_lines)
    sigmas = load_empirical_sigmas()

    # Check if any games in this week are final so we can grade historical DraftKings props
    sched_df = nfl.load_schedules([int(season)]).to_pandas()
    w_sched = sched_df[(sched_df["season"] == int(season)) & (sched_df["week"] == int(week))]
    final_games = set(w_sched[w_sched["away_score"].notna() & w_sched["home_score"].notna()]["game_id"].astype(str))

    actual_by_id: dict[str, dict] = {}
    actual_by_team_clean: dict[tuple[str, str], dict] = {}
    if final_games:
        ps_all = ns["load_player_stats_df"](season)
        if not ps_all.empty:
            w_ps = ps_all[(ps_all["season_type"] == "REG") & (ps_all["week"] == int(week))].copy()
            w_ps["clean_name"] = w_ps["player_display_name"].map(strip_name)
            for _, r in w_ps.iterrows():
                rec = r.to_dict()
                pid = "" if pd.isna(r.get("player_id")) else str(r["player_id"]).strip()
                if pid:
                    actual_by_id[pid] = rec
                actual_by_team_clean[(str(r["team"]), str(r["clean_name"]))] = rec

    recommendations: list[dict] = []
    for prop in raw_props:
        g_id = prop["gameId"]
        espn_aid = prop["espnAthleteId"]
        stat_key = prop["statKey"]
        p_info = espn_to_player.get(espn_aid)
        if not p_info:
            continue
        gsis_id, cln = p_info
        pred_row = lgbm_by_gsis_game.get((gsis_id, g_id)) or lgbm_by_name_game.get((g_id, cln))
        if not pred_row:
            continue

        pos = str(pred_row["Position"])
        if stat_key not in POS_ALLOWED_PROPS.get(pos, set()):
            continue

        if stat_key == "scrimmage_yards":
            pred_val = _safe_float(pred_row.get("rushing_yards"))
            rec_val = _safe_float(pred_row.get("receiving_yards"))
            if pred_val is None or rec_val is None:
                continue
            pred_val = round(pred_val + rec_val, 2)
        else:
            pred_val = _safe_float(pred_row.get(stat_key))
            if pred_val is None:
                continue
            pred_val = round(pred_val, 2)

        v1_val = None
        v1_r = pred_row.get("_v1")
        if v1_r is not None:
            if stat_key == "scrimmage_yards":
                l1 = _safe_float(v1_r.get("rushing_yards_lstm"))
                r1 = _safe_float(v1_r.get("rushing_yards_rnn"))
                l2 = _safe_float(v1_r.get("receiving_yards_lstm"))
                r2 = _safe_float(v1_r.get("receiving_yards_rnn"))
                if None not in (l1, r1, l2, r2):
                    v1_val = round(0.5 * ((l1 + l2) + (r1 + r2)), 2)
            elif stat_key in ns["POSITIONAL_FEATURES"].get(pos, []):
                lv = _safe_float(v1_r.get(f"{stat_key}_lstm"))
                rv = _safe_float(v1_r.get(f"{stat_key}_rnn"))
                if lv is not None and rv is not None:
                    v1_val = round(0.5 * (lv + rv), 2)

        av = round(float(pred_row.get("Availability_Mult", 1.0)), 2)
        sigma = sigmas.get(pos, {}).get(stat_key, max(1.0, float(prop["line"]) * 0.35))
        bm = compute_bet_metrics(pred_val, prop["line"], sigma, odds=DEFAULT_ODDS, avail_mult=av)
        v1_agree = bool(
            v1_val is not None
            and ((bm["pick"] == "OVER" and v1_val > prop["line"]) or (bm["pick"] == "UNDER" and v1_val < prop["line"]))
        )

        # Grade against actual stats if game is final
        actual_val = None
        result = None
        if g_id in final_games:
            act_row = actual_by_id.get(gsis_id) if gsis_id else None
            if act_row is None:
                act_row = actual_by_team_clean.get((str(pred_row["Team"]), strip_name(pred_row["Name"])))
            if act_row is None:
                result = "DNP"
            else:
                if stat_key == "scrimmage_yards":
                    actual_val = round((_safe_float(act_row.get("rushing_yards")) or 0.0) + (_safe_float(act_row.get("receiving_yards")) or 0.0), 2)
                else:
                    actual_val = round(_safe_float(act_row.get(stat_key)) or 0.0, 2)
                if abs(actual_val - prop["line"]) < 1e-6:
                    result = "PUSH"
                elif bm["pick"] == "OVER":
                    result = "WIN" if actual_val > prop["line"] else "LOSS"
                else:
                    result = "WIN" if actual_val < prop["line"] else "LOSS"

        gl = game_lines.get(g_id, {})
        team = str(pred_row["Team"])
        opp = ns["team_name_to_abbr"](str(pred_row["Opponent"]))
        recommendations.append({
            "gameId": g_id,
            "matchup": f"{gl.get('away', '')} @ {gl.get('home', '')}" if gl else g_id,
            "name": str(pred_row["Name"]),
            "pos": pos,
            "team": team,
            "opp": opp,
            "isHome": bool(pred_row.get("is_home")),
            "injuryStatus": str(pred_row.get("Injury_Status") or "Active"),
            "injury": str(pred_row.get("Injury") or ""),
            "av": av,
            "statKey": stat_key,
            "statLabel": prop["statLabel"],
            "line": prop["line"],
            "openLine": prop["openLine"],
            "lgbmPred": pred_val,
            "v1Avg": v1_val,
            "sigma": round(sigma, 2),
            "edge": bm["edge"],
            "edgePct": bm["edgePct"],
            "z": bm["z"],
            "pick": bm["pick"],
            "winProb": bm["winProb"],
            "evPct": bm["evPct"],
            "tier": bm["tier"],
            "v1Agree": v1_agree,
            "actual": actual_val,
            "result": result,
            "lastUpdated": prop.get("lastUpdated"),
        })

    # Rank actionable non-injury bets by winProb / evPct descending
    tier_rank = {"Strong Play": 0, "Value Play": 1, "Lean": 2, "Pass": 3, "Injury Risk": 4}
    recommendations.sort(key=lambda r: (tier_rank.get(r["tier"], 5), -r["evPct"], -abs(r["edge"])))

    # Attach LightGBM team offense summary to each game line
    for gid, gl in game_lines.items():
        g_lg = lgbm_df[lgbm_df["game_id"].astype(str) == gid]
        for side_key, abbr in (("away", gl["away"]), ("home", gl["home"])):
            sub_t = g_lg[g_lg["Team"] == abbr]
            qb_sub = sub_t[sub_t["Position"] == "QB"]
            proj_pass_yds = round(float(qb_sub["passing_yards"].fillna(0).sum()), 1) if not qb_sub.empty else 0.0
            proj_rush_yds = round(float(sub_t["rushing_yards"].fillna(0).sum()), 1) if "rushing_yards" in sub_t.columns else 0.0
            proj_tds = round(
                float(sub_t["passing_tds"].fillna(0).sum())
                + float(sub_t["rushing_tds"].fillna(0).sum()),
                2,
            )
            gl[f"{side_key}ProjPassYds"] = proj_pass_yds
            gl[f"{side_key}ProjRushYds"] = proj_rush_yds
            gl[f"{side_key}ProjTotalTds"] = proj_tds

    prop_backtest = None
    graded_rows = [r for r in recommendations if r.get("result") in ("WIN", "LOSS", "PUSH")]
    if graded_rows:
        value_plus = [r for r in graded_rows if r["tier"] in ("Strong Play", "Value Play")]
        lean_plus = [r for r in graded_rows if r["tier"] in ("Strong Play", "Value Play", "Lean")]
        strong_only = [r for r in graded_rows if r["tier"] == "Strong Play"]
        agree_value = [r for r in value_plus if r["v1Agree"]]
        prop_backtest = {
            "allGraded": _summarize_graded_picks(graded_rows, "All Props"),
            "leanPlus": _summarize_graded_picks(lean_plus, "Lean+"),
            "valuePlus": _summarize_graded_picks(value_plus, "Value+ (Recommended)"),
            "strong": _summarize_graded_picks(strong_only, "Strong Plays"),
            "agreeValue": _summarize_graded_picks(agree_value, "LGBM+V1 Agree Value+"),
        }

    bundle = {
        "season": int(season),
        "week": int(week),
        "provider": "DraftKings (ESPN / nflverse)",
        "updatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sigmas": sigmas,
        "games": game_lines,
        "totalProps": len(recommendations),
        "strongCount": sum(1 for r in recommendations if r["tier"] == "Strong Play"),
        "valueCount": sum(1 for r in recommendations if r["tier"] == "Value Play"),
        "leanCount": sum(1 for r in recommendations if r["tier"] == "Lean"),
        "injuryRiskCount": sum(1 for r in recommendations if r["tier"] == "Injury Risk"),
        "propBacktest": prop_backtest,
        "recommendations": recommendations,
    }
    return bundle


def save_vegas_bundle(bundle: dict, week_dir: Path) -> tuple[Path, Path]:
    week_dir.mkdir(parents=True, exist_ok=True)
    json_path = week_dir / "vegas_lines.json"
    csv_path = week_dir / "vegas_prop_picks.csv"
    json_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    recs = bundle.get("recommendations", [])
    pd.DataFrame(recs).to_csv(csv_path, index=False)
    return json_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch DraftKings/Vegas game & player prop lines and score LightGBM edges.")
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--week", type=int, default=14)
    parser.add_argument("--weeks", type=int, nargs="*", default=None)
    args = parser.parse_args()

    target_weeks = args.weeks if args.weeks else [args.week]
    ns = load_notebook_namespace(PROJECT_DIR / "FinalProject.ipynb")

    for w in target_weeks:
        week_dir = PROJECT_DIR / "outputs" / f"week_{w}_{args.season}"
        bundle = build_vegas_bundle(args.season, w, week_dir, ns)
        json_path, csv_path = save_vegas_bundle(bundle, week_dir)
        bt = bundle.get("propBacktest")
        bt_msg = ""
        if bt:
            vp = bt["valuePlus"]
            st = bt["strong"]
            bt_msg = (
                f" | Graded Value+={vp['wins']}-{vp['losses']}-{vp['pushes']} "
                f"({vp['winRate']}%, ROI {vp['roiPct']}%) | "
                f"Strong={st['wins']}-{st['losses']}-{st['pushes']} ({st['winRate']}%)"
            )
        print(
            f"Week {w} ({args.season}) Vegas synced -> {json_path.name} / {csv_path.name} | "
            f"games={len(bundle['games'])} | props={bundle['totalProps']} | "
            f"strong={bundle['strongCount']}, value={bundle['valueCount']}, lean={bundle['leanCount']}, inj={bundle['injuryRiskCount']}"
            + bt_msg
        )


if __name__ == "__main__":
    main()
