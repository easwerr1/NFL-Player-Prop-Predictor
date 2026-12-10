"""Incrementally sync live injury/roster status changes for unplayed games and update predictions."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import keras
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from run_week_predictions import load_notebook_namespace  # noqa: E402

WEEK_DIR_RE = re.compile(r"^week_(\d+)_(\d{4})$")


def discover_latest_week(outputs_dir: Path) -> tuple[int, int]:
    """Return (season, week) of the newest week_*_* prediction directory."""
    candidates = []
    for entry in outputs_dir.iterdir():
        if not entry.is_dir():
            continue
        m = WEEK_DIR_RE.match(entry.name)
        if not m:
            continue
        week, season = int(m.group(1)), int(m.group(2))
        if (entry / "all_predictions.csv").exists() and (entry / "rnn" / "all_predictions.csv").exists():
            candidates.append((season, week))
    if not candidates:
        raise RuntimeError(f"No valid week_*_* prediction directories found under {outputs_dir}")
    candidates.sort(reverse=True)
    return candidates[0]


def clean_str(val) -> str:
    if val is None or pd.isna(val):
        return ""
    s = str(val).strip()
    return "" if s.lower() == "nan" else s


def save_model_outputs(df: pd.DataFrame, target_dir: Path, ns: dict) -> None:
    """Write all_predictions.csv and position-split CSVs using the exact run_week_predictions schema."""
    target_dir.mkdir(parents=True, exist_ok=True)
    df_out = df.copy()
    numeric_cols = [c for c in df_out.columns if pd.api.types.is_numeric_dtype(df_out[c]) and c != "is_home"]
    for col in numeric_cols:
        df_out[col] = df_out[col].round(2)
    df_out.to_csv(target_dir / "all_predictions.csv", index=False)

    position_dfs = ns["separate_by_position_and_clean"](df_out)
    sort_col_map = {
        "QB": "passing_yards",
        "RB": "rushing_yards",
        "WR": "receiving_yards",
        "TE": "receiving_yards",
    }
    for pos in ["QB", "RB", "WR", "TE"]:
        pos_df = position_dfs.get(pos, pd.DataFrame()).copy()
        if pos_df.empty:
            continue
        sort_col = sort_col_map.get(pos)
        if sort_col and sort_col in pos_df.columns:
            pos_df = pos_df.sort_values(sort_col, ascending=False).reset_index(drop=True)
        stat_cols = [c for c in ns["POSITIONAL_FEATURES"][pos] if c in pos_df.columns]
        for col in stat_cols:
            pos_df[col] = pd.to_numeric(pos_df[col], errors="coerce").fillna(0.0).round(2)
        pos_df.to_csv(target_dir / f"{pos.lower()}_predictions.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Daily injury & roster sync for unplayed NFL games.")
    parser.add_argument("--season", type=int, default=None)
    parser.add_argument("--week", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--retrain-changed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    outputs_dir = PROJECT_DIR / "outputs"
    det_season, det_week = discover_latest_week(outputs_dir)
    season = args.season or det_season
    week = args.week or det_week

    week_dir = args.output_dir or (outputs_dir / f"week_{week}_{season}")
    lstm_csv = week_dir / "all_predictions.csv"
    rnn_csv = week_dir / "rnn" / "all_predictions.csv"
    if not lstm_csv.exists() or not rnn_csv.exists():
        raise FileNotFoundError(f"Expected prediction CSVs missing in {week_dir}")

    ns = load_notebook_namespace(PROJECT_DIR / "FinalProject.ipynb")
    games_df = ns["get_nfl_games"](season, week)
    if games_df.empty:
        print(f"No games found for {season} Week {week}.")
        return

    unplayed = games_df[games_df["away_score"].isna() | games_df["home_score"].isna()]
    if unplayed.empty:
        print(f"All {len(games_df)} games in {season} Week {week} are already final; no pre-game injury updates needed.")
        return
    unplayed_game_ids = set(unplayed["game_id"].astype(str))
    print(f"Checking live injuries for {season} Week {week} ({len(unplayed_game_ids)} / {len(games_df)} games unplayed)...")

    lstm_df = pd.read_csv(lstm_csv)
    rnn_df = pd.read_csv(rnn_csv)
    lstm_df["Injury"] = lstm_df["Injury"].fillna("")
    rnn_df["Injury"] = rnn_df["Injury"].fillna("")

    key_cols = ["Name", "Position", "Team", "game_id"]
    assert len(lstm_df) == len(rnn_df), f"LSTM/RNN row mismatch: {len(lstm_df)} vs {len(rnn_df)}"
    rnn_index_map = {
        tuple(str(r[c]) for c in key_cols): idx
        for idx, r in rnn_df.iterrows()
    }

    strip_name = ns["_strip_name_suffix"]
    dc = ns["get_depth_chart"](season, week)
    dc_by_exact = {}
    dc_by_clean = {}
    for _, r in dc.iterrows():
        gid = clean_str(r["gsis_id"])
        dc_by_exact.setdefault((r["team"], r["position"], clean_str(r["full_name"])), gid)
        dc_by_clean.setdefault((r["team"], strip_name(r["full_name"])), gid)

    changes = []
    seen_keys = set()
    for l_idx, row in lstm_df.iterrows():
        game_id = str(row["game_id"])
        if game_id not in unplayed_game_ids:
            continue

        name = clean_str(row["Name"])
        pos = clean_str(row["Position"])
        team = clean_str(row["Team"])
        seen_keys.add((name, pos, team, game_id))
        opp_abbr = ns["team_name_to_abbr"](clean_str(row["Opponent"]))
        gsis_id = dc_by_exact.get((team, pos, name)) or dc_by_clean.get((team, strip_name(name)), "")

        new_avail = ns["lookup_player_availability"](season, week, name, team=team, player_id=gsis_id)
        old_rs = clean_str(row.get("Roster_Status"))
        old_st = clean_str(row.get("Injury_Status"))
        old_inj = clean_str(row.get("Injury"))
        old_av = round(float(row.get("Availability_Mult", 1.0)), 2)

        new_rs = clean_str(new_avail["roster_status"])
        new_st = clean_str(new_avail["injury_status"])
        new_inj = clean_str(new_avail["injury"])
        new_av = round(float(new_avail["availability_mult"]), 2)

        if (old_rs, old_st, old_inj, old_av) == (new_rs, new_st, new_inj, new_av):
            continue

        r_key = (name, pos, team, game_id)
        if r_key not in rnn_index_map:
            raise KeyError(f"Missing matching SimpleRNN row for {r_key}")
        r_idx = rnn_index_map[r_key]

        stat_cols = ns["POSITIONAL_FEATURES"][pos]
        if new_av == 0.0:
            action = "zeroed"
        elif old_av > 0.0 and not args.retrain_changed:
            action = f"rescaled ({old_av:.2f} -> {new_av:.2f})"
        else:
            action = "retrained"

        changes.append({
            "l_idx": l_idx,
            "r_idx": r_idx,
            "v1_present": True,
            "Name": name,
            "Position": pos,
            "Team": team,
            "Opponent": opp_abbr,
            "game_id": game_id,
            "gsis_id": gsis_id,
            "old": {"rs": old_rs, "st": old_st, "inj": old_inj, "av": old_av},
            "new": {"rs": new_rs, "st": new_st, "inj": new_inj, "av": new_av},
            "action": action,
            "stat_cols": stat_cols,
        })

    # Also inspect LightGBM-only players (<=4 current-season games) for injury/roster changes
    lgbm_csv = week_dir / "lgbm" / "all_predictions.csv"
    if lgbm_csv.exists():
        lgbm_df = pd.read_csv(lgbm_csv)
        lgbm_df["Injury"] = lgbm_df["Injury"].fillna("")
        for _, row in lgbm_df.iterrows():
            game_id = str(row["game_id"])
            if game_id not in unplayed_game_ids:
                continue
            name = clean_str(row["Name"])
            pos = clean_str(row["Position"])
            team = clean_str(row["Team"])
            if (name, pos, team, game_id) in seen_keys:
                continue
            opp_abbr = ns["team_name_to_abbr"](clean_str(row["Opponent"]))
            gsis_id = dc_by_exact.get((team, pos, name)) or dc_by_clean.get((team, strip_name(name)), "")
            new_avail = ns["lookup_player_availability"](season, week, name, team=team, player_id=gsis_id)
            old_rs = clean_str(row.get("Roster_Status"))
            old_st = clean_str(row.get("Injury_Status"))
            old_inj = clean_str(row.get("Injury"))
            old_av = round(float(row.get("Availability_Mult", 1.0)), 2)
            new_rs = clean_str(new_avail["roster_status"])
            new_st = clean_str(new_avail["injury_status"])
            new_inj = clean_str(new_avail["injury"])
            new_av = round(float(new_avail["availability_mult"]), 2)
            if (old_rs, old_st, old_inj, old_av) == (new_rs, new_st, new_inj, new_av):
                continue
            changes.append({
                "l_idx": None,
                "r_idx": None,
                "v1_present": False,
                "Name": name,
                "Position": pos,
                "Team": team,
                "Opponent": opp_abbr,
                "game_id": game_id,
                "gsis_id": gsis_id,
                "old": {"rs": old_rs, "st": old_st, "inj": old_inj, "av": old_av},
                "new": {"rs": new_rs, "st": new_st, "inj": new_inj, "av": new_av},
                "action": "lgbm_refresh",
                "stat_cols": [],
            })

    if not changes:
        print(f"No injury or roster status changes detected for {season} Week {week}.")
        if not args.dry_run and (week_dir / "lgbm" / "all_predictions.csv").exists():
            from vegas_lines import build_vegas_bundle, save_vegas_bundle
            vegas_file = week_dir / "vegas_lines.json"
            old_sig = None
            if vegas_file.exists():
                prev_v = json.loads(vegas_file.read_text(encoding="utf-8"))
                old_sig = (
                    {gid: (g.get("spreadLabel"), g.get("total"), g.get("homeMl"), g.get("awayMl")) for gid, g in prev_v.get("games", {}).items()},
                    [(r.get("gameId"), r.get("name"), r.get("statKey"), r.get("line"), r.get("pick"), r.get("tier")) for r in prev_v.get("recommendations", [])],
                )
            new_bundle = build_vegas_bundle(season, week, week_dir, ns)
            new_sig = (
                {gid: (g.get("spreadLabel"), g.get("total"), g.get("homeMl"), g.get("awayMl")) for gid, g in new_bundle.get("games", {}).items()},
                [(r.get("gameId"), r.get("name"), r.get("statKey"), r.get("line"), r.get("pick"), r.get("tier")) for r in new_bundle.get("recommendations", [])],
            )
            if new_sig != old_sig:
                save_vegas_bundle(new_bundle, week_dir)
                print(f"Updated Vegas/DraftKings lines for {season} Week {week} ({new_bundle['totalProps']} props).")
                if not args.skip_build:
                    subprocess.run([sys.executable, str(PROJECT_DIR / "build_site.py")], check=True)
            else:
                print("DraftKings/Vegas lines unchanged.")
        return

    print(f"Detected {len(changes)} player status change(s):")
    for ch in changes:
        o, n = ch["old"], ch["new"]
        print(
            f"  - {ch['Name']} ({ch['Team']} {ch['Position']} · {ch['game_id']}): "
            f"{o['st']} ({o['av']:.2f}x, '{o['inj']}') -> {n['st']} ({n['av']:.2f}x, '{n['inj']}') [{ch['action']}]"
        )

    if args.dry_run:
        print("Dry run enabled; no CSVs or site files modified.")
        return

    v1_changed = False
    for ch in changes:
        if not ch.get("v1_present", True):
            continue
        v1_changed = True
        l_idx, r_idx = ch["l_idx"], ch["r_idx"]
        o, n = ch["old"], ch["new"]
        stat_cols = ch["stat_cols"]

        for df, idx in ((lstm_df, l_idx), (rnn_df, r_idx)):
            df.at[idx, "Roster_Status"] = n["rs"]
            df.at[idx, "Injury_Status"] = n["st"]
            df.at[idx, "Injury"] = n["inj"]
            df.at[idx, "Availability_Mult"] = n["av"]

        if n["av"] == 0.0:
            for col in stat_cols:
                lstm_df.at[l_idx, col] = 0.0
                rnn_df.at[r_idx, col] = 0.0
        elif o["av"] > 0.0 and not args.retrain_changed:
            ratio = n["av"] / o["av"]
            for col in stat_cols:
                l_val = max(0.0, float(lstm_df.at[l_idx, col] or 0.0) * ratio)
                r_val = max(0.0, float(rnn_df.at[r_idx, col] or 0.0) * ratio)
                lstm_df.at[l_idx, col] = round(l_val, 2)
                rnn_df.at[r_idx, col] = round(r_val, 2)
        else:
            keras.utils.set_random_seed(args.seed)
            both_preds = ns["get_predictions"](
                player=ch["Name"],
                position=ch["Position"],
                season=season,
                end_training_week=week - 1,
                time_steps=4,
                num_predictions=1,
                display_model_stats="N",
                team_playing=ch["Opponent"],
                use_defense_adjustment=True,
                model_type="both",
                player_id=ch["gsis_id"] or None,
                clip_negative=True,
                use_injury_adjustment=True,
                player_team=ch["Team"],
            )
            if isinstance(both_preds, dict):
                l_pred_df = both_preds.get("lstm", pd.DataFrame())
                r_pred_df = both_preds.get("rnn", pd.DataFrame())
                for col in stat_cols:
                    lstm_df.at[l_idx, col] = round(max(0.0, float(l_pred_df.iloc[0][col])), 2) if not l_pred_df.empty else 0.0
                    rnn_df.at[r_idx, col] = round(max(0.0, float(r_pred_df.iloc[0][col])), 2) if not r_pred_df.empty else 0.0
            else:
                for col in stat_cols:
                    lstm_df.at[l_idx, col] = 0.0
                    rnn_df.at[r_idx, col] = 0.0

    if v1_changed:
        save_model_outputs(lstm_df, week_dir, ns)
        save_model_outputs(rnn_df, week_dir / "rnn", ns)

    if lgbm_csv.exists():
        print(f"Recomputing Global LightGBM (v2) predictions & vacated teammate workload for {season} Week {week}...")
        subprocess.run(
            [
                sys.executable,
                str(PROJECT_DIR / "lgbm_model.py"),
                "--season", str(season),
                "--week", str(week),
                "--seed", str(args.seed),
                "--output-dir", str(week_dir / "lgbm"),
            ],
            check=True,
        )
        print(f"Refreshing DraftKings/Vegas lines & picks for {season} Week {week}...")
        subprocess.run(
            [
                sys.executable,
                str(PROJECT_DIR / "vegas_lines.py"),
                "--season", str(season),
                "--week", str(week),
            ],
            check=True,
        )

    log_file = week_dir / "injury_updates_log.json"
    history = json.loads(log_file.read_text(encoding="utf-8")) if log_file.exists() else []
    history.append({
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "season": season,
        "week": week,
        "unplayedGamesChecked": len(unplayed_game_ids),
        "changesCount": len(changes),
        "changes": [
            {
                "Name": ch["Name"],
                "Position": ch["Position"],
                "Team": ch["Team"],
                "game_id": ch["game_id"],
                "old": ch["old"],
                "new": ch["new"],
                "action": ch["action"],
            }
            for ch in changes
        ],
    })
    log_file.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Updated LSTM + SimpleRNN CSVs and logged changes to {log_file}")

    if not args.skip_build:
        print("Rebuilding GitHub Pages dashboard data via build_site.py...")
        subprocess.run([sys.executable, str(PROJECT_DIR / "build_site.py")], check=True)


if __name__ == "__main__":
    main()
