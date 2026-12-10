"""Weekly NFL rollover: verify completed week, generate full prop/FPTS backtest, predict next week, rebuild site."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from build_site import (  # noqa: E402
    HEADLINE_STAT,
    MERGE_COLS,
    STAT_COLS,
    STAT_LABELS,
    V1_STAT_COLS,
    calc_error_metrics,
    compare_series,
    compute_fpts,
    safe_num,
)
from run_week_predictions import load_notebook_namespace  # noqa: E402

WEEK_DIR_RE = re.compile(r"^week_(\d+)_(\d{4})$")

ALL_STAT_COLS = [
    "completions",
    "attempts",
    "passing_yards",
    "passing_tds",
    "passing_interceptions",
    "carries",
    "rushing_yards",
    "rushing_tds",
    "targets",
    "receptions",
    "receiving_yards",
    "receiving_tds",
]


def discover_latest_week(outputs_dir: Path) -> tuple[int, int]:
    """Return (season, week) of the newest complete week_*_* prediction directory."""
    candidates = []
    if not outputs_dir.exists():
        raise FileNotFoundError(f"Outputs directory not found: {outputs_dir}")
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


def verify_week_completed(season: int, week: int, ns: dict) -> tuple[bool, pd.DataFrame, pd.DataFrame, str]:
    """Return (is_complete, games_df, week_player_stats_df, reason)."""
    games_df = ns["get_nfl_games"](season, week)
    if games_df.empty:
        return False, games_df, pd.DataFrame(), f"No scheduled games found for {season} Week {week}."

    incomplete = games_df[games_df["away_score"].isna() | games_df["home_score"].isna()]
    if not incomplete.empty:
        remaining = [f"{r['away_team']}@{r['home_team']}" for _, r in incomplete.iterrows()]
        return (
            False,
            games_df,
            pd.DataFrame(),
            f"{len(incomplete)} / {len(games_df)} games not yet final: {', '.join(remaining)}",
        )

    ps_all = ns["load_player_stats_df"](season)
    w_ps = ps_all[(ps_all["season_type"] == "REG") & (ps_all["week"] == week)].copy()
    if w_ps.empty:
        return False, games_df, w_ps, f"Player stats table for {season} Week {week} is empty."

    expected_teams = set(games_df["home_team"]) | set(games_df["away_team"])
    actual_teams = set(w_ps["team"].dropna().unique())
    missing_teams = sorted(expected_teams - actual_teams)
    if missing_teams:
        return (
            False,
            games_df,
            w_ps,
            f"Week {week} player stats missing teams: {', '.join(missing_teams)}",
        )

    return True, games_df, w_ps, f"All {len(games_df)} games final with player stats for all {len(expected_teams)} teams."


def run_backtest_for_week(
    season: int,
    week: int,
    week_dir: Path,
    games_df: pd.DataFrame,
    w_ps: pd.DataFrame,
    ns: dict,
) -> dict:
    """Generate merged comparison CSV and full markdown backtest report (FPTS + all individual props)."""
    lstm_df = pd.read_csv(week_dir / "all_predictions.csv")
    rnn_df = pd.read_csv(week_dir / "rnn" / "all_predictions.csv")
    for df in (lstm_df, rnn_df):
        df["Injury"] = df["Injury"].fillna("")

    key_cols = ["Name", "Position", "Team", "game_id"]
    assert len(lstm_df) == len(rnn_df), f"Row mismatch: LSTM={len(lstm_df)} vs RNN={len(rnn_df)}"

    lstm_stat_rename = {c: f"{c}_lstm" for c in ALL_STAT_COLS if c in lstm_df.columns}
    rnn_stat_rename = {c: f"{c}_rnn" for c in ALL_STAT_COLS if c in rnn_df.columns}
    lstm_sub = lstm_df[MERGE_COLS + list(lstm_stat_rename.keys())].rename(columns=lstm_stat_rename)
    rnn_sub = rnn_df[key_cols + list(rnn_stat_rename.keys())].rename(columns=rnn_stat_rename)
    merged = lstm_sub.merge(rnn_sub, on=key_cols, how="inner", validate="one_to_one")
    assert len(merged) == len(lstm_df), f"Merge mismatch: {len(merged)} != {len(lstm_df)}"

    lgbm_csv = week_dir / "lgbm" / "all_predictions.csv"
    has_lgbm = lgbm_csv.exists()
    if has_lgbm:
        lgbm_df = pd.read_csv(lgbm_csv)
        lgbm_stat_rename = {c: f"{c}_lgbm" for c in ALL_STAT_COLS if c in lgbm_df.columns}
        lgbm_sub = lgbm_df[key_cols + ["Availability_Mult"] + list(lgbm_stat_rename.keys())].rename(
            columns={"Availability_Mult": "Availability_Mult_lgbm", **lgbm_stat_rename}
        )
        lgbm_sub["_has_lgbm"] = True
        merged = merged.merge(lgbm_sub, on=key_cols, how="left", validate="one_to_one")
        merged["_has_lgbm"] = merged["_has_lgbm"].fillna(False).astype(bool)
    else:
        merged["_has_lgbm"] = False

    positional_features = ns["POSITIONAL_FEATURES"]
    strip_name = ns["_strip_name_suffix"]
    dc = ns["get_depth_chart"](season, week)

    dc_by_exact = {}
    dc_by_clean = {}
    for _, r in dc.iterrows():
        gid = "" if pd.isna(r["gsis_id"]) else str(r["gsis_id"]).strip()
        rank = int(r["depth_rank"]) if pd.notna(r["depth_rank"]) else 99
        name = str(r["full_name"]).strip()
        dc_by_exact.setdefault((r["team"], r["position"], name), (gid, rank))
        dc_by_clean.setdefault((r["team"], strip_name(name)), (gid, rank))

    w_ps = w_ps.copy()
    w_ps["clean_name"] = w_ps["player_display_name"].map(strip_name)
    actual_by_id = {}
    actual_by_team_clean = {}
    for _, r in w_ps.iterrows():
        pid = "" if pd.isna(r.get("player_id")) else str(r["player_id"]).strip()
        if pid:
            actual_by_id[pid] = r
        actual_by_team_clean[(r["team"], r["clean_name"])] = r

    gsis_ids, depth_ranks, played_flags = [], [], []
    actual_cols = {f"{c}_actual": [] for c in ALL_STAT_COLS}
    fpts_actual, fpts_actual_full, fpts_lstm, fpts_rnn = [], [], [], []
    fpts_lgbm, fpts_lgbm_full = [], []

    for _, r in merged.iterrows():
        team, pos = str(r["Team"]), str(r["Position"])
        name = str(r["Name"]).strip()
        clean = strip_name(name)
        gid, drank = dc_by_exact.get((team, pos, name), ("", 99))
        if not gid:
            gid, drank = dc_by_clean.get((team, clean), ("", 99))
        gsis_ids.append(gid)
        depth_ranks.append(drank)

        act_row = actual_by_id.get(gid) if gid else None
        if act_row is None:
            act_row = actual_by_team_clean.get((team, clean))
        played_flags.append(act_row is not None)

        v1_feats = positional_features[pos]
        full_feats = STAT_COLS[pos]
        full_set = set(full_feats)
        for c in ALL_STAT_COLS:
            if c not in full_set:
                actual_cols[f"{c}_actual"].append(np.nan)
            elif act_row is not None:
                actual_cols[f"{c}_actual"].append(safe_num(act_row.get(c, 0.0)))
            else:
                actual_cols[f"{c}_actual"].append(0.0)

        a_arr = [actual_cols[f"{c}_actual"][-1] for c in full_feats]
        l_arr = [safe_num(r.get(f"{c}_lstm")) for c in v1_feats]
        rn_arr = [safe_num(r.get(f"{c}_rnn")) for c in v1_feats]
        fpts_actual.append(compute_fpts(pos, a_arr, include_qb_rush=False))
        fpts_actual_full.append(compute_fpts(pos, a_arr, include_qb_rush=True))
        fpts_lstm.append(compute_fpts(pos, l_arr))
        fpts_rnn.append(compute_fpts(pos, rn_arr))
        if bool(r["_has_lgbm"]):
            lg_arr = [safe_num(r.get(f"{c}_lgbm")) for c in full_feats]
            fpts_lgbm.append(compute_fpts(pos, lg_arr, include_qb_rush=False))
            fpts_lgbm_full.append(compute_fpts(pos, lg_arr, include_qb_rush=True))
        else:
            fpts_lgbm.append(np.nan)
            fpts_lgbm_full.append(np.nan)

    merged["gsis_id"] = gsis_ids
    merged["depth_rank"] = depth_ranks
    merged["played"] = played_flags
    for k, v in actual_cols.items():
        merged[k] = v
    merged["fpts_actual"] = fpts_actual
    merged["fpts_actual_full"] = fpts_actual_full
    merged["fpts_lstm"] = fpts_lstm
    merged["fpts_rnn"] = fpts_rnn
    merged["fpts_avg"] = 0.5 * (merged["fpts_lstm"] + merged["fpts_rnn"])
    merged["abs_err_fpts_lstm"] = (merged["fpts_lstm"] - merged["fpts_actual"]).abs()
    merged["abs_err_fpts_rnn"] = (merged["fpts_rnn"] - merged["fpts_actual"]).abs()
    merged["abs_err_fpts_avg"] = (merged["fpts_avg"] - merged["fpts_actual"]).abs()
    if has_lgbm:
        merged["fpts_lgbm"] = fpts_lgbm
        merged["fpts_lgbm_full"] = fpts_lgbm_full
        merged["abs_err_fpts_lgbm"] = (merged["fpts_lgbm"] - merged["fpts_actual"]).abs()

    # Save player comparison CSV
    save_df = merged.drop(columns=["_has_lgbm"], errors="ignore").copy()
    for col in save_df.columns:
        if pd.api.types.is_float_dtype(save_df[col]):
            save_df[col] = save_df[col].round(2)
    csv_path = week_dir / f"week_{week}_comparison.csv"
    save_df.to_csv(csv_path, index=False)

    # Metrics on Active & Played (shared cohort across models) + Full Slate
    active_played = merged[merged["played"] & (merged["Availability_Mult"] > 0.0)].copy()
    shared_active = active_played[active_played["_has_lgbm"]].copy() if has_lgbm else active_played
    full_eval = merged[merged["_has_lgbm"]].copy() if has_lgbm else merged

    ov_act = compare_series(
        shared_active["fpts_actual"].to_numpy(float),
        shared_active["fpts_lstm"].to_numpy(float),
        shared_active["fpts_rnn"].to_numpy(float),
        shared_active["fpts_lgbm"].to_numpy(float) if has_lgbm else None,
    )
    ov_full = compare_series(
        full_eval["fpts_actual"].to_numpy(float),
        full_eval["fpts_lstm"].to_numpy(float),
        full_eval["fpts_rnn"].to_numpy(float),
        full_eval["fpts_lgbm"].to_numpy(float) if has_lgbm else None,
    )

    pos_sections = {}
    for pos in ("QB", "RB", "WR", "TE"):
        sub = shared_active[shared_active["Position"] == pos]
        fpts_sum = compare_series(
            sub["fpts_actual"].to_numpy(float),
            sub["fpts_lstm"].to_numpy(float),
            sub["fpts_rnn"].to_numpy(float),
            sub["fpts_lgbm"].to_numpy(float) if has_lgbm else None,
        )
        prop_rows = []
        for stat_col in V1_STAT_COLS[pos]:
            sm = compare_series(
                sub[f"{stat_col}_actual"].to_numpy(float),
                sub[f"{stat_col}_lstm"].to_numpy(float),
                sub[f"{stat_col}_rnn"].to_numpy(float),
                sub[f"{stat_col}_lgbm"].to_numpy(float) if has_lgbm else None,
            )
            sm["label"] = STAT_LABELS.get(stat_col, stat_col)
            prop_rows.append(sm)
        if pos == "QB" and has_lgbm and not sub.empty:
            for stat_col in ("rushing_yards", "rushing_tds"):
                rm = calc_error_metrics(
                    sub[f"{stat_col}_actual"].to_numpy(float),
                    sub[f"{stat_col}_lgbm"].to_numpy(float),
                )
                prop_rows.append({
                    "label": f"{STAT_LABELS.get(stat_col, stat_col)} (QB)",
                    "n": len(sub),
                    "actualMean": rm["meanActual"],
                    "lgbmMean": rm["meanPred"],
                    "lgbmMae": rm["mae"],
                    "lgbmRmse": rm["rmse"],
                    "lgbmBias": rm["bias"],
                    "lgbmR": rm["r"],
                    "lstmMean": None, "lstmMae": None, "lstmR": None,
                    "rnnMean": None, "rnnMae": None, "rnnR": None,
                    "avgMae": None, "lstmWins": None, "rnnWins": None,
                    "lgbmWins": None, "avgVsLgbWins": None,
                })
        pos_sections[pos] = {"fpts": fpts_sum, "props": prop_rows}

    # Injury audit
    zeroed = merged[merged["Availability_Mult"] == 0.0]
    false_zeros = zeroed[zeroed["played"] & (zeroed["fpts_actual"].abs() > 0.0)]
    scaled = merged[(merged["Availability_Mult"] > 0.0) & (merged["Availability_Mult"] < 1.0)].copy()
    rest_df = merged[merged["Injury_Status"] == "Active (Rest)"]

    # Build markdown report
    title_models = "LightGBM (v2) vs. LSTM vs. SimpleRNN vs. V1 Avg" if has_lgbm else "LSTM vs. SimpleRNN vs. Consensus Avg"
    md = [
        f"# {season} NFL Week {week} Backtest: {title_models}",
        "",
        f"Automated weekly backtest across **{len(games_df)} completed games** and **{len(merged)} v1 players** (`Shared Active & Played: n = {len(shared_active)}`).",
        "",
        "## 1. Executive Summary (PPR Fantasy Points, QB Passing-Only for v1 Parity)",
        "",
    ]
    if has_lgbm:
        md.extend([
            "| Cohort | `n` | Actual Mean | LightGBM MAE / RMSE (`r`) | V1 Avg MAE / RMSE (`r`) | LSTM MAE (`r`) | RNN MAE (`r`) | H2H (LGBM – V1 Avg) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| **Active & Played** | **{ov_act['n']}** | {ov_act['actualMean']:.2f} | **{ov_act['lgbmMae']:.2f}** / {ov_act['lgbmRmse']:.2f} ({ov_act['lgbmR']}) | {ov_act['avgMae']:.2f} / {ov_act['avgRmse']:.2f} ({ov_act['avgR']}) | {ov_act['lstmMae']:.2f} ({ov_act['lstmR']}) | {ov_act['rnnMae']:.2f} ({ov_act['rnnR']}) | {ov_act['lgbmWins']} – {ov_act['avgVsLgbWins']} – {ov_act['lgbmTies']} |",
            f"| **Full V1/LGBM Cohort** | {ov_full['n']} | {ov_full['actualMean']:.2f} | **{ov_full['lgbmMae']:.2f}** / {ov_full['lgbmRmse']:.2f} ({ov_full['lgbmR']}) | {ov_full['avgMae']:.2f} / {ov_full['avgRmse']:.2f} ({ov_full['avgR']}) | {ov_full['lstmMae']:.2f} ({ov_full['lstmR']}) | {ov_full['rnnMae']:.2f} ({ov_full['rnnR']}) | {ov_full['lgbmWins']} – {ov_full['avgVsLgbWins']} – {ov_full['lgbmTies']} |",
            "",
            "## 2. Positional & Individual Prop Backtest (`Active & Played`)",
            "",
            "| Pos | Prop / Stat | `n` | Act Avg | LGBM Avg | LGBM MAE | LGBM `r` | V1 Avg MAE | LSTM MAE | RNN MAE | H2H (LG–V1) |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        fmt_o = lambda v: "—" if v is None else f"{v:.2f}"
        for pos in ("QB", "RB", "WR", "TE"):
            f = pos_sections[pos]["fpts"]
            md.append(
                f"| **{pos}** | **{'PPR Points (Pass)' if pos == 'QB' else 'PPR Fantasy Points'}** | {f['n']} | {f['actualMean']:.2f} | {f['lgbmMean']:.2f} | **{f['lgbmMae']:.2f}** | {f['lgbmR']} | {f['avgMae']:.2f} | {f['lstmMae']:.2f} | {f['rnnMae']:.2f} | {f['lgbmWins']}–{f['avgVsLgbWins']} |"
            )
            for st in pos_sections[pos]["props"]:
                h2h_s = f"{st['lgbmWins']}–{st['avgVsLgbWins']}" if st.get("lgbmWins") is not None else "LGBM only"
                md.append(
                    f"| {pos} | {st['label']} | {st['n']} | {st['actualMean']:.2f} | {fmt_o(st.get('lgbmMean'))} | {fmt_o(st.get('lgbmMae'))} | {st.get('lgbmR') if st.get('lgbmR') is not None else '—'} | {fmt_o(st.get('avgMae'))} | {fmt_o(st.get('lstmMae'))} | {fmt_o(st.get('rnnMae'))} | {h2h_s} |"
                )
    else:
        md.extend([
            "| Cohort | `n` | Actual Mean | LSTM MAE / RMSE (`r`) | RNN MAE / RMSE (`r`) | Consensus Avg MAE / RMSE (`r`) | H2H (L – R – Tie) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| **Active & Played** | **{ov_act['n']}** | {ov_act['actualMean']:.2f} | {ov_act['lstmMae']:.2f} / {ov_act['lstmRmse']:.2f} ({ov_act['lstmR']}) | {ov_act['rnnMae']:.2f} / {ov_act['rnnRmse']:.2f} ({ov_act['rnnR']}) | **{ov_act['avgMae']:.2f}** / {ov_act['avgRmse']:.2f} ({ov_act['avgR']}) | {ov_act['lstmWins']} – {ov_act['rnnWins']} – {ov_act['ties']} |",
            f"| **Full Predicted Slate** | {ov_full['n']} | {ov_full['actualMean']:.2f} | {ov_full['lstmMae']:.2f} / {ov_full['lstmRmse']:.2f} ({ov_full['lstmR']}) | {ov_full['rnnMae']:.2f} / {ov_full['rnnRmse']:.2f} ({ov_full['rnnR']}) | **{ov_full['avgMae']:.2f}** / {ov_full['avgRmse']:.2f} ({ov_full['avgR']}) | {ov_full['lstmWins']} – {ov_full['rnnWins']} – {ov_full['ties']} |",
            "",
            "## 2. Positional & Individual Prop Backtest (`Active & Played`)",
            "",
            "| Pos | Prop / Stat | `n` | Act Avg | LSTM Avg | LSTM MAE | LSTM `r` | RNN Avg | RNN MAE | RNN `r` | Avg MAE | H2H (L–R) |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for pos in ("QB", "RB", "WR", "TE"):
            f = pos_sections[pos]["fpts"]
            md.append(
                f"| **{pos}** | **{'PPR Points (Pass)' if pos == 'QB' else 'PPR Fantasy Points'}** | {f['n']} | {f['actualMean']:.2f} | {f['lstmMean']:.2f} | {f['lstmMae']:.2f} | {f['lstmR']} | {f['rnnMean']:.2f} | {f['rnnMae']:.2f} | {f['rnnR']} | **{f['avgMae']:.2f}** | {f['lstmWins']}–{f['rnnWins']} |"
            )
            for st in pos_sections[pos]["props"]:
                md.append(
                    f"| {pos} | {st['label']} | {st['n']} | {st['actualMean']:.2f} | {st['lstmMean']:.2f} | {st['lstmMae']:.2f} | {st['lstmR']} | {st['rnnMean']:.2f} | {st['rnnMae']:.2f} | {st['rnnR']} | {st['avgMae']:.2f} | {st['lstmWins']}–{st['rnnWins']} |"
                )

    md.extend([
        "",
        "## 3. Injury & Roster Availability Audit",
        "",
        f"- **Zeroed Players (`0.00x`, `n = {len(zeroed)}`):** `{len(zeroed) - len(false_zeros)} / {len(zeroed)}` logged zero stats (`{len(false_zeros)}` false zeros).",
    ])
    if not scaled.empty:
        l_sc = float(scaled["abs_err_fpts_lstm"].mean())
        l_un = float((scaled["fpts_lstm"] / scaled["Availability_Mult"] - scaled["fpts_actual"]).abs().mean())
        r_sc = float(scaled["abs_err_fpts_rnn"].mean())
        r_un = float((scaled["fpts_rnn"] / scaled["Availability_Mult"] - scaled["fpts_actual"]).abs().mean())
        md.append(
            f"- **Scaled Players (`0 < av < 1`, `n = {len(scaled)}`):** LSTM MAE `{l_un:.2f} -> {l_sc:.2f}`, SimpleRNN MAE `{r_un:.2f} -> {r_sc:.2f}`."
        )
    if not rest_df.empty:
        md.append(
            f"- **Veteran Rest Days (`Active (Rest)` `1.00x`, `n = {len(rest_df)}`):** `{int(rest_df['played'].sum())} / {len(rest_df)}` played, averaging `{rest_df['fpts_actual'].mean():.2f}` actual FPTS."
        )

    md.extend([
        "",
        "## 4. Game-by-Game Accuracy",
        "",
        "| Matchup | Final Score | Active Played | LSTM FPTS MAE | RNN FPTS MAE | Avg FPTS MAE | Top Actual Performer |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    for _, g in games_df.iterrows():
        gid = g["game_id"]
        sub_g = active_played[active_played["game_id"] == gid]
        top = sub_g.sort_values("fpts_actual", ascending=False).iloc[0] if not sub_g.empty else None
        top_txt = (
            f"{top['Name']} ({top['Team']} {top['Position']}: {top['fpts_actual']:.1f} act vs {top['fpts_lstm']:.1f} L / {top['fpts_rnn']:.1f} R)"
            if top is not None
            else "N/A"
        )
        md.append(
            f"| `{g['away_team']} @ {g['home_team']}` | {g['away_team']} {int(g['away_score'])} – {g['home_team']} {int(g['home_score'])} | {len(sub_g)} | "
            f"{sub_g['abs_err_fpts_lstm'].mean():.2f} | {sub_g['abs_err_fpts_rnn'].mean():.2f} | {sub_g['abs_err_fpts_avg'].mean():.2f} | {top_txt} |"
        )

    vegas_json = week_dir / "vegas_lines.json"
    if has_lgbm and not vegas_json.exists():
        try:
            subprocess.run(
                [sys.executable, str(PROJECT_DIR / "vegas_lines.py"), "--season", str(season), "--week", str(week)],
                check=True,
            )
        except Exception as exc:
            print(f"Warning: vegas_lines.py skipped for backtest ({exc})")

    if vegas_json.exists():
        import json as _json
        vdata = _json.loads(vegas_json.read_text(encoding="utf-8"))
        vbt = vdata.get("propBacktest")
        if vbt:
            md.extend([
                "",
                "## 5. DraftKings / Vegas Prop Betting Backtest (`-110` Standard Juice)",
                "",
                "| Tier | Graded | `W–L–P` | Win % | Profit (Units) | ROI % |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ])
            for key_name in ("valuePlus", "strong", "leanPlus", "agreeValue", "allGraded"):
                row_b = vbt.get(key_name)
                if not row_b:
                    continue
                wr = f"{row_b['winRate']:.1f}%" if row_b.get("winRate") is not None else "—"
                roi = f"{row_b['roiPct']:+.1f}%" if row_b.get("roiPct") is not None else "—"
                md.append(
                    f"| {row_b['label']} | {row_b['graded']} | {row_b['wins']}-{row_b['losses']}-{row_b['pushes']} | {wr} | {row_b['profitUnits']:+.2f}u | {roi} |"
                )

    md_path = week_dir / f"week_{week}_{season}_backtest_comparison.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    print(
        f"Backtest saved for {season} Week {week}: active_played={ov_act['n']}, "
        + (f"LGBM MAE={ov_act['lgbmMae']:.2f}, " if has_lgbm else "")
        + f"LSTM MAE={ov_act['lstmMae']:.2f}, RNN MAE={ov_act['rnnMae']:.2f}, Avg MAE={ov_act['avgMae']:.2f}"
    )
    print(f"  CSV: {csv_path}")
    print(f"  Report: {md_path}")
    return {"overall_active": ov_act, "csv": csv_path, "report": md_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest completed week and roll predictions forward to next week.")
    parser.add_argument("--season", type=int, default=None)
    parser.add_argument("--completed-week", type=int, default=None)
    parser.add_argument("--next-week", type=int, default=None)
    parser.add_argument("--backtest-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    outputs_dir = PROJECT_DIR / "outputs"
    det_season, det_week = discover_latest_week(outputs_dir)
    season = args.season or det_season
    completed_week = args.completed_week or det_week
    next_week = args.next_week or (completed_week + 1)

    week_dir = outputs_dir / f"week_{completed_week}_{season}"
    if not (week_dir / "all_predictions.csv").exists() or not (week_dir / "rnn" / "all_predictions.csv").exists():
        raise FileNotFoundError(f"Missing LSTM or SimpleRNN prediction CSVs in {week_dir}")

    ns = load_notebook_namespace(PROJECT_DIR / "FinalProject.ipynb")
    is_complete, games_df, w_ps, reason = verify_week_completed(season, completed_week, ns)
    print(f"Rollover check ({season} Week {completed_week}): {reason}")

    if not is_complete and not args.force:
        print("Exiting cleanly without modifying files until all games in the week are final.")
        return

    if is_complete or (not games_df.empty and not w_ps.empty):
        run_backtest_for_week(season, completed_week, week_dir, games_df, w_ps, ns)

    if not args.backtest_only:
        next_games = ns["get_nfl_games"](season, next_week)
        if next_games.empty:
            print(f"No scheduled games found for {season} Week {next_week}; skipping next-week predictions.")
        else:
            next_dir = outputs_dir / f"week_{next_week}_{season}"
            have_lstm = (next_dir / "all_predictions.csv").exists()
            have_rnn = (next_dir / "rnn" / "all_predictions.csv").exists()
            have_lgbm = (next_dir / "lgbm" / "all_predictions.csv").exists()
            if args.force or not (have_lstm and have_rnn):
                print(f"Generating v1 predictions for {season} Week {next_week} ({len(next_games)} games)...")
                subprocess.run(
                    [
                        sys.executable,
                        str(PROJECT_DIR / "run_week_predictions.py"),
                        "--season", str(season),
                        "--week", str(next_week),
                        "--model-type", "lstm",
                        "--seed", str(args.seed),
                        "--output-dir", str(next_dir),
                    ],
                    check=True,
                )
                subprocess.run(
                    [
                        sys.executable,
                        str(PROJECT_DIR / "run_week_predictions.py"),
                        "--season", str(season),
                        "--week", str(next_week),
                        "--model-type", "rnn",
                        "--seed", str(args.seed),
                        "--output-dir", str(next_dir / "rnn"),
                    ],
                    check=True,
                )
            else:
                print(f"V1 predictions for {season} Week {next_week} already exist in {next_dir}; skipping rerun.")

            if args.force or not have_lgbm:
                print(f"Generating Global LightGBM (v2) predictions for {season} Week {next_week}...")
                subprocess.run(
                    [
                        sys.executable,
                        str(PROJECT_DIR / "lgbm_model.py"),
                        "--season", str(season),
                        "--week", str(next_week),
                        "--seed", str(args.seed),
                        "--output-dir", str(next_dir / "lgbm"),
                    ],
                    check=True,
                )
            else:
                print(f"LightGBM predictions for {season} Week {next_week} already exist in {next_dir / 'lgbm'}; skipping rerun.")

            print(f"Fetching Vegas/DraftKings lines & scoring prop bets for {season} Week {next_week}...")
            subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_DIR / "vegas_lines.py"),
                    "--season", str(season),
                    "--week", str(next_week),
                ],
                check=True,
            )

    print("Rebuilding GitHub Pages dashboard data via build_site.py...")
    subprocess.run([sys.executable, str(PROJECT_DIR / "build_site.py")], check=True)


if __name__ == "__main__":
    main()
