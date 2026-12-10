"""Benchmark Rolling Baseline, Global LightGBM, LSTM, and SimpleRNN on 2026 NFL Weeks 6-13."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from build_site import STAT_LABELS, calc_error_metrics, safe_pearson  # noqa: E402
from lgbm_model import (  # noqa: E402
    LGBM_TARGET_COLS,
    FeatureContext,
    predict_lgbm_week,
    predict_rolling_baseline,
)
from run_week_predictions import load_notebook_namespace  # noqa: E402

# Avoid importing HEADLINE_STAT from lgbm_model since it wasn't defined there
HEADLINE_STAT = {
    "QB": "passing_yards",
    "RB": "rushing_yards",
    "WR": "receiving_yards",
    "TE": "receiving_yards",
}

V1_POS_COLS = {
    "QB": ["completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions"],
    "RB": ["carries", "rushing_yards", "rushing_tds", "receptions", "receiving_yards", "receiving_tds"],
    "WR": ["targets", "receptions", "receiving_yards", "receiving_tds"],
    "TE": ["targets", "receptions", "receiving_yards", "receiving_tds"],
}


def compute_row_fpts(row: pd.Series, suffix: str, include_qb_rush: bool = False) -> float:
    pos = row["Position"]
    g = lambda c: float(row.get(f"{c}{suffix}", 0.0) or 0.0)
    if pos == "QB":
        pts = g("passing_yards") / 25.0 + g("passing_tds") * 4.0 - g("passing_interceptions") * 2.0
        if include_qb_rush:
            pts += g("rushing_yards") / 10.0 + g("rushing_tds") * 6.0
        return pts
    if pos == "RB":
        return g("rushing_yards") / 10.0 + g("rushing_tds") * 6.0 + g("receptions") + g("receiving_yards") / 10.0 + g("receiving_tds") * 6.0
    return g("receptions") + g("receiving_yards") / 10.0 + g("receiving_tds") * 6.0


def h2h(y_true: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[int, int, int]:
    ea = np.abs(a - y_true)
    eb = np.abs(b - y_true)
    aw = int(np.sum(ea + 1e-6 < eb))
    bw = int(np.sum(eb + 1e-6 < ea))
    return aw, bw, int(len(y_true) - aw - bw)


def eval_pair(y_true: np.ndarray, y_base: np.ndarray, y_lgb: np.ndarray) -> dict:
    mb = calc_error_metrics(y_true, y_base)
    ml = calc_error_metrics(y_true, y_lgb)
    lw, bw, ties = h2h(y_true, y_lgb, y_base)
    return {
        "n": int(len(y_true)),
        "actualMean": mb["meanActual"],
        "baseMean": mb["meanPred"],
        "baseMae": mb["mae"],
        "baseRmse": mb["rmse"],
        "baseBias": mb["bias"],
        "baseR": mb["r"],
        "lgbMean": ml["meanPred"],
        "lgbMae": ml["mae"],
        "lgbRmse": ml["rmse"],
        "lgbBias": ml["bias"],
        "lgbR": ml["r"],
        "lgbWins": lw,
        "baseWins": bw,
        "ties": ties,
    }


def eval_four(y_true: np.ndarray, y_lstm: np.ndarray, y_rnn: np.ndarray, y_base: np.ndarray, y_lgb: np.ndarray) -> dict:
    y_avg = 0.5 * (y_lstm + y_rnn)
    return {
        "n": int(len(y_true)),
        "actualMean": round(float(np.mean(y_true)), 2) if len(y_true) else 0.0,
        "lstm": calc_error_metrics(y_true, y_lstm),
        "rnn": calc_error_metrics(y_true, y_rnn),
        "v1Avg": calc_error_metrics(y_true, y_avg),
        "baseline": calc_error_metrics(y_true, y_base),
        "lgbm": calc_error_metrics(y_true, y_lgb),
    }


def attach_actuals(pred_df: pd.DataFrame, season: int, week: int, ctx: FeatureContext, actuals_df: pd.DataFrame) -> pd.DataFrame:
    strip_name = ctx.ns["_strip_name_suffix"]
    dc = ctx.ns["get_depth_chart"](season, week)
    dc_id = {}
    dc_clean = {}
    for _, r in dc.iterrows():
        gid = "" if pd.isna(r["gsis_id"]) else str(r["gsis_id"]).strip()
        dc_id.setdefault((r["team"], r["position"], str(r["full_name"]).strip()), gid)
        dc_clean.setdefault((r["team"], strip_name(r["full_name"])), gid)

    w_act = actuals_df[(actuals_df["season"] == season) & (actuals_df["week"] == week)].copy()
    w_act["clean_name"] = w_act["player_display_name"].map(strip_name)
    act_by_id = {str(r["player_id"]).strip(): r for _, r in w_act.iterrows() if pd.notna(r["player_id"])}
    act_by_tc = {(r["team"], r["clean_name"]): r for _, r in w_act.iterrows()}

    all_cols = sorted({c for cols in LGBM_TARGET_COLS.values() for c in cols})
    act_dict = {f"{c}_actual": [] for c in all_cols}
    played = []
    gsis = []
    for _, r in pred_df.iterrows():
        team, pos, name = str(r["Team"]), str(r["Position"]), str(r["Name"]).strip()
        clean = strip_name(name)
        gid = dc_id.get((team, pos, name)) or dc_clean.get((team, clean), "")
        gsis.append(gid)
        ar = act_by_id.get(gid) if gid else None
        if ar is None:
            ar = act_by_tc.get((team, clean))
        played.append(ar is not None)
        pos_set = set(LGBM_TARGET_COLS[pos])
        for c in all_cols:
            if c not in pos_set:
                act_dict[f"{c}_actual"].append(np.nan)
            elif ar is not None:
                val = ar.get(c, 0.0)
                act_dict[f"{c}_actual"].append(0.0 if pd.isna(val) else float(val))
            else:
                act_dict[f"{c}_actual"].append(0.0)

    out = pred_df.copy()
    out["gsis_id"] = gsis
    out["played"] = played
    for k, v in act_dict.items():
        out[k] = v
    return out


def main() -> None:
    ns = load_notebook_namespace(PROJECT_DIR / "FinalProject.ipynb")
    seasons = list(range(2021, 2027))
    print("Building unified 2021-2026 FeatureContext for benchmark...")
    ctx = FeatureContext(seasons, ns=ns)
    ps_all = ns["load_player_stats_df"](2026)
    ps_reg = ps_all[ps_all["season_type"] == "REG"].copy()

    weeks = list(range(6, 14))
    weekly_records = []
    combined_frames = []
    w13_importances = {}

    for wk in weeks:
        print(f"Benchmarking 2026 Week {wk}...")
        inf_df = ctx.build_inference_frame(2026, wk)
        base_df = predict_rolling_baseline(ctx, 2026, wk, inf_df=inf_df, use_injury_adjustment=True)
        if wk == 13:
            lgb_df, w13_importances = predict_lgbm_week(ctx, 2026, wk, inf_df=inf_df, seed=42, use_injury_adjustment=True, return_importances=True)
        else:
            lgb_df = predict_lgbm_week(ctx, 2026, wk, inf_df=inf_df, seed=42, use_injury_adjustment=True)

        # Verify zero NaNs / negative predictions on positional targets
        for pos, cols in LGBM_TARGET_COLS.items():
            for df_chk in (base_df, lgb_df):
                sub_chk = df_chk[df_chk["Position"] == pos][cols]
                assert sub_chk.isna().sum().sum() == 0
                assert float(sub_chk.min().min()) >= 0.0

        all_cols = sorted({c for cols in LGBM_TARGET_COLS.values() for c in cols})
        key_cols = ["Name", "Position", "Team", "Opponent", "Roster_Status", "Injury_Status", "Injury", "Availability_Mult", "game_id"]
        merged = base_df[key_cols + all_cols].merge(
            lgb_df[["Name", "Position", "Team", "game_id"] + all_cols],
            on=["Name", "Position", "Team", "game_id"],
            suffixes=("_base", "_lgb"),
            validate="one_to_one",
        )
        merged["week"] = wk
        merged = attach_actuals(merged, 2026, wk, ctx, ps_reg)
        for sfx, full_col, pass_col in (
            ("_actual", "fpts_full_actual", "fpts_pass_actual"),
            ("_base", "fpts_full_base", "fpts_pass_base"),
            ("_lgb", "fpts_full_lgb", "fpts_pass_lgb"),
        ):
            merged[full_col] = merged.apply(lambda r: compute_row_fpts(r, sfx, include_qb_rush=True), axis=1)
            merged[pass_col] = merged.apply(lambda r: compute_row_fpts(r, sfx, include_qb_rush=False), axis=1)

        act_wk = merged[merged["played"] & (merged["Availability_Mult"] > 0.0)]
        wk_eval = eval_pair(
            act_wk["fpts_full_actual"].to_numpy(float),
            act_wk["fpts_full_base"].to_numpy(float),
            act_wk["fpts_full_lgb"].to_numpy(float),
        )
        wk_eval["week"] = wk
        weekly_records.append(wk_eval)
        combined_frames.append(merged)
        print(
            f"  Week {wk}: active_played={wk_eval['n']} | Base MAE={wk_eval['baseMae']:.2f} (r={wk_eval['baseR']}) "
            f"vs LightGBM MAE={wk_eval['lgbMae']:.2f} (r={wk_eval['lgbR']}) | H2H L={wk_eval['lgbWins']} B={wk_eval['baseWins']}"
        )

    all_w6_w13 = pd.concat(combined_frames, ignore_index=True)
    act_all = all_w6_w13[all_w6_w13["played"] & (all_w6_w13["Availability_Mult"] > 0.0)].copy()

    overall_full = eval_pair(
        act_all["fpts_full_actual"].to_numpy(float),
        act_all["fpts_full_base"].to_numpy(float),
        act_all["fpts_full_lgb"].to_numpy(float),
    )
    by_pos_w6_w13 = {}
    for pos in ("QB", "RB", "WR", "TE"):
        sub = act_all[act_all["Position"] == pos]
        fpts_res = eval_pair(
            sub["fpts_full_actual"].to_numpy(float),
            sub["fpts_full_base"].to_numpy(float),
            sub["fpts_full_lgb"].to_numpy(float),
        )
        props = {}
        for c in LGBM_TARGET_COLS[pos]:
            props[c] = eval_pair(
                sub[f"{c}_actual"].to_numpy(float),
                sub[f"{c}_base"].to_numpy(float),
                sub[f"{c}_lgb"].to_numpy(float),
            )
            props[c]["label"] = STAT_LABELS.get(c, c)
        by_pos_w6_w13[pos] = {"fpts": fpts_res, "props": props}

    # --- 4-Model Head-to-Head on Weeks 12 & 13 ---
    v1_frames = []
    for wk in (12, 13):
        wdir = PROJECT_DIR / "outputs" / f"week_{wk}_2026"
        lstm_w = pd.read_csv(wdir / "all_predictions.csv")
        rnn_w = pd.read_csv(wdir / "rnn" / "all_predictions.csv")
        v1_all_cols = sorted({c for cols in V1_POS_COLS.values() for c in cols})
        v1_m = lstm_w[["Name", "Position", "Team", "game_id"] + v1_all_cols].merge(
            rnn_w[["Name", "Position", "Team", "game_id"] + v1_all_cols],
            on=["Name", "Position", "Team", "game_id"],
            suffixes=("_lstm", "_rnn"),
            validate="one_to_one",
        )
        v1_m["week"] = wk
        v1_frames.append(v1_m)

    v1_df = pd.concat(v1_frames, ignore_index=True)
    w12_13_v2 = all_w6_w13[all_w6_w13["week"].isin([12, 13])].copy()
    four_merged = w12_13_v2.merge(v1_df, on=["week", "Name", "Position", "Team", "game_id"], how="left")

    four_active = four_merged[four_merged["played"] & (four_merged["Availability_Mult"] > 0.0)].copy()
    has_v1 = four_active["passing_yards_lstm"].notna() | four_active["rushing_yards_lstm"].notna() | four_active["receiving_yards_lstm"].notna()
    shared = four_active[has_v1].copy()
    extra_v2 = four_active[~has_v1].copy()

    shared["fpts_pass_lstm"] = shared.apply(lambda r: compute_row_fpts(r, "_lstm", include_qb_rush=False), axis=1)
    shared["fpts_pass_rnn"] = shared.apply(lambda r: compute_row_fpts(r, "_rnn", include_qb_rush=False), axis=1)

    four_overall = eval_four(
        shared["fpts_pass_actual"].to_numpy(float),
        shared["fpts_pass_lstm"].to_numpy(float),
        shared["fpts_pass_rnn"].to_numpy(float),
        shared["fpts_pass_base"].to_numpy(float),
        shared["fpts_pass_lgb"].to_numpy(float),
    )

    four_by_pos = {}
    for pos in ("QB", "RB", "WR", "TE"):
        sub = shared[shared["Position"] == pos]
        fres = eval_four(
            sub["fpts_pass_actual"].to_numpy(float),
            sub["fpts_pass_lstm"].to_numpy(float),
            sub["fpts_pass_rnn"].to_numpy(float),
            sub["fpts_pass_base"].to_numpy(float),
            sub["fpts_pass_lgb"].to_numpy(float),
        )
        prop_res = {}
        for c in V1_POS_COLS[pos]:
            prop_res[c] = eval_four(
                sub[f"{c}_actual"].to_numpy(float),
                sub[f"{c}_lstm"].to_numpy(float),
                sub[f"{c}_rnn"].to_numpy(float),
                sub[f"{c}_base"].to_numpy(float),
                sub[f"{c}_lgb"].to_numpy(float),
            )
            prop_res[c]["label"] = STAT_LABELS.get(c, c)
        four_by_pos[pos] = {"fpts": fres, "props": prop_res}

    # LightGBM full QB FPTS (with rushing) on shared Week 12-13 QBs
    qb_sh = shared[shared["Position"] == "QB"]
    qb_full_lgb = eval_pair(
        qb_sh["fpts_full_actual"].to_numpy(float),
        qb_sh["fpts_full_base"].to_numpy(float),
        qb_sh["fpts_full_lgb"].to_numpy(float),
    )

    extra_summary = {
        "n": int(len(extra_v2)),
        "players": extra_v2[["week", "Name", "Position", "Team", "fpts_full_actual", "fpts_full_lgb"]].to_dict(orient="records"),
        "lgb_metrics": calc_error_metrics(extra_v2["fpts_full_actual"].to_numpy(float), extra_v2["fpts_full_lgb"].to_numpy(float)) if len(extra_v2) else None,
        "base_metrics": calc_error_metrics(extra_v2["fpts_full_actual"].to_numpy(float), extra_v2["fpts_full_base"].to_numpy(float)) if len(extra_v2) else None,
    }

    # Save JSON + Markdown Report
    bench_dir = PROJECT_DIR / "outputs" / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    summary_json = {
        "w6_w13_overall": overall_full,
        "w6_w13_weekly": weekly_records,
        "w6_w13_by_position": by_pos_w6_w13,
        "w12_w13_four_model_overall": four_overall,
        "w12_w13_four_model_by_position": four_by_pos,
        "w12_w13_qb_full_with_rushing": qb_full_lgb,
        "w12_w13_extra_returning_players": extra_summary,
        "w13_top_feature_importances": {
            pos: w13_importances.get(pos, {}).get(HEADLINE_STAT[pos], {})
            for pos in ("QB", "RB", "WR", "TE")
        },
    }
    json_path = bench_dir / "model_benchmark_2026_w6_w13.json"
    json_path.write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    # Render Markdown Benchmark Report
    md = [
        "# 2026 NFL Model Benchmark: Rolling Baseline vs. Global LightGBM vs. LSTM vs. SimpleRNN",
        "",
        "Strict point-in-time backtests using **2021–2026** nflverse training data (`nflreadpy` usage, snap counts, Vegas spreads/totals, weather, shrunk position-specific defense, and vacated teammate workload).",
        "",
        "## 1. 8-Week Rolling Backtest (`2026 Weeks 6–13`, `Active & Played` Cohort)",
        "",
        f"- **Sample Size:** `n = {overall_full['n']}` player-games (`Weeks 6–13`)",
        f"- **Rolling Baseline (0.6×Roll5 + 0.4×SznAvg × Def × Inj):** `{overall_full['baseMae']:.2f}` PPR FPTS MAE | `{overall_full['baseRmse']:.2f}` RMSE | `r = {overall_full['baseR']}`",
        f"- **Global LightGBM (2021–2026):** **`{overall_full['lgbMae']:.2f}` PPR FPTS MAE** | **`{overall_full['lgbRmse']:.2f}` RMSE** | **`r = {overall_full['lgbR']}`** (H2H wins: **{overall_full['lgbWins']}** vs. {overall_full['baseWins']}, {overall_full['ties']} ties)",
        "",
        "### Weekly Progression (`2026 Weeks 6–13`)",
        "",
        "| Week | `n` | Actual Mean | Baseline MAE (`r`) | LightGBM MAE (`r`) | H2H (LGB – Base) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for wr in weekly_records:
        md.append(
            f"| Week {wr['week']} | {wr['n']} | {wr['actualMean']:.2f} | {wr['baseMae']:.2f} ({wr['baseR']}) | **{wr['lgbMae']:.2f}** ({wr['lgbR']}) | {wr['lgbWins']} – {wr['baseWins']} |"
        )

    md.extend([
        "",
        "### Positional & Individual Prop Accuracy (`Weeks 6–13`)",
        "",
        "| Pos | Prop / Stat | `n` | Act Mean | Baseline MAE (`r`) | LightGBM MAE (`r`) | H2H (LGB – Base) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for pos in ("QB", "RB", "WR", "TE"):
        pf = by_pos_w6_w13[pos]["fpts"]
        md.append(
            f"| **{pos}** | **PPR Fantasy Points{' (incl. Rush)' if pos == 'QB' else ''}** | {pf['n']} | {pf['actualMean']:.2f} | {pf['baseMae']:.2f} ({pf['baseR']}) | **{pf['lgbMae']:.2f}** ({pf['lgbR']}) | {pf['lgbWins']}–{pf['baseWins']} |"
        )
        for c, pr in by_pos_w6_w13[pos]["props"].items():
            md.append(
                f"| {pos} | {pr['label']} | {pr['n']} | {pr['actualMean']:.2f} | {pr['baseMae']:.2f} ({pr['baseR']}) | {pr['lgbMae']:.2f} ({pr['lgbR']}) | {pr['lgbWins']}–{pr['baseWins']} |"
            )

    md.extend([
        "",
        "## 2. 4-Model Head-to-Head Comparison (`2026 Weeks 12–13` Shared Active Cohort)",
        "",
        f"Evaluated on the exact `{four_overall['n']}` active player-games predicted by **all 4 models** (QB FPTS use passing stats only for apples-to-apples fairness with LSTM/SimpleRNN):",
        "",
        "| Pos | Prop / Stat | `n` | LSTM MAE (`r`) | RNN MAE (`r`) | V1 Avg MAE (`r`) | Baseline MAE (`r`) | LightGBM MAE (`r`) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **ALL** | **PPR FPTS (QB Pass-Only)** | **{four_overall['n']}** | {four_overall['lstm']['mae']:.2f} ({four_overall['lstm']['r']}) | {four_overall['rnn']['mae']:.2f} ({four_overall['rnn']['r']}) | {four_overall['v1Avg']['mae']:.2f} ({four_overall['v1Avg']['r']}) | {four_overall['baseline']['mae']:.2f} ({four_overall['baseline']['r']}) | **{four_overall['lgbm']['mae']:.2f}** ({four_overall['lgbm']['r']}) |",
    ])
    for pos in ("QB", "RB", "WR", "TE"):
        fp = four_by_pos[pos]["fpts"]
        md.append(
            f"| **{pos}** | **PPR FPTS{' (Pass)' if pos == 'QB' else ''}** | {fp['n']} | {fp['lstm']['mae']:.2f} ({fp['lstm']['r']}) | {fp['rnn']['mae']:.2f} ({fp['rnn']['r']}) | {fp['v1Avg']['mae']:.2f} ({fp['v1Avg']['r']}) | {fp['baseline']['mae']:.2f} ({fp['baseline']['r']}) | **{fp['lgbm']['mae']:.2f}** ({fp['lgbm']['r']}) |"
        )
        for c, pr in four_by_pos[pos]["props"].items():
            md.append(
                f"| {pos} | {pr['label']} | {pr['n']} | {pr['lstm']['mae']:.2f} ({pr['lstm']['r']}) | {pr['rnn']['mae']:.2f} ({pr['rnn']['r']}) | {pr['v1Avg']['mae']:.2f} ({pr['v1Avg']['r']}) | {pr['baseline']['mae']:.2f} ({pr['baseline']['r']}) | {pr['lgbm']['mae']:.2f} ({pr['lgbm']['r']}) |"
            )

    md.extend([
        "",
        f"- **Full QB FPTS (incl. Rushing Yards & TDs, `n = {qb_full_lgb['n']}`):** LightGBM MAE `{qb_full_lgb['lgbMae']:.2f}` (`r = {qb_full_lgb['lgbR']}`) vs. Baseline MAE `{qb_full_lgb['baseMae']:.2f}` (`r = {qb_full_lgb['baseR']}`).",
        f"- **Extra Returning / Low-Game Players Covered by LightGBM (`n = {extra_summary['n']}` in Weeks 12–13):** Skipped by LSTM/RNN due to `<= 4` 2026 games; LightGBM achieved `{extra_summary['lgb_metrics']['mae'] if extra_summary['lgb_metrics'] else 'N/A'}` MAE (`r = {extra_summary['lgb_metrics']['r'] if extra_summary['lgb_metrics'] else 'N/A'}`).",
        "",
        "## 3. Top Features Learned by LightGBM (Week 13 Headline Yards)",
        "",
    ])
    for pos in ("QB", "RB", "WR", "TE"):
        h_col = HEADLINE_STAT[pos]
        imp = w13_importances.get(pos, {}).get(h_col, {})
        top_str = ", ".join(f"`{k}` ({v})" for k, v in list(imp.items())[:8])
        md.append(f"- **{pos} (`{h_col}`):** {top_str}")

    md_path = bench_dir / "model_benchmark_2026_w6_w13.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n=== BENCHMARK COMPLETE ===")
    print("W6-W13 Overall: Base MAE=", overall_full["baseMae"], "vs LightGBM MAE=", overall_full["lgbMae"], "| r:", overall_full["baseR"], "->", overall_full["lgbR"])
    print("W12-W13 4-Model Overall FPTS MAE:", {k: (four_overall[k]["mae"], four_overall[k]["r"]) for k in ("lstm", "rnn", "v1Avg", "baseline", "lgbm")})
    print("Saved:", md_path, "and", json_path)


if __name__ == "__main__":
    main()
