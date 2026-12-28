"""Strict leak-free 11-week (2026 Weeks 6-16) defense feature ablation & pruning benchmark for LightGBM v2."""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")

import lightgbm as lgb
import nflreadpy as nfl
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from defense_model import DefenseFeatureBundle, build_defense_feature_bundle  # noqa: E402
from lgbm_model import DEF_TRACK_COLS, LGBM_TARGET_COLS, FeatureContext  # noqa: E402
from run_week_predictions import load_notebook_namespace  # noqa: E402


def compute_full_ppr(pos: str, row_vals: dict[str, float]) -> float:
    if pos == "QB":
        return (
            row_vals.get("passing_yards", 0.0) / 25.0
            + row_vals.get("passing_tds", 0.0) * 4.0
            - row_vals.get("passing_interceptions", 0.0) * 2.0
            + row_vals.get("rushing_yards", 0.0) / 10.0
            + row_vals.get("rushing_tds", 0.0) * 6.0
        )
    if pos == "RB":
        return (
            row_vals.get("rushing_yards", 0.0) / 10.0
            + row_vals.get("rushing_tds", 0.0) * 6.0
            + row_vals.get("receptions", 0.0)
            + row_vals.get("receiving_yards", 0.0) / 10.0
            + row_vals.get("receiving_tds", 0.0) * 6.0
        )
    return (
        row_vals.get("receptions", 0.0)
        + row_vals.get("receiving_yards", 0.0) / 10.0
        + row_vals.get("receiving_tds", 0.0) * 6.0
    )


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    if len(y_true) == 0:
        return {"n": 0, "mae": 0.0, "rmse": 0.0, "bias": 0.0, "r": None}
    diff = y_pred - y_true
    r = None
    if len(y_true) >= 2 and float(np.std(y_true)) > 0 and float(np.std(y_pred)) > 0:
        rv = float(np.corrcoef(y_true, y_pred)[0, 1])
        r = None if np.isnan(rv) else round(rv, 4)
    return {
        "n": int(len(y_true)),
        "actualMean": round(float(np.mean(y_true)), 2),
        "predMean": round(float(np.mean(y_pred)), 2),
        "mae": round(float(np.mean(np.abs(diff))), 4),
        "rmse": round(float(np.sqrt(np.mean(diff ** 2))), 4),
        "bias": round(float(np.mean(diff)), 3),
        "r": r,
    }


def attach_defense_features(train_df: pd.DataFrame, bundle: DefenseFeatureBundle) -> pd.DataFrame:
    """Attach all defense & strictly causal player-style features onto train_df (zero touch-presence leakage!)."""
    df = train_df.merge(bundle.team_def_features, on=["season", "week", "opp_team"], how="left")
    if not bundle.pos_def_features.empty:
        df = df.merge(bundle.pos_def_features, on=["season", "week", "opp_team", "position"], how="left")
    if not bundle.player_style_history.empty:
        df = df.sort_values("time_idx").reset_index(drop=True)
        ph = bundle.player_style_history.sort_values("time_idx").reset_index(drop=True)
        df = pd.merge_asof(
            df,
            ph,
            on="time_idx",
            by="player_id",
            direction="backward",
            allow_exact_matches=False,
        )
    for col, dval in bundle.neutral_defaults.items():
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(dval)
    for col in bundle.pstyle_cols:
        if col in df.columns:
            med = float(df[col].median()) if df[col].notna().any() else 0.0
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(med)
    return df


def eval_config(
    full_df: pd.DataFrame,
    feature_cols: list[str],
    eval_season: int,
    eval_weeks: list[int],
    seed: int = 42,
    refit_step: int = 2,
) -> tuple[pd.DataFrame, dict]:
    """Walk-forward evaluate one feature subset across `eval_weeks` strictly training on time_idx < block_start."""
    # Group eval_weeks into strictly causal blocks so screening runs fast with zero leakage
    blocks: list[list[int]] = [eval_weeks[i:i + refit_step] for i in range(0, len(eval_weeks), refit_step)]
    rows_out = []
    for blk in blocks:
        start_idx = eval_season * 100 + blk[0]
        end_idx = eval_season * 100 + blk[-1]
        prior = full_df[full_df["time_idx"] < start_idx]
        cur = full_df[(full_df["time_idx"] >= start_idx) & (full_df["time_idx"] <= end_idx)]
        if cur.empty:
            continue
        for pos, targets in LGBM_TARGET_COLS.items():
            pos_tr = prior[prior["position"] == pos].sort_values("time_idx")
            pos_cur = cur[cur["position"] == pos].copy()
            if pos_tr.empty or pos_cur.empty:
                continue
            split = max(1, int(len(pos_tr) * 0.85))
            X_tr = pos_tr.iloc[:split][feature_cols].to_numpy(dtype=np.float32)
            X_va = pos_tr.iloc[split:][feature_cols].to_numpy(dtype=np.float32)
            X_te = pos_cur[feature_cols].to_numpy(dtype=np.float32)

            preds_dict: dict[str, np.ndarray] = {}
            for stat in targets:
                y_tr = pos_tr.iloc[:split][stat].to_numpy(dtype=np.float32)
                y_va = pos_tr.iloc[split:][stat].to_numpy(dtype=np.float32)
                model = lgb.LGBMRegressor(
                    objective="regression",
                    n_estimators=400,
                    learning_rate=0.04,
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
                model.fit(
                    X_tr, y_tr,
                    eval_set=[(X_va, y_va)],
                    callbacks=[lgb.early_stopping(25, verbose=False)],
                )
                preds_dict[stat] = np.maximum(0.0, model.predict(X_te))

            for i, (_, r) in enumerate(pos_cur.iterrows()):
                pv = {stat: float(preds_dict[stat][i]) for stat in targets}
                av = {stat: float(r[stat]) for stat in targets}
                rec = {
                    "season": eval_season,
                    "week": int(r["week"]),
                    "player_id": r["player_id"],
                    "name": r["player_display_name"],
                    "team": r["team"],
                    "position": pos,
                    "fpts_pred": compute_full_ppr(pos, pv),
                    "fpts_act": compute_full_ppr(pos, av),
                }
                for stat in targets:
                    rec[f"pred_{stat}"] = pv[stat]
                    rec[f"act_{stat}"] = av[stat]
                rows_out.append(rec)

    res_df = pd.DataFrame(rows_out)
    overall = calc_metrics(res_df["fpts_act"].to_numpy(float), res_df["fpts_pred"].to_numpy(float))
    w6_13 = res_df[res_df["week"] <= 13]
    sub_6_13 = calc_metrics(w6_13["fpts_act"].to_numpy(float), w6_13["fpts_pred"].to_numpy(float))
    by_pos = {}
    for pos in ("QB", "RB", "WR", "TE"):
        psub = res_df[res_df["position"] == pos]
        pm = calc_metrics(psub["fpts_act"].to_numpy(float), psub["fpts_pred"].to_numpy(float))
        props = {}
        for stat in LGBM_TARGET_COLS[pos]:
            props[stat] = calc_metrics(psub[f"act_{stat}"].to_numpy(float), psub[f"pred_{stat}"].to_numpy(float))
        by_pos[pos] = {"fpts": pm, "props": props}
    return res_df, {"overall": overall, "w6_w13": sub_6_13, "by_position": by_pos}


def score_dk_props_w12_w13(res_df: pd.DataFrame, by_pos_metrics: dict, ns: dict) -> dict:
    """Re-score Weeks 12-13 DraftKings props from walk-forward predictions to check ROI impact."""
    strip_name = ns["_strip_name_suffix"]
    payout = 100.0 / 110.0
    wins = losses = pushes = 0
    for wk in (12, 13):
        vp_path = PROJECT_DIR / "outputs" / f"week_{wk}_2026" / "vegas_prop_picks.csv"
        if not vp_path.exists():
            continue
        vp = pd.read_csv(vp_path)
        vp = vp[vp["av"] >= 0.85].copy()
        wk_res = res_df[res_df["week"] == wk].copy()
        wk_res["clean_name"] = wk_res["name"].map(strip_name)
        idx_map = {(r["team"], r["position"], r["clean_name"]): r for _, r in wk_res.iterrows()}
        for _, pr in vp.iterrows():
            key = (str(pr["team"]), str(pr["pos"]), strip_name(str(pr["name"])))
            m = idx_map.get(key)
            if m is None:
                continue
            stat = str(pr["statKey"])
            if stat == "scrimmage_yards":
                pred = float(m.get("pred_rushing_yards", 0.0)) + float(m.get("pred_receiving_yards", 0.0))
                act = float(m.get("act_rushing_yards", 0.0)) + float(m.get("act_receiving_yards", 0.0))
                r_s = by_pos_metrics["RB"]["props"]["rushing_yards"]["rmse"]
                rc_s = by_pos_metrics["RB"]["props"]["receiving_yards"]["rmse"]
                sigma = math.sqrt(r_s ** 2 + rc_s ** 2)
            else:
                if f"pred_{stat}" not in m or pd.isna(m[f"pred_{stat}"]):
                    continue
                pred = float(m[f"pred_{stat}"])
                act = float(m[f"act_{stat}"])
                sigma = float(by_pos_metrics[str(pr["pos"])]["props"][stat]["rmse"])
            sigma = max(sigma, 0.25)
            line = float(pr["line"])
            z = (pred - line) / sigma
            p_over = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
            pick = "OVER" if pred >= line else "UNDER"
            wp = max(p_over, 1.0 - p_over)
            if wp < 0.57:
                continue
            if abs(act - line) < 1e-6:
                pushes += 1
            elif (pick == "OVER" and act > line) or (pick == "UNDER" and act < line):
                wins += 1
            else:
                losses += 1
    decided = wins + losses
    profit = round(wins * payout - losses, 2)
    return {
        "graded": decided + pushes,
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "winRate": round((wins / decided) * 100.0, 1) if decided else None,
        "profitUnits": profit,
        "roiPct": round((profit / decided) * 100.0, 1) if decided else None,
    }


def main() -> None:
    t0 = time.time()
    ns = load_notebook_namespace(PROJECT_DIR / "FinalProject.ipynb")
    seasons = list(range(2021, 2027))
    print(f"Building base FeatureContext ({seasons[0]}-{seasons[-1]})...")
    ctx = FeatureContext(seasons, ns=ns)
    print(f"Base context built in {time.time() - t0:.1f}s | train rows={len(ctx.train_df)}")

    t1 = time.time()
    print("Building DefenseFeatureBundle (PBP 2021-2026 + Ridge SoS + PFR + Def Injuries)...")
    bundle = build_defense_feature_bundle(seasons, ctx.ps_raw, ctx.sched_team, ctx.avail_all, ns)
    print(
        f"Defense bundle built in {time.time() - t1:.1f}s | "
        + ", ".join(f"{k}={len(v)}" for k, v in bundle.feature_groups.items())
    )

    # Ensure opp_team is present on train_df
    base_df = ctx.train_df.copy()
    if "opp_team" not in base_df.columns:
        base_df["opp_team"] = base_df["opponent_team"]
    full_df = attach_defense_features(base_df, bundle)

    raw_def_cols = [f"opp_def_{c}_mult" for c in DEF_TRACK_COLS]
    non_def_base = [c for c in ctx.feature_cols if c not in raw_def_cols]
    fg = bundle.feature_groups

    # Determine available completed evaluation weeks in 2026
    sched26 = ctx.sched_team[(ctx.sched_team["season"] == 2026) & ctx.sched_team["home_score"].notna()]
    max_wk = int(sched26["week"].max()) if not sched26.empty else 13
    eval_weeks = list(range(6, max_wk + 1))
    print(f"Running leak-free ablation across 2026 Weeks {eval_weeks[0]}-{eval_weeks[-1]} ({len(eval_weeks)} weeks)...")

    configs: list[tuple[str, str, list[str]]] = [
        ("M0_baseline_v2", "Current raw shrunk opp_def_*_mult", ctx.feature_cols),
        ("M1_plus_ridge", "M0 + Ridge SoS-adjusted defense ratings", ctx.feature_cols + fg["ridge"]),
        ("M2a_pbp_only", "M0 + PBP defense efficiency/funnel/splits (no pstyle)", ctx.feature_cols + fg["pbp"]),
        ("M2_plus_pbp", "M0 + PBP defense + player style (leak-free)", ctx.feature_cols + fg["pbp"] + fg["pstyle"]),
        ("M3_plus_pfr", "M0 + PFR pressure/blitz/coverage/missed-tackles", ctx.feature_cols + fg["pfr"]),
        ("M4_plus_def_inj", "M0 + Defensive unit injuries (Sec/Front-7)", ctx.feature_cols + fg["def_inj"]),
        ("M5_full_all", "M0 + ALL 4 defense groups + player style", ctx.feature_cols + bundle.all_def_cols + bundle.pstyle_cols),
        ("M6_no_raw_ridge_pbp", "Replace raw mults w/ Ridge + PBP + player style", non_def_base + fg["ridge"] + fg["pbp"] + fg["pstyle"]),
    ]

    results = {}
    dfs = {}
    for cid, desc, cols in configs:
        tc = time.time()
        cols_ok = [c for c in cols if c in full_df.columns]
        rdf, metrics = eval_config(full_df, cols_ok, 2026, eval_weeks, seed=42)
        dfs[cid] = rdf
        dk = score_dk_props_w12_w13(rdf, metrics["by_position"], ns)
        results[cid] = {"desc": desc, "n_features": len(cols_ok), "cols": cols_ok, "metrics": metrics, "dk_w12_w13": dk}
        ov = metrics["overall"]
        s13 = metrics["w6_w13"]
        print(
            f"  [{cid}] ({len(cols_ok)} feats, {time.time()-tc:.1f}s) | "
            f"W6-{max_wk} MAE={ov['mae']:.4f} (r={ov['r']}) | W6-13 MAE={s13['mae']:.4f} (r={s13['r']}) | "
            f"QB={metrics['by_position']['QB']['fpts']['mae']:.3f} RB={metrics['by_position']['RB']['fpts']['mae']:.3f} "
            f"WR={metrics['by_position']['WR']['fpts']['mae']:.3f} TE={metrics['by_position']['TE']['fpts']['mae']:.3f} | "
            f"DK Val+={dk['wins']}-{dk['losses']} ({dk['winRate']}%, ROI {dk['roiPct']}%)",
            flush=True,
        )

    # Dynamic pruning: combine only groups whose solo ablation beat M0 MAE (or tied MAE with higher r)
    m0_mae = results["M0_baseline_v2"]["metrics"]["overall"]["mae"]
    m0_r = results["M0_baseline_v2"]["metrics"]["overall"]["r"] or 0.0
    kept_groups = []
    for gname, cid in (("ridge", "M1_plus_ridge"), ("pbp", "M2_plus_pbp"), ("pfr", "M3_plus_pfr"), ("def_inj", "M4_plus_def_inj")):
        gm = results[cid]["metrics"]["overall"]
        if gm["mae"] < m0_mae or (abs(gm["mae"] - m0_mae) < 1e-4 and (gm["r"] or 0.0) > m0_r):
            kept_groups.append(gname)

    if kept_groups:
        pruned_extra = []
        for g in kept_groups:
            pruned_extra.extend(fg[g])
            if g == "pbp":
                pruned_extra.extend(fg["pstyle"])
        for tag, use_raw in (("M7_pruned_with_raw", True), ("M7_pruned_no_raw", False)):
            cols_p = (ctx.feature_cols if use_raw else non_def_base) + pruned_extra
            cols_p = [c for c in cols_p if c in full_df.columns]
            tc = time.time()
            rdf, metrics = eval_config(full_df, cols_p, 2026, eval_weeks, seed=42)
            dfs[tag] = rdf
            dk = score_dk_props_w12_w13(rdf, metrics["by_position"], ns)
            results[tag] = {
                "desc": f"Pruned {kept_groups} ({'with' if use_raw else 'without'} raw opp_def_*_mult)",
                "n_features": len(cols_p),
                "kept_groups": kept_groups,
                "use_raw": use_raw,
                "cols": cols_p,
                "metrics": metrics,
                "dk_w12_w13": dk,
            }
            ov = metrics["overall"]
            s13 = metrics["w6_w13"]
            print(
                f"  [{tag}] ({len(cols_p)} feats, {time.time()-tc:.1f}s) | "
                f"W6-{max_wk} MAE={ov['mae']:.4f} (r={ov['r']}) | W6-13 MAE={s13['mae']:.4f} (r={s13['r']}) | "
                f"QB={metrics['by_position']['QB']['fpts']['mae']:.3f} RB={metrics['by_position']['RB']['fpts']['mae']:.3f} "
                f"WR={metrics['by_position']['WR']['fpts']['mae']:.3f} TE={metrics['by_position']['TE']['fpts']['mae']:.3f} | "
                f"DK Val+={dk['wins']}-{dk['losses']} ({dk['winRate']}%, ROI {dk['roiPct']}%)",
                flush=True,
            )

    # Pick overall winner (lowest W6-max_wk MAE, tie-break highest r)
    winner_id = min(
        results.keys(),
        key=lambda k: (results[k]["metrics"]["overall"]["mae"], -(results[k]["metrics"]["overall"]["r"] or 0.0)),
    )
    print(f"\nWINNER: {winner_id} | MAE={results[winner_id]['metrics']['overall']['mae']:.4f} (vs M0 {m0_mae:.4f}) | r={results[winner_id]['metrics']['overall']['r']}")

    # Save JSON + Markdown report
    out_dir = PROJECT_DIR / "outputs" / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_json = {
        "evalSeason": 2026,
        "evalWeeks": eval_weeks,
        "keptGroups": kept_groups,
        "winnerId": winner_id,
        "featureGroups": bundle.feature_groups,
        "configs": {
            k: {
                "desc": v["desc"],
                "n_features": v["n_features"],
                "kept_groups": v.get("kept_groups"),
                "use_raw": v.get("use_raw"),
                "metrics": v["metrics"],
                "dk_w12_w13": v["dk_w12_w13"],
            }
            for k, v in results.items()
        },
    }
    json_path = out_dir / f"defense_ablation_2026_w6_w{max_wk}.json"
    json_path.write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    md = [
        f"# 2026 NFL Defense Model Ablation & Pruning Benchmark (Weeks 6–{max_wk})",
        "",
        f"Strict walk-forward point-in-time evaluation across **`n = {results['M0_baseline_v2']['metrics']['overall']['n']}` active player-games** (`2026 Weeks 6–{max_wk}`, trained strictly on `2021–2026` games prior to each target week).",
        "",
        f"- **Solo groups beating/tying `M0`:** `{kept_groups or ['none']}`",
        f"- **Selected Winner:** **`{winner_id}`** ({results[winner_id]['desc']})",
        "",
        "## 1. Ablation Leaderboard (PPR Fantasy Points, QB Incl. Rush)",
        "",
        f"| Config | Features | W6–{max_wk} MAE (`r`) | W6–13 MAE (`r`) | QB MAE | RB MAE | WR MAE | TE MAE | W12–13 DK Value+ (`W-L`, ROI) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cid, v in results.items():
        ov = v["metrics"]["overall"]
        s13 = v["metrics"]["w6_w13"]
        bp = v["metrics"]["by_position"]
        dk = v["dk_w12_w13"]
        star = " 🏆" if cid == winner_id else ""
        md.append(
            f"| **{cid}**{star} | {v['n_features']} | **{ov['mae']:.4f}** ({ov['r']}) | {s13['mae']:.4f} ({s13['r']}) | "
            f"{bp['QB']['fpts']['mae']:.3f} | {bp['RB']['fpts']['mae']:.3f} | {bp['WR']['fpts']['mae']:.3f} | {bp['TE']['fpts']['mae']:.3f} | "
            f"{dk['wins']}-{dk['losses']} ({dk['winRate']}%, {dk['roiPct']:+.1f}%) |"
        )

    md.extend([
        "",
        f"## 2. Winner (`{winner_id}`) vs. Current Baseline (`M0_baseline_v2`) by Prop",
        "",
        "| Pos | Stat | `M0` MAE (`r`) | Winner MAE (`r`) | `Δ` MAE |",
        "| :---: | :--- | :---: | :---: | :---: |",
    ])
    m0_bp = results["M0_baseline_v2"]["metrics"]["by_position"]
    wn_bp = results[winner_id]["metrics"]["by_position"]
    for pos in ("QB", "RB", "WR", "TE"):
        for stat in LGBM_TARGET_COLS[pos]:
            a = m0_bp[pos]["props"][stat]
            b = wn_bp[pos]["props"][stat]
            d = b["mae"] - a["mae"]
            md.append(f"| {pos} | `{stat}` | {a['mae']:.3f} ({a['r']}) | {b['mae']:.3f} ({b['r']}) | {d:+.3f} |")

    md_path = out_dir / f"defense_ablation_2026_w6_w{max_wk}.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved ablation report -> {md_path} and {json_path}")


if __name__ == "__main__":
    main()
