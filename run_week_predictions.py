"""Run NFL player stat predictions for an entire week using FinalProject.ipynb functions."""

import argparse
import ast
import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd


def load_notebook_namespace(notebook_path: Path) -> dict:
    """Execute imports, constants, and function/class definitions from FinalProject.ipynb."""
    with notebook_path.open("r", encoding="utf-8") as f:
        nb = json.load(f)

    ns = {}
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if not src.strip():
            continue

        tree = ast.parse(src)
        keep_nodes = []
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                keep_nodes.append(node)
            elif isinstance(node, ast.Assign):
                # Keep top-level configuration constants (nfl_teams, TEAM_ALIASES, POSITIONAL_FEATURES, etc.)
                target_names = [t.id for t in node.targets if isinstance(t, ast.Name)]
                if any(
                    name in {
                        "REQUIRED_PACKAGES",
                        "nfl_teams",
                        "TEAM_ALIASES",
                        "TEAM_NAME_TO_ABBR",
                        "POSITIONAL_FEATURES",
                        "DEFENSE_STAT_COLUMNS",
                        "AVAILABILITY_MULTIPLIERS",
                        "ROSTER_NON_ACTIVE_LABELS",
                    }
                    for name in target_names
                ):
                    keep_nodes.append(node)

        if keep_nodes:
            mod = ast.Module(body=keep_nodes, type_ignores=[])
            exec(compile(mod, filename=str(notebook_path), mode="exec"), ns)
    return ns


def main():
    parser = argparse.ArgumentParser(description="Run full-slate NFL weekly stat predictions.")
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--week", type=int, default=13)
    parser.add_argument("--model-type", default="lstm", choices=["lstm", "rnn"])
    parser.add_argument("--no-defense-adjustment", action="store_true")
    parser.add_argument("--no-injury-adjustment", action="store_true")
    parser.add_argument("--no-clip-negative", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    notebook_path = project_dir / "FinalProject.ipynb"
    output_dir = args.output_dir or (project_dir / "outputs" / f"week_{args.week}_{args.season}")
    output_dir.mkdir(parents=True, exist_ok=True)

    ns = load_notebook_namespace(notebook_path)
    keras.utils.set_random_seed(args.seed)

    use_defense = not args.no_defense_adjustment
    use_injury = not args.no_injury_adjustment
    clip_negative = not args.no_clip_negative

    print(
        f"Running {args.season} Week {args.week} full slate | model={args.model_type} | "
        f"defense_adj={use_defense} | injury_adj={use_injury} | clip_negative={clip_negative}"
    )

    games_df = ns["get_nfl_games"](args.season, args.week)
    print(f"Scheduled games found: {len(games_df)}")

    all_predictions = ns["process_nfl_games_predictions"](
        season=args.season,
        week=args.week,
        use_defense_adjustment=use_defense,
        model_type=args.model_type,
        max_games=None,
        clip_negative=clip_negative,
        use_injury_adjustment=use_injury,
    )

    if all_predictions.empty:
        raise RuntimeError(f"No predictions generated for {args.season} Week {args.week}.")

    all_numeric_cols = [
        c for c in all_predictions.columns
        if pd.api.types.is_numeric_dtype(all_predictions[c]) and c != "is_home"
    ]
    all_predictions_rounded = all_predictions.copy()
    for col in all_numeric_cols:
        all_predictions_rounded[col] = all_predictions_rounded[col].round(2)
    all_predictions_rounded.to_csv(output_dir / "all_predictions.csv", index=False)

    position_dfs = ns["separate_by_position_and_clean"](all_predictions)
    sort_col_map = {
        "QB": "passing_yards",
        "RB": "rushing_yards",
        "WR": "receiving_yards",
        "TE": "receiving_yards",
    }

    summary_rows = []
    for pos in ["QB", "RB", "WR", "TE"]:
        pos_df = position_dfs.get(pos, pd.DataFrame()).copy()
        if pos_df.empty:
            continue
        sort_col = sort_col_map.get(pos)
        if sort_col and sort_col in pos_df.columns:
            pos_df = pos_df.sort_values(sort_col, ascending=False).reset_index(drop=True)

        stat_cols = [c for c in ns["POSITIONAL_FEATURES"][pos] if c in pos_df.columns]
        for col in stat_cols:
            pos_df[col] = pos_df[col].round(2)

        min_val = float(pos_df[stat_cols].min().min())
        nan_count = int(pos_df[stat_cols].isna().sum().sum())
        out_file = output_dir / f"{pos.lower()}_predictions.csv"
        pos_df.to_csv(out_file, index=False)
        summary_rows.append((pos, len(pos_df), min_val, nan_count, out_file))

    games_covered = all_predictions["game_id"].nunique()
    print("\n=== VERIFICATION SUMMARY ===")
    print(f"Games covered: {games_covered} / {len(games_df)}")
    print(f"Total players predicted: {len(all_predictions)}")
    if "Injury_Status" in all_predictions.columns:
        print("Injury/Roster Status breakdown:", all_predictions["Injury_Status"].value_counts().to_dict())
    if "Availability_Mult" in all_predictions.columns:
        av = all_predictions["Availability_Mult"]
        assert (av >= 0.0).all() and (av <= 1.0).all(), "Availability_Mult out of [0, 1]"
    for pos, count, min_val, nan_count, out_file in summary_rows:
        print(f"  {pos}: {count} players | min_stat={min_val:.4f} | NaNs={nan_count} | saved={out_file}")


if __name__ == "__main__":
    main()
