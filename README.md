# NFL Player Prop Predictor

Point-in-time NFL player stat projections (**QB**, **RB**, **WR**, **TE**) powered by per-player **LSTM** and **SimpleRNN** sequence models (`Keras` / `TensorFlow`), live **nflverse** data via [`nflreadpy`](https://github.com/nflverse/nflreadpy), opponent defensive allowance multipliers, and weekly roster/injury availability scaling.

- **Live Week-by-Week Dashboard (GitHub Pages):** [https://easwerr1.github.io/NFL-Player-Prop-Predictor/](https://easwerr1.github.io/NFL-Player-Prop-Predictor/)

---

## Features

- **Dual Neural Architectures (`FinalProject.ipynb`):** Trains per-player **LSTM** and **SimpleRNN** models strictly on prior regular-season weeks (`week <= N - 1`, `time_steps = 4`) to prevent data leakage.
- **Opponent Defensive Adjustments:** Computes per-team defensive yards/stats allowed relative to league average through Week `N - 1` via `nflreadpy.load_team_stats`.
- **Live Injury & Roster Availability Scaling:** Pulls weekly rosters (`load_rosters_weekly`) and injury/practice reports (`load_injuries`) for Week `N`:
  - `IR / Reserve` (`RES`), `Inactive` (`INA`), `Practice Squad` (`DEV`), and `Out` &rarr; `0.00x`
  - `Doubtful` &rarr; `0.25x` | `DNP (Practice)` &rarr; `0.60x` | `Questionable (DNP)` &rarr; `0.65x` | `Questionable` &rarr; `0.85x` | `Limited` &rarr; `0.88x`
  - `Active` &amp; veteran `Active (Rest)` (`"Not injury related - resting player"`) &rarr; `1.00x`
- **Week-by-Week Static Dashboard (`docs/`):** Interactive GitHub Pages web app featuring Light/Dark mode, side-by-side **LSTM vs. SimpleRNN** comparisons, **Actual vs. Predicted** backtest metrics across PPR fantasy points and **every individual stat/prop** once games finish, injury/availability badges, sortable tables, player modal breakdowns, and CSV export.

---

## Repository Layout

```text
nfl-stats-predictor/
├── FinalProject.ipynb         # Core model definitions, feature prep, defense & injury pipeline
├── run_week_predictions.py    # CLI runner to generate full-slate LSTM or SimpleRNN CSVs
├── weekly_rollover.py         # Post-week backtest generator, next-week runner & site rebuilder
├── update_injuries.py         # Incremental daily injury/roster diff & prediction updater
├── build_site.py              # Builds docs/data/week_<W>_<Y>.json + manifest.json from outputs/
├── requirements.txt           # Python dependencies
├── .github/workflows/         # Scheduled GitHub Actions (weekly rollover & daily injury sync)
├── outputs/
│   ├── week_12_2026/          # Week 12 LSTM, SimpleRNN (rnn/), and backtest CSV/MD outputs
│   ├── week_13_2026/          # Week 13 LSTM, SimpleRNN (rnn/), and backtest CSV/MD outputs
│   └── week_14_2026/          # Week 14 LSTM and SimpleRNN (rnn/) prediction CSVs
└── docs/                      # GitHub Pages static website (Deploy from branch: main / docs)
    ├── .nojekyll
    ├── index.html
    └── data/
        ├── manifest.json
        ├── week_12_2026.json
        ├── week_13_2026.json
        └── week_14_2026.json
```

---

## Quickstart Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To test the site locally:

```bash
python3 -m http.server --directory docs 8000
# Open http://localhost:8000
```

---

## Adding a New Week (e.g., 2026 Week 15)

`build_site.py` automatically discovers every `outputs/week_<week>_<season>/` folder containing both `all_predictions.csv` (LSTM) and `rnn/all_predictions.csv` (SimpleRNN), sorts weeks newest-first, attaches final scores/actuals for completed weeks, and updates `docs/data/manifest.json`.

1. **Run LSTM predictions for the target week:**
   ```bash
   python run_week_predictions.py --season 2026 --week 15 --model-type lstm
   ```
2. **Run SimpleRNN predictions for the target week:**
   ```bash
   python run_week_predictions.py --season 2026 --week 15 --model-type rnn --output-dir outputs/week_15_2026/rnn
   ```
3. **Rebuild the website JSON data and manifest:**
   ```bash
   python build_site.py
   ```
   *(Tip: You can also re-run `python build_site.py` after games finish on Monday/Tuesday to refresh final scores and "Actual vs Pred" backtest accuracy for an existing week.)*
4. **Commit and push to update the GitHub Pages site:**
   ```bash
   git add outputs/week_15_2026 docs
   git commit -m "Add 2026 Week 15 predictions"
   git push
   ```

---

## Automated Workflows (GitHub Actions)

Two scheduled **GitHub Actions** workflows keep predictions, backtests, and the GitHub Pages site up to date automatically (using `GITHUB_TOKEN`, shared `nfl-data-update` concurrency lock, and auto-commits on changes):

1. **Weekly Rollover & Backtest (`weekly-rollover.yml`) — Tuesdays at 9:00 AM EST (`0 14 * * 2` UTC):**
   - Runs `python weekly_rollover.py`: checks whether every game in the latest predicted week has finalized scores and `nflreadpy` player stats.
   - Generates the full positional + individual prop backtest CSV (`week_<W>_comparison.csv`) and markdown report (`week_<W>_<Y>_backtest_comparison.md`).
   - Runs LSTM and SimpleRNN predictions for the next scheduled NFL week (`week + 1`) and rebuilds `docs/data/` via `build_site.py`.
2. **Daily NFL Injury Sync (`daily-injury-sync.yml`) — Daily at 5:30 PM EST (`30 22 * * *` UTC):**
   - Runs `python update_injuries.py`: compares live `nflreadpy` weekly roster and practice/injury statuses against current CSVs strictly for **unplayed games** (never overwriting already-finalized Thursday/Sunday games).
   - Zeroes out newly ruled-out/IR players, rescales active status changes (`Limited`/`DNP`/`Questionable`), or re-predicts newly activated players (e.g., IR activations), logs changes to `injury_updates_log.json`, and refreshes `docs/data/`.

Both workflows also support **`workflow_dispatch`** so you can trigger them manually anytime from the **Actions** tab on GitHub.

---

## Enabling GitHub Pages (One-Time Setup)

1. Open **Settings &rarr; Pages** on your GitHub repository.
2. Under **Build and deployment**, set **Source** to **Deploy from a branch**.
3. Select branch **`main`** and folder **`/docs`**, then click **Save**.
4. Your dashboard will be live at **`https://easwerr1.github.io/NFL-Player-Prop-Predictor/`** and will automatically redeploy whenever you push updates to `docs/`.
