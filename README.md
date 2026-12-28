# NFL Player Prop Predictor

Point-in-time NFL player stat projections (**QB**, **RB**, **WR**, **TE**) powered by a multi-season **Global LightGBM (v2)** default primary model (`lgbm_model.py` + `FinalProject.ipynb`, trained across 2021–2026) alongside per-player **LSTM** and **SimpleRNN** sequence models (`Keras` / `TensorFlow`), live **nflverse** data via [`nflreadpy`](https://github.com/nflverse/nflreadpy), live **DraftKings / Vegas** game &amp; player prop lines (`vegas_lines.py`), calibrated Over/Under bet recommendations, and weekly roster/injury availability scaling.

- **Live Week-by-Week Dashboard (GitHub Pages):** [https://easwerr1.github.io/NFL-Player-Prop-Predictor/](https://easwerr1.github.io/NFL-Player-Prop-Predictor/)

---

## Features

- **Global LightGBM (v2, Default Model):** Integrated into both `lgbm_model.py` and `FinalProject.ipynb` (`process_nfl_games_predictions(..., model_type="lgbm")` + `run_lgbm_week_predictions`). Trains across **2021–2026** strictly prior to the target week using rolling/EWMA usage, Vegas implied totals/spreads &amp; weather, vacated offensive workload, **non-linear defense features** (`defense_model.py`: PFR pass-rush/coverage rates + missing Secondary/Front-7 defensive snaps), and **QB rushing props**.
- **Leak-Free Defense Model Ablation (`benchmark_defense.py`, `2026 Weeks 6–16`, `n = 3,543`):** Adding PFR defensive pass-rush/coverage + defensive unit injuries (`L3_pfr_def_inj`, 189 feats) beat the baseline (`M0`, `4.3018` MAE, `r = 0.6771`) with **`4.2835` MAE** (`r = 0.6790`), improving all 4 positions (`QB 5.916`, `RB 4.262`, `WR 4.344`, `TE 3.430`). The dashboard shows exact counterfactual **`pred(actual defense) − pred(league-avg defense)` Matchup Impact** in PPR points and yards.
- **Dual Neural Architectures (`FinalProject.ipynb`):** Retains per-player **LSTM** and **SimpleRNN** sequence models (`week <= N - 1`, `time_steps = 4`) for side-by-side comparison.
- **Vegas / DraftKings Game &amp; Player Prop Lines (`vegas_lines.py`):**
  - Displays live **Spread**, **Over/Under Total** (with opening-line movement), **Moneyline**, and **Implied Team Scores** on every matchup card.
  - Scores DraftKings offensive player props (`Passing Yards/TDs/INTs/Cmp/Att`, `Rushing Yards/Carries`, `Receiving Yards/Receptions`, `Rush + Rec Yards`) against calibrated out-of-sample benchmark RMSEs (`sigma`) with injury guardrails (`Availability_Mult >= 0.85`), ranking **Strong Plays** (`>=62%` win prob), **Value Plays** (`>=57%`), and **Leans** (`>=54%`) in the dedicated **Best Bets (Vegas)** tab plus an interactive **Manual Sportsbook Line Calculator**.
  - **Graded DraftKings `Value+` Backtest (`2026 Weeks 12–13`, `-110` juice):** **Week 12: `255–215–0` (`54.3%`, `+3.6% ROI`)** | **Week 13: `222–188–0` (`54.1%`, `+3.4% ROI`)**.
- **Leak-Free 8-Week Benchmark (`benchmark_models.py`):**
  - **2026 Weeks 6–13 (`n = 2,421`):** Global LightGBM improved PPR Fantasy Points MAE from **`4.52`** (`r = 0.6278`, Rolling Baseline) to **`4.40`** (`r = 0.6622`), winning all 8 weeks and all 4 positions.
  - **2026 Weeks 12–13 4-Model Shared Cohort (`n = 535`, passing-only QB for parity):** **LightGBM `4.38` MAE (`r = 0.6554`)** vs. Rolling Baseline `4.54` (`r = 0.6202`), V1 Consensus Avg `4.80` (`r = 0.5375`), LSTM `4.84` (`r = 0.5242`), and SimpleRNN `4.85` (`r = 0.5371`), plus `101` extra returning/`<=4`-game players covered (`4.08` MAE).
- **Live Injury & Roster Availability Scaling:** Pulls weekly rosters (`load_rosters_weekly`) and injury/practice reports (`load_injuries`) for Week `N`:
  - `IR / Reserve` (`RES`), `Inactive` (`INA`), `Practice Squad` (`DEV`), and `Out` &rarr; `0.00x`
  - `Doubtful` &rarr; `0.25x` | `DNP (Practice)` &rarr; `0.60x` | `Questionable (DNP)` &rarr; `0.65x` | `Questionable` &rarr; `0.85x` | `Limited` &rarr; `0.88x`
  - `Active` &amp; veteran `Active (Rest)` (`"Not injury related - resting player"`) &rarr; `1.00x`
- **Week-by-Week Static Dashboard (`docs/`):** Interactive GitHub Pages web app featuring Light/Dark mode, **Compare (All)** &amp; dedicated **LightGBM (v2) / V1 Consensus / LSTM / RNN / Actual vs Pred** views, QB rushing props, multi-model backtest accuracy across PPR points and individual props, injury/availability badges, sortable tables, player modal breakdowns, and CSV export.

---

## Repository Layout

```text
nfl-stats-predictor/
├── FinalProject.ipynb         # Main notebook (LightGBM v2 default + LSTM/SimpleRNN + Vegas bet helpers)
├── defense_model.py           # Leak-free defense features (PFR, defensive injuries, Ridge SoS & PBP context)
├── lgbm_model.py              # v2 Global LightGBM (2021-2026) + counterfactual Matchup Impact predictor
├── benchmark_defense.py       # 11-week (2026 W6-W16) leak-free defense ablation & pruning benchmark
├── vegas_lines.py             # Live DraftKings/Vegas game & player prop fetcher + EV bet scorer
├── benchmark_models.py        # Strict point-in-time W6-W13 & 4-model W12-W13 benchmark runner
├── run_week_predictions.py    # CLI runner to generate full-slate LSTM or SimpleRNN CSVs
├── weekly_rollover.py         # Post-week backtest generator, next-week runner, Vegas sync & rebuilder
├── update_injuries.py         # Incremental daily injury/roster + Vegas line sync (v1 + v2)
├── build_site.py              # Builds docs/data/week_<W>_<Y>.json + manifest.json from outputs/
├── requirements.txt           # Python dependencies (including lightgbm>=4.0.0)
├── .github/workflows/         # Scheduled GitHub Actions (weekly rollover & daily + Sun 11:45 AM ET sync)
├── outputs/
│   ├── benchmarks/            # 8-week Rolling Baseline vs LightGBM vs LSTM vs RNN benchmark reports
│   ├── week_12_2026/          # Week 12 LSTM, SimpleRNN (rnn/), LightGBM (lgbm/), and backtests
│   ├── week_13_2026/          # Week 13 LSTM, SimpleRNN (rnn/), LightGBM (lgbm/), and backtests
│   └── week_14_2026/          # Week 14 LSTM, SimpleRNN (rnn/), and LightGBM (lgbm/) prediction CSVs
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
3. **Run Global LightGBM (v2) predictions:**
   ```bash
   python lgbm_model.py --season 2026 --week 15
   ```
4. **Rebuild the website JSON data and manifest:**
   ```bash
   python build_site.py
   ```
   *(Tip: You can also re-run `python build_site.py` after games finish on Monday/Tuesday to refresh final scores and "Actual vs Pred" backtest accuracy for an existing week.)*
5. **Commit and push to update the GitHub Pages site:**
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
   - Runs LSTM, SimpleRNN, and Global LightGBM (`lgbm_model.py`) predictions for the next scheduled NFL week (`week + 1`) and rebuilds `docs/data/` via `build_site.py`.
2. **Daily NFL Injury Sync (`daily-injury-sync.yml`) — Daily at 5:30 PM EST (`30 22 * * *` UTC) + Sunday 11:45 AM EST (`45 16 * * 0` UTC):**
   - Runs `python update_injuries.py`: compares live `nflreadpy` weekly roster and practice/injury statuses against current CSVs strictly for **unplayed games** (never overwriting already-finalized Thursday/Sunday games).
   - Zeroes out newly ruled-out/IR players, rescales active status changes (`Limited`/`DNP`/`Questionable`), re-predicts newly activated players (e.g., IR activations), recomputes Global LightGBM predictions &amp; vacated teammate workload, logs changes to `injury_updates_log.json`, and refreshes `docs/data/`.

Both workflows also support **`workflow_dispatch`** so you can trigger them manually anytime from the **Actions** tab on GitHub.

---

## Enabling GitHub Pages (One-Time Setup)

1. Open **Settings &rarr; Pages** on your GitHub repository.
2. Under **Build and deployment**, set **Source** to **Deploy from a branch**.
3. Select branch **`main`** and folder **`/docs`**, then click **Save**.
4. Your dashboard will be live at **`https://easwerr1.github.io/NFL-Player-Prop-Predictor/`** and will automatically redeploy whenever you push updates to `docs/`.
