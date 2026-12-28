# 2026 NFL Week 14 Backtest: LightGBM (v2) vs. LSTM vs. SimpleRNN vs. V1 Avg

Automated weekly backtest across **15 completed games** and **375 v1 players** (`Shared Active & Played: n = 278`).

## 1. Executive Summary (PPR Fantasy Points, QB Passing-Only for v1 Parity)

| Cohort | `n` | Actual Mean | LightGBM MAE / RMSE (`r`) | V1 Avg MAE / RMSE (`r`) | LSTM MAE (`r`) | RNN MAE (`r`) | H2H (LGBM – V1 Avg) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Active & Played** | **278** | 8.24 | **4.38** / 6.01 (0.6676) | 4.60 / 6.79 (0.5806) | 4.74 (0.5526) | 4.64 (0.5847) | 135 – 143 – 0 |
| **Full V1/LGBM Cohort** | 373 | 6.15 | **3.54** / 5.32 (0.7344) | 4.04 / 6.32 (0.6107) | 4.15 (0.5867) | 4.06 (0.614) | 178 – 165 – 30 |

## 2. Positional & Individual Prop Backtest (`Active & Played`)

| Pos | Prop / Stat | `n` | Act Avg | LGBM Avg | LGBM MAE | LGBM `r` | V1 Avg MAE | LSTM MAE | RNN MAE | H2H (LG–V1) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **QB** | **PPR Points (Pass)** | 25 | 14.55 | 13.54 | **6.26** | 0.4141 | 8.13 | 9.32 | 7.76 | 17–8 |
| QB | Completions | 25 | 20.72 | 20.27 | 4.88 | 0.3507 | 5.16 | 6.27 | 4.95 | 14–11 |
| QB | Pass Attempts | 25 | 31.16 | 31.22 | 6.01 | 0.5673 | 6.00 | 7.53 | 6.03 | 12–13 |
| QB | Passing Yards | 25 | 227.84 | 228.60 | 44.44 | 0.5577 | 68.87 | 82.81 | 65.17 | 17–8 |
| QB | Passing TDs | 25 | 1.72 | 1.43 | 1.07 | 0.2512 | 1.41 | 1.60 | 1.36 | 19–6 |
| QB | Interceptions | 25 | 0.72 | 0.67 | 0.63 | 0.1906 | 0.78 | 0.77 | 0.84 | 15–10 |
| QB | Rushing Yards (QB) | 25 | 16.28 | 14.21 | 13.20 | 0.7366 | — | — | — | LGBM only |
| QB | Rushing TDs (QB) | 25 | 0.20 | 0.15 | 0.29 | 0.109 | — | — | — | LGBM only |
| **RB** | **PPR Fantasy Points** | 72 | 8.01 | 8.28 | **4.20** | 0.7072 | 4.26 | 4.34 | 4.24 | 34–38 |
| RB | Carries | 72 | 8.28 | 8.24 | 3.06 | 0.8094 | 3.57 | 3.80 | 3.38 | 42–30 |
| RB | Rushing Yards | 72 | 35.14 | 35.49 | 18.39 | 0.7054 | 21.31 | 21.65 | 21.36 | 34–38 |
| RB | Rushing TDs | 72 | 0.26 | 0.27 | 0.36 | 0.3744 | 0.35 | 0.36 | 0.34 | 25–46 |
| RB | Receptions | 72 | 1.47 | 1.56 | 0.97 | 0.5954 | 1.08 | 1.10 | 1.09 | 34–38 |
| RB | Receiving Yards | 72 | 10.25 | 11.60 | 7.71 | 0.5854 | 10.18 | 10.50 | 9.99 | 34–38 |
| RB | Receiving TDs | 72 | 0.07 | 0.06 | 0.12 | 0.2021 | 0.14 | 0.13 | 0.14 | 22–49 |
| **WR** | **PPR Fantasy Points** | 115 | 8.36 | 7.26 | **4.69** | 0.672 | 4.72 | 4.62 | 4.89 | 52–63 |
| WR | Targets | 115 | 4.57 | 4.16 | 1.88 | 0.7606 | 2.00 | 2.01 | 2.03 | 65–50 |
| WR | Receptions | 115 | 2.94 | 2.56 | 1.46 | 0.6768 | 1.39 | 1.38 | 1.46 | 53–61 |
| WR | Receiving Yards | 115 | 38.02 | 34.63 | 22.55 | 0.6292 | 23.22 | 23.20 | 23.75 | 57–58 |
| WR | Receiving TDs | 115 | 0.27 | 0.21 | 0.33 | 0.5297 | 0.32 | 0.31 | 0.33 | 40–74 |
| **TE** | **PPR Fantasy Points** | 66 | 5.91 | 5.48 | **3.33** | 0.5575 | 3.45 | 3.63 | 3.45 | 32–34 |
| TE | Targets | 66 | 3.48 | 3.14 | 1.54 | 0.7235 | 1.69 | 1.75 | 1.66 | 38–28 |
| TE | Receptions | 66 | 2.39 | 2.22 | 1.16 | 0.6359 | 1.30 | 1.35 | 1.28 | 38–28 |
| TE | Receiving Yards | 66 | 25.18 | 22.99 | 14.12 | 0.5693 | 14.46 | 15.41 | 14.26 | 30–36 |
| TE | Receiving TDs | 66 | 0.17 | 0.16 | 0.27 | 0.2303 | 0.24 | 0.24 | 0.24 | 24–42 |

## 3. Injury & Roster Availability Audit

- **Zeroed Players (`0.00x`, `n = 30`):** `29 / 30` logged zero stats (`1` false zeros).
- **Scaled Players (`0 < av < 1`, `n = 38`):** LSTM MAE `7.39 -> 5.59`, SimpleRNN MAE `6.75 -> 5.22`.
- **Veteran Rest Days (`Active (Rest)` `1.00x`, `n = 4`):** `4 / 4` played, averaging `14.32` actual FPTS.

## 4. Game-by-Game Accuracy

| Matchup | Final Score | Active Played | LSTM FPTS MAE | RNN FPTS MAE | Avg FPTS MAE | Top Actual Performer |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `TB @ BAL` | TB 33 – BAL 32 | 19 | 8.11 | 8.30 | 8.20 | Baker Mayfield (TB QB: 28.2 act vs 6.1 L / 10.4 R) |
| `NO @ CAR` | NO 35 – CAR 52 | 19 | 6.27 | 6.16 | 6.21 | Chuba Hubbard (CAR RB: 39.5 act vs 35.3 L / 33.6 R) |
| `ATL @ CLE` | ATL 13 – CLE 27 | 18 | 5.72 | 4.85 | 5.24 | Drake London (ATL WR: 26.6 act vs 13.9 L / 11.1 R) |
| `TEN @ DET` | TEN 24 – DET 31 | 17 | 3.96 | 3.88 | 3.66 | Jameson Williams (DET WR: 25.2 act vs 17.2 L / 14.1 R) |
| `CHI @ MIA` | CHI 29 – MIA 23 | 14 | 5.59 | 5.83 | 5.71 | Kyle Monangai (CHI RB: 16.2 act vs 7.1 L / 6.5 R) |
| `DEN @ NYJ` | DEN 24 – NYJ 22 | 24 | 3.32 | 2.66 | 2.97 | Pat Bryant (DEN WR: 17.9 act vs 8.5 L / 13.5 R) |
| `IND @ PHI` | IND 27 – PHI 0 | 14 | 4.23 | 4.90 | 4.51 | Jonathan Taylor (IND RB: 23.5 act vs 15.0 L / 16.7 R) |
| `HOU @ WAS` | HOU 19 – WAS 22 | 18 | 3.51 | 3.42 | 3.21 | Xavier Hutchinson (HOU WR: 16.7 act vs 9.9 L / 8.0 R) |
| `KC @ CIN` | KC 20 – CIN 30 | 21 | 6.64 | 4.89 | 5.49 | Travis Kelce (KC TE: 23.0 act vs 11.2 L / 11.1 R) |
| `LAC @ LV` | LAC 41 – LV 18 | 20 | 4.22 | 4.49 | 4.32 | Quentin Johnston (LAC WR: 24.6 act vs 4.5 L / 4.5 R) |
| `NYG @ SEA` | NYG 10 – SEA 38 | 18 | 4.65 | 4.56 | 4.54 | Jaxon Smith-Njigba (SEA WR: 42.1 act vs 19.3 L / 18.4 R) |
| `LA @ SF` | LA 12 – SF 27 | 18 | 4.11 | 3.46 | 3.78 | Brock Purdy (SF QB: 16.7 act vs 11.3 L / 10.6 R) |
| `MIN @ NE` | MIN 10 – NE 9 | 20 | 3.82 | 4.04 | 3.84 | Justin Jefferson (MIN WR: 15.3 act vs 21.1 L / 20.9 R) |
| `PIT @ JAX` | PIT 9 – JAX 27 | 21 | 3.64 | 4.67 | 4.09 | Jakobi Meyers (JAX WR: 23.8 act vs 13.0 L / 10.2 R) |
| `BUF @ GB` | BUF 40 – GB 37 | 19 | 3.24 | 3.78 | 3.48 | James Cook III (BUF RB: 26.7 act vs 24.2 L / 21.3 R) |

## 5. DraftKings / Vegas Prop Betting Backtest (`-110` Standard Juice)

| Tier | Graded | `W–L–P` | Win % | Profit (Units) | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Value+ (Recommended) | 446 | 241-205-0 | 54.0% | +14.09u | +3.2% |
| Strong Plays | 275 | 141-134-0 | 51.3% | -5.82u | -2.1% |
| Lean+ | 535 | 292-243-0 | 54.6% | +22.45u | +4.2% |
| LGBM+V1 Agree Value+ | 258 | 138-120-0 | 53.5% | +5.45u | +2.1% |
| All Props | 702 | 384-318-0 | 54.7% | +31.09u | +4.4% |
