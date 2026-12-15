# 2026 NFL Week 14 Backtest: LightGBM (v2) vs. LSTM vs. SimpleRNN vs. V1 Avg

Automated weekly backtest across **15 completed games** and **375 v1 players** (`Shared Active & Played: n = 279`).

## 1. Executive Summary (PPR Fantasy Points, QB Passing-Only for v1 Parity)

| Cohort | `n` | Actual Mean | LightGBM MAE / RMSE (`r`) | V1 Avg MAE / RMSE (`r`) | LSTM MAE (`r`) | RNN MAE (`r`) | H2H (LGBM – V1 Avg) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Active & Played** | **279** | 8.22 | **4.31** / 5.91 (0.682) | 4.63 / 6.82 (0.5755) | 4.76 (0.548) | 4.65 (0.5785) | 143 – 136 – 0 |
| **Full V1/LGBM Cohort** | 373 | 6.15 | **3.58** / 5.27 (0.7415) | 3.70 / 6.01 (0.653) | 3.79 (0.6291) | 3.72 (0.6546) | 150 – 167 – 56 |

## 2. Positional & Individual Prop Backtest (`Active & Played`)

| Pos | Prop / Stat | `n` | Act Avg | LGBM Avg | LGBM MAE | LGBM `r` | V1 Avg MAE | LSTM MAE | RNN MAE | H2H (LG–V1) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **QB** | **PPR Points (Pass)** | 25 | 14.55 | 13.47 | **6.14** | 0.4304 | 8.25 | 9.47 | 7.78 | 18–7 |
| QB | Completions | 25 | 20.72 | 20.79 | 4.70 | 0.4282 | 5.36 | 6.51 | 4.92 | 15–10 |
| QB | Pass Attempts | 25 | 31.16 | 31.69 | 5.76 | 0.5155 | 6.22 | 7.88 | 5.98 | 15–10 |
| QB | Passing Yards | 25 | 227.84 | 227.51 | 47.56 | 0.4692 | 70.26 | 85.59 | 64.85 | 18–7 |
| QB | Passing TDs | 25 | 1.72 | 1.43 | 1.03 | 0.3548 | 1.42 | 1.61 | 1.36 | 19–6 |
| QB | Interceptions | 25 | 0.72 | 0.66 | 0.64 | 0.1121 | 0.78 | 0.78 | 0.84 | 15–10 |
| QB | Rushing Yards (QB) | 25 | 16.28 | 14.37 | 13.21 | 0.6853 | — | — | — | LGBM only |
| QB | Rushing TDs (QB) | 25 | 0.20 | 0.15 | 0.27 | 0.2111 | — | — | — | LGBM only |
| **RB** | **PPR Fantasy Points** | 73 | 7.93 | 8.22 | **4.12** | 0.7225 | 4.31 | 4.37 | 4.30 | 36–37 |
| RB | Carries | 73 | 8.22 | 8.15 | 3.09 | 0.8034 | 3.61 | 3.86 | 3.40 | 42–31 |
| RB | Rushing Yards | 73 | 34.73 | 34.92 | 18.41 | 0.7061 | 20.94 | 21.34 | 21.01 | 36–37 |
| RB | Rushing TDs | 73 | 0.26 | 0.27 | 0.35 | 0.4319 | 0.35 | 0.36 | 0.35 | 26–46 |
| RB | Receptions | 73 | 1.47 | 1.57 | 0.98 | 0.6127 | 1.09 | 1.10 | 1.10 | 28–45 |
| RB | Receiving Yards | 73 | 10.21 | 11.57 | 7.60 | 0.5471 | 9.98 | 10.40 | 9.83 | 34–39 |
| RB | Receiving TDs | 73 | 0.07 | 0.06 | 0.12 | 0.0486 | 0.14 | 0.13 | 0.14 | 22–50 |
| **WR** | **PPR Fantasy Points** | 115 | 8.36 | 7.30 | **4.65** | 0.6841 | 4.79 | 4.70 | 4.95 | 57–58 |
| WR | Targets | 115 | 4.57 | 4.17 | 1.88 | 0.7635 | 2.03 | 2.04 | 2.06 | 60–55 |
| WR | Receptions | 115 | 2.94 | 2.59 | 1.46 | 0.6839 | 1.41 | 1.40 | 1.48 | 57–58 |
| WR | Receiving Yards | 115 | 38.02 | 34.29 | 21.96 | 0.6566 | 23.59 | 23.59 | 24.10 | 64–51 |
| WR | Receiving TDs | 115 | 0.27 | 0.21 | 0.34 | 0.4634 | 0.32 | 0.31 | 0.33 | 40–75 |
| **TE** | **PPR Fantasy Points** | 66 | 5.91 | 5.57 | **3.24** | 0.5759 | 3.33 | 3.51 | 3.32 | 32–34 |
| TE | Targets | 66 | 3.48 | 3.16 | 1.51 | 0.7301 | 1.68 | 1.74 | 1.64 | 40–25 |
| TE | Receptions | 66 | 2.39 | 2.23 | 1.10 | 0.6732 | 1.26 | 1.31 | 1.24 | 44–21 |
| TE | Receiving Yards | 66 | 25.18 | 23.55 | 13.64 | 0.6038 | 14.79 | 15.60 | 14.79 | 30–36 |
| TE | Receiving TDs | 66 | 0.17 | 0.16 | 0.27 | 0.2476 | 0.23 | 0.24 | 0.23 | 21–45 |

## 3. Injury & Roster Availability Audit

- **Zeroed Players (`0.00x`, `n = 56`):** `56 / 56` logged zero stats (`0` false zeros).
- **Scaled Players (`0 < av < 1`, `n = 16`):** LSTM MAE `3.82 -> 3.65`, SimpleRNN MAE `4.17 -> 3.91`.
- **Veteran Rest Days (`Active (Rest)` `1.00x`, `n = 9`):** `9 / 9` played, averaging `16.29` actual FPTS.

## 4. Game-by-Game Accuracy

| Matchup | Final Score | Active Played | LSTM FPTS MAE | RNN FPTS MAE | Avg FPTS MAE | Top Actual Performer |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `TB @ BAL` | TB 33 – BAL 32 | 19 | 8.11 | 8.30 | 8.20 | Baker Mayfield (TB QB: 28.2 act vs 6.1 L / 10.4 R) |
| `NO @ CAR` | NO 35 – CAR 52 | 19 | 6.27 | 6.16 | 6.21 | Chuba Hubbard (CAR RB: 39.5 act vs 35.3 L / 33.6 R) |
| `ATL @ CLE` | ATL 13 – CLE 27 | 18 | 5.50 | 4.53 | 4.97 | Drake London (ATL WR: 26.6 act vs 13.9 L / 11.1 R) |
| `TEN @ DET` | TEN 24 – DET 31 | 17 | 3.96 | 3.88 | 3.66 | Amon-Ra St. Brown (DET WR: 25.2 act vs 16.3 L / 19.2 R) |
| `CHI @ MIA` | CHI 29 – MIA 23 | 14 | 5.59 | 5.83 | 5.71 | Kyle Monangai (CHI RB: 16.2 act vs 7.1 L / 6.5 R) |
| `DEN @ NYJ` | DEN 24 – NYJ 22 | 24 | 3.32 | 2.66 | 2.97 | Pat Bryant (DEN WR: 17.9 act vs 8.5 L / 13.5 R) |
| `IND @ PHI` | IND 27 – PHI 0 | 14 | 4.38 | 5.14 | 4.70 | Jonathan Taylor (IND RB: 23.5 act vs 15.0 L / 16.7 R) |
| `HOU @ WAS` | HOU 19 – WAS 22 | 18 | 3.56 | 3.32 | 3.22 | Xavier Hutchinson (HOU WR: 16.7 act vs 9.9 L / 8.0 R) |
| `KC @ CIN` | KC 20 – CIN 30 | 21 | 6.86 | 5.03 | 5.67 | Travis Kelce (KC TE: 23.0 act vs 11.2 L / 11.1 R) |
| `LAC @ LV` | LAC 41 – LV 18 | 20 | 4.12 | 4.40 | 4.22 | Quentin Johnston (LAC WR: 24.6 act vs 4.5 L / 4.5 R) |
| `NYG @ SEA` | NYG 10 – SEA 38 | 19 | 4.83 | 4.88 | 4.80 | Jaxon Smith-Njigba (SEA WR: 42.1 act vs 19.3 L / 18.4 R) |
| `LA @ SF` | LA 12 – SF 27 | 18 | 4.29 | 3.61 | 3.94 | Brock Purdy (SF QB: 16.7 act vs 11.3 L / 10.6 R) |
| `MIN @ NE` | MIN 10 – NE 9 | 20 | 3.82 | 4.04 | 3.84 | Justin Jefferson (MIN WR: 15.3 act vs 21.1 L / 20.9 R) |
| `PIT @ JAX` | PIT 9 – JAX 27 | 21 | 3.58 | 4.57 | 4.01 | Jakobi Meyers (JAX WR: 23.8 act vs 13.0 L / 10.2 R) |
| `BUF @ GB` | BUF 40 – GB 37 | 19 | 3.24 | 3.78 | 3.48 | James Cook III (BUF RB: 26.7 act vs 24.2 L / 21.3 R) |

## 5. DraftKings / Vegas Prop Betting Backtest (`-110` Standard Juice)

| Tier | Graded | `W–L–P` | Win % | Profit (Units) | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Value+ (Recommended) | 405 | 226-179-0 | 55.8% | +26.45u | +6.5% |
| Strong Plays | 230 | 122-108-0 | 53.0% | +2.91u | +1.3% |
| Lean+ | 500 | 278-222-0 | 55.6% | +30.73u | +6.1% |
| LGBM+V1 Agree Value+ | 243 | 130-113-0 | 53.5% | +5.18u | +2.1% |
| All Props | 651 | 355-296-0 | 54.5% | +26.73u | +4.1% |
