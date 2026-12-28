# 2026 NFL Week 15 Backtest: LightGBM (v2) vs. LSTM vs. SimpleRNN vs. V1 Avg

Automated weekly backtest across **16 completed games** and **413 v1 players** (`Shared Active & Played: n = 309`).

## 1. Executive Summary (PPR Fantasy Points, QB Passing-Only for v1 Parity)

| Cohort | `n` | Actual Mean | LightGBM MAE / RMSE (`r`) | V1 Avg MAE / RMSE (`r`) | LSTM MAE (`r`) | RNN MAE (`r`) | H2H (LGBM – V1 Avg) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Active & Played** | **309** | 7.91 | **4.38** / 5.69 (0.6565) | 4.54 / 6.44 (0.58) | 4.63 (0.5795) | 4.62 (0.5558) | 149 – 160 – 0 |
| **Full V1/LGBM Cohort** | 410 | 5.96 | **3.53** / 5.05 (0.7305) | 3.63 / 5.75 (0.6536) | 3.71 (0.6483) | 3.68 (0.6371) | 162 – 185 – 63 |

## 2. Positional & Individual Prop Backtest (`Active & Played`)

| Pos | Prop / Stat | `n` | Act Avg | LGBM Avg | LGBM MAE | LGBM `r` | V1 Avg MAE | LSTM MAE | RNN MAE | H2H (LG–V1) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **QB** | **PPR Points (Pass)** | 29 | 13.17 | 13.30 | **5.46** | 0.4777 | 7.07 | 7.45 | 7.64 | 18–11 |
| QB | Completions | 29 | 19.38 | 19.31 | 4.79 | 0.6353 | 5.90 | 6.91 | 5.81 | 16–12 |
| QB | Pass Attempts | 29 | 29.17 | 30.00 | 6.74 | 0.7374 | 8.00 | 10.35 | 7.07 | 18–11 |
| QB | Passing Yards | 29 | 215.34 | 221.58 | 57.82 | 0.6005 | 79.67 | 86.89 | 80.73 | 18–11 |
| QB | Passing TDs | 29 | 1.45 | 1.44 | 0.93 | 0.4577 | 1.13 | 1.20 | 1.16 | 19–10 |
| QB | Interceptions | 29 | 0.62 | 0.66 | 0.75 | -0.2252 | 0.88 | 0.95 | 0.82 | 16–13 |
| QB | Rushing Yards (QB) | 29 | 17.10 | 15.64 | 15.29 | 0.3563 | — | — | — | LGBM only |
| QB | Rushing TDs (QB) | 29 | 0.28 | 0.14 | 0.36 | 0.069 | — | — | — | LGBM only |
| **RB** | **PPR Fantasy Points** | 83 | 8.27 | 8.24 | **4.11** | 0.7428 | 3.84 | 3.82 | 4.01 | 32–51 |
| RB | Carries | 83 | 8.75 | 8.34 | 3.37 | 0.8159 | 3.52 | 3.67 | 3.50 | 38–45 |
| RB | Rushing Yards | 83 | 35.93 | 35.30 | 17.91 | 0.752 | 16.55 | 16.48 | 16.99 | 33–50 |
| RB | Rushing TDs | 83 | 0.29 | 0.28 | 0.37 | 0.35 | 0.37 | 0.36 | 0.37 | 26–55 |
| RB | Receptions | 83 | 1.48 | 1.51 | 0.91 | 0.7444 | 0.80 | 0.85 | 0.85 | 32–51 |
| RB | Receiving Yards | 83 | 11.70 | 11.65 | 9.19 | 0.7168 | 8.75 | 9.00 | 8.68 | 30–53 |
| RB | Receiving TDs | 83 | 0.05 | 0.06 | 0.10 | 0.3852 | 0.11 | 0.11 | 0.12 | 27–55 |
| **WR** | **PPR Fantasy Points** | 127 | 7.58 | 7.56 | **4.78** | 0.5674 | 4.94 | 5.01 | 4.92 | 63–64 |
| WR | Targets | 127 | 3.99 | 4.36 | 1.92 | 0.6356 | 2.08 | 2.12 | 2.11 | 64–63 |
| WR | Receptions | 127 | 2.67 | 2.71 | 1.36 | 0.6194 | 1.44 | 1.49 | 1.45 | 69–57 |
| WR | Receiving Yards | 127 | 33.97 | 35.48 | 22.22 | 0.5882 | 23.67 | 24.20 | 23.47 | 63–64 |
| WR | Receiving TDs | 127 | 0.25 | 0.22 | 0.34 | 0.2802 | 0.33 | 0.32 | 0.33 | 46–81 |
| **TE** | **PPR Fantasy Points** | 70 | 5.90 | 5.81 | **3.51** | 0.6233 | 3.61 | 3.71 | 3.56 | 36–34 |
| TE | Targets | 70 | 3.54 | 3.33 | 1.46 | 0.7633 | 1.58 | 1.56 | 1.63 | 39–30 |
| TE | Receptions | 70 | 2.49 | 2.35 | 1.26 | 0.6991 | 1.35 | 1.39 | 1.34 | 37–33 |
| TE | Receiving Yards | 70 | 25.56 | 24.04 | 15.85 | 0.625 | 17.61 | 18.48 | 17.05 | 37–33 |
| TE | Receiving TDs | 70 | 0.14 | 0.18 | 0.24 | 0.3143 | 0.19 | 0.19 | 0.19 | 21–49 |

## 3. Injury & Roster Availability Audit

- **Zeroed Players (`0.00x`, `n = 64`):** `64 / 64` logged zero stats (`0` false zeros).
- **Scaled Players (`0 < av < 1`, `n = 25`):** LSTM MAE `5.13 -> 4.79`, SimpleRNN MAE `4.80 -> 4.95`.
- **Veteran Rest Days (`Active (Rest)` `1.00x`, `n = 7`):** `7 / 7` played, averaging `11.51` actual FPTS.

## 4. Game-by-Game Accuracy

| Matchup | Final Score | Active Played | LSTM FPTS MAE | RNN FPTS MAE | Avg FPTS MAE | Top Actual Performer |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `CIN @ CAR` | CIN 20 – CAR 45 | 21 | 6.06 | 6.08 | 5.87 | Tetairoa McMillan (CAR WR: 34.1 act vs 10.8 L / 10.1 R) |
| `MIA @ GB` | MIA 7 – GB 28 | 18 | 4.39 | 4.14 | 4.03 | Christian Watson (GB WR: 17.6 act vs 13.1 L / 14.0 R) |
| `JAX @ HOU` | JAX 16 – HOU 10 | 21 | 3.38 | 3.40 | 3.36 | Marvin Harrison Jr. (HOU WR: 15.8 act vs 14.9 L / 14.8 R) |
| `CLE @ NYG` | CLE 13 – NYG 21 | 18 | 6.01 | 5.37 | 5.59 | Malik Nabers (NYG WR: 21.4 act vs 12.7 L / 11.4 R) |
| `BAL @ PIT` | BAL 13 – PIT 13 | 19 | 3.80 | 3.24 | 3.40 | Derrick Henry (BAL RB: 13.4 act vs 7.6 L / 7.0 R) |
| `NO @ TB` | NO 32 – TB 20 | 19 | 5.44 | 5.82 | 5.60 | Audric Estime (NO RB: 21.3 act vs 2.3 L / 1.2 R) |
| `IND @ TEN` | IND 14 – TEN 20 | 16 | 6.64 | 5.55 | 6.04 | Elic Ayomanor (TEN WR: 19.0 act vs 4.5 L / 6.7 R) |
| `ATL @ WAS` | ATL 22 – WAS 21 | 23 | 5.12 | 4.63 | 4.82 | Jahan Dotson (ATL WR: 18.0 act vs 10.4 L / 11.8 R) |
| `NYJ @ ARI` | NYJ 35 – ARI 14 | 19 | 3.19 | 3.40 | 3.19 | Braelon Allen (NYJ RB: 18.6 act vs 11.2 L / 10.1 R) |
| `DAL @ LA` | DAL 23 – LA 30 | 16 | 4.13 | 4.16 | 4.09 | Blake Corum (LA RB: 23.4 act vs 29.2 L / 26.9 R) |
| `DEN @ LV` | DEN 31 – LV 30 | 19 | 5.25 | 4.97 | 5.11 | Ashton Jeanty (LV RB: 22.5 act vs 14.7 L / 13.7 R) |
| `SEA @ PHI` | SEA 25 – PHI 17 | 21 | 3.46 | 3.21 | 3.24 | DeVonta Smith (PHI WR: 19.9 act vs 8.4 L / 11.7 R) |
| `SF @ LAC` | SF 31 – LAC 21 | 19 | 5.51 | 5.67 | 5.58 | Christian McCaffrey (SF RB: 28.2 act vs 23.6 L / 17.2 R) |
| `NE @ KC` | NE 23 – KC 20 | 21 | 4.16 | 5.32 | 4.73 | Kenneth Walker III (KC RB: 24.8 act vs 24.6 L / 20.7 R) |
| `CHI @ BUF` | CHI 28 – BUF 34 | 21 | 4.60 | 5.25 | 4.87 | DJ Moore (BUF WR: 29.3 act vs 15.1 L / 11.5 R) |
| `DET @ MIN` | DET 27 – MIN 24 | 20 | 3.04 | 3.56 | 3.16 | Jahmyr Gibbs (DET RB: 30.2 act vs 25.4 L / 20.8 R) |

## 5. DraftKings / Vegas Prop Betting Backtest (`-110` Standard Juice)

| Tier | Graded | `W–L–P` | Win % | Profit (Units) | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Value+ (Recommended) | 486 | 296-190-0 | 60.9% | +79.09u | +16.3% |
| Strong Plays | 315 | 196-119-0 | 62.2% | +59.18u | +18.8% |
| Lean+ | 598 | 353-245-0 | 59.0% | +75.91u | +12.7% |
| LGBM+V1 Agree Value+ | 272 | 168-104-0 | 61.8% | +48.73u | +17.9% |
| All Props | 762 | 437-325-0 | 57.3% | +72.27u | +9.5% |
