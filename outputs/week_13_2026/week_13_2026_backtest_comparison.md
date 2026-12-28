# 2026 NFL Week 13 Backtest: LightGBM (v2) vs. LSTM vs. SimpleRNN vs. V1 Avg

Automated weekly backtest across **14 completed games** and **332 v1 players** (`Shared Active & Played: n = 247`).

## 1. Executive Summary (PPR Fantasy Points, QB Passing-Only for v1 Parity)

| Cohort | `n` | Actual Mean | LightGBM MAE / RMSE (`r`) | V1 Avg MAE / RMSE (`r`) | LSTM MAE (`r`) | RNN MAE (`r`) | H2H (LGBM – V1 Avg) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Active & Played** | **247** | 7.38 | **4.13** / 5.70 (0.6559) | 4.50 / 6.52 (0.5846) | 4.55 (0.582) | 4.56 (0.5719) | 124 – 123 – 0 |
| **Full V1/LGBM Cohort** | 331 | 5.59 | **3.34** / 5.06 (0.7218) | 4.01 / 6.15 (0.6081) | 4.06 (0.5998) | 4.03 (0.6029) | 162 – 140 – 29 |

## 2. Positional & Individual Prop Backtest (`Active & Played`)

| Pos | Prop / Stat | `n` | Act Avg | LGBM Avg | LGBM MAE | LGBM `r` | V1 Avg MAE | LSTM MAE | RNN MAE | H2H (LG–V1) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **QB** | **PPR Points (Pass)** | 22 | 12.03 | 13.29 | **6.11** | 0.6201 | 8.47 | 9.19 | 8.51 | 14–8 |
| QB | Completions | 22 | 17.32 | 19.91 | 6.15 | 0.3871 | 7.15 | 8.26 | 6.47 | 13–9 |
| QB | Pass Attempts | 22 | 27.77 | 30.86 | 9.51 | 0.4172 | 10.70 | 11.87 | 9.72 | 13–9 |
| QB | Passing Yards | 22 | 212.09 | 221.72 | 73.26 | 0.4758 | 98.45 | 106.19 | 94.42 | 15–7 |
| QB | Passing TDs | 22 | 1.27 | 1.44 | 0.96 | 0.5474 | 1.22 | 1.26 | 1.26 | 13–9 |
| QB | Interceptions | 22 | 0.77 | 0.67 | 0.74 | 0.3283 | 0.79 | 0.80 | 0.82 | 13–9 |
| QB | Rushing Yards (QB) | 22 | 11.91 | 14.67 | 13.03 | 0.1299 | — | — | — | LGBM only |
| QB | Rushing TDs (QB) | 22 | 0.18 | 0.15 | 0.28 | -0.0016 | — | — | — | LGBM only |
| **RB** | **PPR Fantasy Points** | 63 | 7.47 | 9.06 | **3.31** | 0.7898 | 4.16 | 4.10 | 4.25 | 34–29 |
| RB | Carries | 63 | 8.76 | 9.15 | 3.65 | 0.7822 | 3.82 | 4.02 | 3.74 | 32–31 |
| RB | Rushing Yards | 63 | 34.44 | 39.74 | 21.99 | 0.6334 | 22.76 | 23.03 | 22.72 | 26–37 |
| RB | Rushing TDs | 63 | 0.17 | 0.31 | 0.31 | 0.3666 | 0.30 | 0.30 | 0.31 | 22–41 |
| RB | Receptions | 63 | 1.38 | 1.64 | 0.86 | 0.6736 | 0.85 | 0.87 | 0.88 | 27–35 |
| RB | Receiving Yards | 63 | 12.17 | 12.46 | 10.92 | 0.4879 | 9.88 | 9.36 | 10.41 | 25–38 |
| RB | Receiving TDs | 63 | 0.06 | 0.06 | 0.11 | 0.2984 | 0.10 | 0.10 | 0.10 | 19–41 |
| **WR** | **PPR Fantasy Points** | 100 | 8.11 | 7.23 | **4.75** | 0.5991 | 4.93 | 4.94 | 4.96 | 51–49 |
| WR | Targets | 100 | 4.38 | 4.20 | 1.74 | 0.7242 | 1.84 | 1.91 | 1.82 | 48–52 |
| WR | Receptions | 100 | 2.78 | 2.59 | 1.31 | 0.6478 | 1.33 | 1.39 | 1.27 | 50–49 |
| WR | Receiving Yards | 100 | 39.49 | 33.93 | 23.60 | 0.6002 | 25.31 | 25.06 | 25.65 | 54–46 |
| WR | Receiving TDs | 100 | 0.23 | 0.21 | 0.32 | 0.2605 | 0.32 | 0.31 | 0.33 | 37–62 |
| **TE** | **PPR Fantasy Points** | 62 | 4.46 | 5.56 | **3.26** | 0.6016 | 2.74 | 2.72 | 2.83 | 25–37 |
| TE | Targets | 62 | 2.48 | 3.20 | 1.50 | 0.673 | 1.35 | 1.39 | 1.36 | 23–37 |
| TE | Receptions | 62 | 1.61 | 2.27 | 1.14 | 0.6187 | 1.07 | 1.06 | 1.14 | 27–35 |
| TE | Receiving Yards | 62 | 18.79 | 23.50 | 12.71 | 0.6567 | 12.22 | 11.79 | 12.97 | 26–36 |
| TE | Receiving TDs | 62 | 0.16 | 0.16 | 0.25 | 0.2466 | 0.23 | 0.22 | 0.23 | 18–44 |

## 3. Injury & Roster Availability Audit

- **Zeroed Players (`0.00x`, `n = 31`):** `28 / 31` logged zero stats (`3` false zeros).
- **Scaled Players (`0 < av < 1`, `n = 63`):** LSTM MAE `5.35 -> 4.41`, SimpleRNN MAE `5.69 -> 4.57`.
- **Veteran Rest Days (`Active (Rest)` `1.00x`, `n = 9`):** `8 / 9` played, averaging `15.68` actual FPTS.

## 4. Game-by-Game Accuracy

| Matchup | Final Score | Active Played | LSTM FPTS MAE | RNN FPTS MAE | Avg FPTS MAE | Top Actual Performer |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `DET @ ATL` | DET 20 – ATL 12 | 21 | 4.40 | 4.23 | 4.31 | Jahmyr Gibbs (DET RB: 23.5 act vs 30.7 L / 28.8 R) |
| `JAX @ CHI` | JAX 9 – CHI 27 | 17 | 7.17 | 7.32 | 7.25 | Rome Odunze (CHI WR: 29.9 act vs 11.7 L / 11.9 R) |
| `CIN @ CLE` | CIN 10 – CLE 27 | 19 | 3.22 | 3.04 | 3.11 | Ja'Marr Chase (CIN WR: 29.2 act vs 24.7 L / 26.3 R) |
| `GB @ NO` | GB 33 – NO 20 | 18 | 3.97 | 4.81 | 4.39 | Matthew Golden (GB WR: 25.6 act vs 21.9 L / 17.4 R) |
| `SF @ NYG` | SF 33 – NYG 23 | 18 | 4.79 | 4.93 | 4.82 | Brock Purdy (SF QB: 28.3 act vs 13.3 L / 11.9 R) |
| `LAC @ TB` | LAC 12 – TB 20 | 18 | 4.05 | 3.66 | 3.84 | Bucky Irving (TB RB: 20.8 act vs 36.4 L / 37.3 R) |
| `WAS @ TEN` | WAS 20 – TEN 27 | 16 | 7.27 | 7.18 | 7.21 | Carnell Tate (TEN WR: 30.7 act vs 14.6 L / 11.9 R) |
| `PHI @ ARI` | PHI 38 – ARI 39 | 11 | 4.71 | 4.80 | 4.69 | Saquon Barkley (PHI RB: 23.8 act vs 13.2 L / 12.6 R) |
| `MIA @ DEN` | MIA 10 – DEN 41 | 19 | 3.75 | 4.21 | 3.92 | Pat Bryant (DEN WR: 31.5 act vs 8.7 L / 12.7 R) |
| `CAR @ MIN` | CAR 17 – MIN 30 | 21 | 4.52 | 4.57 | 4.55 | Justin Jefferson (MIN WR: 40.9 act vs 18.7 L / 17.6 R) |
| `BUF @ NE` | BUF 24 – NE 26 | 20 | 2.91 | 2.85 | 2.84 | Khalil Shakir (BUF WR: 20.0 act vs 11.3 L / 11.7 R) |
| `KC @ LA` | KC 17 – LA 10 | 19 | 4.20 | 3.61 | 3.50 | Kenneth Walker III (KC RB: 19.0 act vs 8.2 L / 9.8 R) |
| `DAL @ SEA` | DAL 10 – SEA 36 | 13 | 5.77 | 5.68 | 5.65 | CeeDee Lamb (DAL WR: 20.9 act vs 15.2 L / 14.3 R) |
| `HOU @ PIT` | HOU 10 – PIT 13 | 18 | 4.07 | 4.17 | 4.12 | Pat Freiermuth (PIT TE: 12.8 act vs 4.9 L / 3.3 R) |

## 5. DraftKings / Vegas Prop Betting Backtest (`-110` Standard Juice)

| Tier | Graded | `W–L–P` | Win % | Profit (Units) | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Value+ (Recommended) | 430 | 228-202-0 | 53.0% | +5.27u | +1.2% |
| Strong Plays | 295 | 155-140-0 | 52.5% | +0.91u | +0.3% |
| Lean+ | 515 | 280-235-0 | 54.4% | +19.55u | +3.8% |
| LGBM+V1 Agree Value+ | 240 | 127-113-0 | 52.9% | +2.45u | +1.0% |
| All Props | 651 | 352-299-0 | 54.1% | +21.00u | +3.2% |
