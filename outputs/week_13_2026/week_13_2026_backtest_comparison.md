# 2026 NFL Week 13 Backtest: LightGBM (v2) vs. LSTM vs. SimpleRNN vs. V1 Avg

Automated weekly backtest across **14 completed games** and **332 v1 players** (`Shared Active & Played: n = 247`).

## 1. Executive Summary (PPR Fantasy Points, QB Passing-Only for v1 Parity)

| Cohort | `n` | Actual Mean | LightGBM MAE / RMSE (`r`) | V1 Avg MAE / RMSE (`r`) | LSTM MAE (`r`) | RNN MAE (`r`) | H2H (LGBM – V1 Avg) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Active & Played** | **247** | 7.38 | **4.17** / 5.70 (0.6582) | 4.50 / 6.52 (0.5846) | 4.55 (0.582) | 4.56 (0.5719) | 119 – 128 – 0 |
| **Full V1/LGBM Cohort** | 331 | 5.59 | **3.36** / 5.04 (0.7245) | 4.01 / 6.15 (0.6081) | 4.06 (0.5998) | 4.03 (0.6029) | 157 – 145 – 29 |

## 2. Positional & Individual Prop Backtest (`Active & Played`)

| Pos | Prop / Stat | `n` | Act Avg | LGBM Avg | LGBM MAE | LGBM `r` | V1 Avg MAE | LSTM MAE | RNN MAE | H2H (LG–V1) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **QB** | **PPR Points (Pass)** | 22 | 12.03 | 13.40 | **6.26** | 0.6257 | 8.47 | 9.19 | 8.51 | 15–7 |
| QB | Completions | 22 | 17.32 | 20.05 | 6.05 | 0.3285 | 7.15 | 8.26 | 6.47 | 14–8 |
| QB | Pass Attempts | 22 | 27.77 | 30.53 | 9.44 | 0.403 | 10.70 | 11.87 | 9.72 | 14–8 |
| QB | Passing Yards | 22 | 212.09 | 222.92 | 73.69 | 0.5095 | 98.45 | 106.19 | 94.42 | 15–7 |
| QB | Passing TDs | 22 | 1.27 | 1.45 | 1.01 | 0.426 | 1.22 | 1.26 | 1.26 | 11–11 |
| QB | Interceptions | 22 | 0.77 | 0.65 | 0.77 | 0.0885 | 0.79 | 0.80 | 0.82 | 12–9 |
| QB | Rushing Yards (QB) | 22 | 11.91 | 14.36 | 12.77 | 0.1602 | — | — | — | LGBM only |
| QB | Rushing TDs (QB) | 22 | 0.18 | 0.14 | 0.26 | 0.1795 | — | — | — | LGBM only |
| **RB** | **PPR Fantasy Points** | 63 | 7.47 | 9.13 | **3.32** | 0.796 | 4.16 | 4.10 | 4.25 | 32–31 |
| RB | Carries | 63 | 8.76 | 9.21 | 3.65 | 0.7869 | 3.82 | 4.02 | 3.74 | 33–30 |
| RB | Rushing Yards | 63 | 34.44 | 39.89 | 22.19 | 0.629 | 22.76 | 23.03 | 22.72 | 26–37 |
| RB | Rushing TDs | 63 | 0.17 | 0.30 | 0.31 | 0.3977 | 0.30 | 0.30 | 0.31 | 23–40 |
| RB | Receptions | 63 | 1.38 | 1.69 | 0.87 | 0.6868 | 0.85 | 0.87 | 0.88 | 27–36 |
| RB | Receiving Yards | 63 | 12.17 | 12.95 | 10.75 | 0.557 | 9.88 | 9.36 | 10.41 | 26–37 |
| RB | Receiving TDs | 63 | 0.06 | 0.06 | 0.10 | 0.3319 | 0.10 | 0.10 | 0.10 | 20–39 |
| **WR** | **PPR Fantasy Points** | 100 | 8.11 | 7.30 | **4.79** | 0.5952 | 4.93 | 4.94 | 4.96 | 50–50 |
| WR | Targets | 100 | 4.38 | 4.25 | 1.75 | 0.7246 | 1.84 | 1.91 | 1.82 | 45–55 |
| WR | Receptions | 100 | 2.78 | 2.60 | 1.30 | 0.6513 | 1.33 | 1.39 | 1.27 | 49–50 |
| WR | Receiving Yards | 100 | 39.49 | 34.33 | 23.76 | 0.5859 | 25.31 | 25.06 | 25.65 | 54–46 |
| WR | Receiving TDs | 100 | 0.23 | 0.21 | 0.33 | 0.2555 | 0.32 | 0.31 | 0.33 | 37–63 |
| **TE** | **PPR Fantasy Points** | 62 | 4.46 | 5.75 | **3.28** | 0.6199 | 2.74 | 2.72 | 2.83 | 22–40 |
| TE | Targets | 62 | 2.48 | 3.26 | 1.52 | 0.6792 | 1.35 | 1.39 | 1.36 | 24–38 |
| TE | Receptions | 62 | 1.61 | 2.33 | 1.15 | 0.6424 | 1.07 | 1.06 | 1.14 | 26–36 |
| TE | Receiving Yards | 62 | 18.79 | 23.76 | 12.71 | 0.6531 | 12.22 | 11.79 | 12.97 | 26–36 |
| TE | Receiving TDs | 62 | 0.16 | 0.17 | 0.26 | 0.3046 | 0.23 | 0.22 | 0.23 | 18–44 |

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
| Value+ (Recommended) | 410 | 222-188-0 | 54.1% | +13.82u | +3.4% |
| Strong Plays | 275 | 145-130-0 | 52.7% | +1.82u | +0.7% |
| Lean+ | 517 | 278-239-0 | 53.8% | +13.73u | +2.7% |
| LGBM+V1 Agree Value+ | 236 | 127-109-0 | 53.8% | +6.45u | +2.7% |
| All Props | 651 | 347-304-0 | 53.3% | +11.45u | +1.8% |
