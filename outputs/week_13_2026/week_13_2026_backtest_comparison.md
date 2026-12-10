# 2026 NFL Week 13 Backtest: LSTM vs. SimpleRNN vs. Consensus Avg

Automated weekly backtest across **14 completed games** and **332 depth-chart players** (`Active & Played: n = 248`).

## 1. Executive Summary (PPR Fantasy Points)

| Cohort | `n` | Actual Mean | LSTM MAE / RMSE (`r`) | RNN MAE / RMSE (`r`) | Consensus Avg MAE / RMSE (`r`) | H2H (L – R – Tie) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Active & Played** | **248** | 7.35 | 4.54 / 6.61 (0.5826) | 4.56 / 6.60 (0.5725) | **4.50** / 6.51 (0.5852) | 124 – 117 – 7 |
| **Full Predicted Slate** | 332 | 5.57 | 4.06 / 6.27 (0.5999) | 4.03 / 6.17 (0.603) | **4.01** / 6.14 (0.6082) | 145 – 144 – 43 |

## 2. Positional & Individual Prop Backtest (`Active & Played`)

| Pos | Prop / Stat | `n` | Act Avg | LSTM Avg | LSTM MAE | LSTM `r` | RNN Avg | RNN MAE | RNN `r` | Avg MAE | H2H (L–R) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **QB** | **PPR Points (Pass)** | 22 | 12.03 | 13.50 | 9.19 | 0.1154 | 13.73 | 8.51 | -0.0564 | **8.47** | 13–9 |
| QB | Completions | 22 | 17.32 | 20.85 | 8.26 | 0.0566 | 19.89 | 6.47 | 0.0543 | 7.15 | 8–14 |
| QB | Pass Attempts | 22 | 27.77 | 32.57 | 11.87 | 0.1151 | 30.91 | 9.72 | 0.1714 | 10.70 | 7–15 |
| QB | Passing Yards | 22 | 212.09 | 234.50 | 106.19 | 0.0396 | 226.62 | 94.42 | 0.0745 | 98.45 | 8–14 |
| QB | Passing TDs | 22 | 1.27 | 1.54 | 1.26 | 0.1078 | 1.53 | 1.26 | -0.0611 | 1.22 | 13–9 |
| QB | Interceptions | 22 | 0.77 | 1.01 | 0.80 | 0.2249 | 0.72 | 0.82 | 0.0266 | 0.79 | 10–12 |
| **RB** | **PPR Fantasy Points** | 63 | 7.47 | 8.27 | 4.10 | 0.7115 | 8.44 | 4.25 | 0.7002 | **4.16** | 34–28 |
| RB | Carries | 63 | 8.76 | 8.21 | 4.02 | 0.7213 | 8.67 | 3.74 | 0.7415 | 3.82 | 24–36 |
| RB | Rushing Yards | 63 | 34.44 | 33.42 | 23.03 | 0.5301 | 33.84 | 22.72 | 0.5303 | 22.76 | 29–31 |
| RB | Rushing TDs | 63 | 0.17 | 0.32 | 0.30 | 0.3582 | 0.32 | 0.31 | 0.3815 | 0.30 | 25–25 |
| RB | Receptions | 63 | 1.38 | 1.48 | 0.87 | 0.6232 | 1.57 | 0.88 | 0.5967 | 0.85 | 30–25 |
| RB | Receiving Yards | 63 | 12.17 | 10.77 | 9.36 | 0.6148 | 11.38 | 10.41 | 0.4918 | 9.88 | 35–24 |
| RB | Receiving TDs | 63 | 0.06 | 0.07 | 0.10 | 0.3828 | 0.07 | 0.10 | 0.3142 | 0.10 | 21–30 |
| **WR** | **PPR Fantasy Points** | 101 | 8.03 | 6.91 | 4.93 | 0.5723 | 6.99 | 4.95 | 0.5608 | **4.92** | 46–51 |
| WR | Targets | 101 | 4.37 | 4.24 | 1.90 | 0.7116 | 4.32 | 1.81 | 0.7335 | 1.83 | 43–55 |
| WR | Receptions | 101 | 2.75 | 2.53 | 1.39 | 0.673 | 2.57 | 1.28 | 0.728 | 1.33 | 43–55 |
| WR | Receiving Yards | 101 | 39.10 | 31.47 | 24.94 | 0.5558 | 32.04 | 25.53 | 0.5171 | 25.20 | 51–44 |
| WR | Receiving TDs | 101 | 0.23 | 0.21 | 0.31 | 0.1771 | 0.20 | 0.33 | 0.054 | 0.32 | 44–31 |
| **TE** | **PPR Fantasy Points** | 62 | 4.46 | 4.84 | 2.72 | 0.6422 | 4.78 | 2.83 | 0.6123 | **2.74** | 31–29 |
| TE | Targets | 62 | 2.48 | 2.80 | 1.39 | 0.6805 | 2.72 | 1.36 | 0.6684 | 1.35 | 29–29 |
| TE | Receptions | 62 | 1.61 | 1.99 | 1.06 | 0.583 | 1.93 | 1.14 | 0.54 | 1.07 | 26–32 |
| TE | Receiving Yards | 62 | 18.79 | 19.42 | 11.79 | 0.5765 | 19.56 | 12.97 | 0.5671 | 12.22 | 33–25 |
| TE | Receiving TDs | 62 | 0.16 | 0.15 | 0.22 | 0.2767 | 0.15 | 0.23 | 0.2209 | 0.23 | 27–21 |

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
