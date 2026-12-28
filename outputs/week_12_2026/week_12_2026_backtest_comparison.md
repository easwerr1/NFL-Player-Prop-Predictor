# 2026 NFL Week 12 Backtest: LightGBM (v2) vs. LSTM vs. SimpleRNN vs. V1 Avg

Automated weekly backtest across **16 completed games** and **375 v1 players** (`Shared Active & Played: n = 285`).

## 1. Executive Summary (PPR Fantasy Points, QB Passing-Only for v1 Parity)

| Cohort | `n` | Actual Mean | LightGBM MAE / RMSE (`r`) | V1 Avg MAE / RMSE (`r`) | LSTM MAE (`r`) | RNN MAE (`r`) | H2H (LGBM – V1 Avg) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Active & Played** | **285** | 7.61 | **4.63** / 6.63 (0.6463) | 5.02 / 7.66 (0.5121) | 5.05 (0.4903) | 5.06 (0.5209) | 143 – 142 – 0 |
| **Full V1/LGBM Cohort** | 373 | 5.81 | **3.81** / 5.90 (0.7003) | 4.04 / 6.82 (0.5825) | 4.06 (0.5626) | 4.07 (0.59) | 147 – 167 – 59 |

## 2. Positional & Individual Prop Backtest (`Active & Played`)

| Pos | Prop / Stat | `n` | Act Avg | LGBM Avg | LGBM MAE | LGBM `r` | V1 Avg MAE | LSTM MAE | RNN MAE | H2H (LG–V1) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **QB** | **PPR Points (Pass)** | 24 | 10.73 | 14.21 | **5.29** | 0.4222 | 6.67 | 7.00 | 6.40 | 16–8 |
| QB | Completions | 24 | 18.92 | 20.60 | 5.89 | 0.2252 | 6.22 | 6.85 | 5.89 | 14–10 |
| QB | Pass Attempts | 24 | 29.42 | 31.14 | 7.85 | 0.3962 | 9.24 | 9.97 | 8.56 | 16–8 |
| QB | Passing Yards | 24 | 222.42 | 233.49 | 64.90 | 0.3224 | 77.75 | 86.46 | 77.55 | 16–8 |
| QB | Passing TDs | 24 | 0.88 | 1.56 | 0.80 | 0.3214 | 0.80 | 0.87 | 0.82 | 13–11 |
| QB | Interceptions | 24 | 0.83 | 0.68 | 0.78 | 0.0391 | 0.86 | 0.90 | 0.83 | 13–11 |
| QB | Rushing Yards (QB) | 24 | 14.29 | 14.02 | 9.65 | 0.4811 | — | — | — | LGBM only |
| QB | Rushing TDs (QB) | 24 | 0.25 | 0.16 | 0.34 | -0.0514 | — | — | — | LGBM only |
| **RB** | **PPR Fantasy Points** | 76 | 10.00 | 8.70 | **5.70** | 0.6932 | 5.61 | 5.64 | 5.71 | 32–44 |
| RB | Carries | 76 | 9.37 | 8.84 | 3.40 | 0.8486 | 4.06 | 4.00 | 4.18 | 39–36 |
| RB | Rushing Yards | 76 | 41.14 | 37.79 | 23.84 | 0.7269 | 24.74 | 24.53 | 25.40 | 34–42 |
| RB | Rushing TDs | 76 | 0.42 | 0.29 | 0.47 | 0.4685 | 0.44 | 0.43 | 0.45 | 22–54 |
| RB | Receptions | 76 | 1.72 | 1.61 | 1.11 | 0.5965 | 1.23 | 1.24 | 1.23 | 38–38 |
| RB | Receiving Yards | 76 | 13.18 | 12.10 | 9.61 | 0.5263 | 10.29 | 10.63 | 10.23 | 34–42 |
| RB | Receiving TDs | 76 | 0.05 | 0.06 | 0.11 | 0.1005 | 0.09 | 0.09 | 0.10 | 21–53 |
| **WR** | **PPR Fantasy Points** | 120 | 6.99 | 7.06 | **4.48** | 0.6322 | 4.92 | 4.87 | 5.01 | 67–53 |
| WR | Targets | 120 | 3.98 | 4.09 | 1.88 | 0.7457 | 2.06 | 2.04 | 2.10 | 61–59 |
| WR | Receptions | 120 | 2.42 | 2.53 | 1.44 | 0.663 | 1.54 | 1.52 | 1.58 | 59–59 |
| WR | Receiving Yards | 120 | 35.61 | 33.28 | 22.60 | 0.6769 | 24.86 | 24.47 | 25.49 | 57–63 |
| WR | Receiving TDs | 120 | 0.17 | 0.20 | 0.29 | 0.215 | 0.28 | 0.28 | 0.29 | 40–80 |
| **TE** | **PPR Fantasy Points** | 65 | 4.82 | 5.89 | **3.40** | 0.6367 | 3.89 | 3.98 | 3.91 | 28–37 |
| TE | Targets | 65 | 3.02 | 3.43 | 1.34 | 0.7182 | 1.65 | 1.67 | 1.64 | 36–29 |
| TE | Receptions | 65 | 2.03 | 2.39 | 1.21 | 0.6184 | 1.46 | 1.50 | 1.45 | 36–29 |
| TE | Receiving Yards | 65 | 20.49 | 24.81 | 14.70 | 0.6335 | 16.25 | 15.96 | 16.71 | 29–36 |
| TE | Receiving TDs | 65 | 0.12 | 0.17 | 0.23 | 0.3225 | 0.23 | 0.24 | 0.22 | 22–43 |

## 3. Injury & Roster Availability Audit

- **Zeroed Players (`0.00x`, `n = 59`):** `59 / 59` logged zero stats (`0` false zeros).
- **Scaled Players (`0 < av < 1`, `n = 17`):** LSTM MAE `3.05 -> 2.85`, SimpleRNN MAE `2.75 -> 2.49`.
- **Veteran Rest Days (`Active (Rest)` `1.00x`, `n = 5`):** `5 / 5` played, averaging `9.18` actual FPTS.

## 4. Game-by-Game Accuracy

| Matchup | Final Score | Active Played | LSTM FPTS MAE | RNN FPTS MAE | Avg FPTS MAE | Top Actual Performer |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `CHI @ DET` | CHI 39 – DET 35 | 21 | 8.06 | 8.31 | 8.17 | Jahmyr Gibbs (DET RB: 48.2 act vs 16.1 L / 19.4 R) |
| `NO @ CIN` | NO 9 – CIN 19 | 16 | 7.08 | 5.82 | 6.45 | Chris Olave (NO WR: 19.9 act vs 11.9 L / 13.8 R) |
| `BAL @ HOU` | BAL 23 – HOU 26 | 19 | 3.77 | 3.87 | 3.82 | Zay Flowers (BAL WR: 22.0 act vs 9.6 L / 11.5 R) |
| `NYG @ IND` | NYG 34 – IND 30 | 15 | 5.93 | 6.17 | 6.00 | Jonathan Taylor (IND RB: 32.9 act vs 8.3 L / 11.3 R) |
| `TEN @ JAX` | TEN 20 – JAX 37 | 20 | 4.86 | 5.36 | 5.11 | Carnell Tate (TEN WR: 22.1 act vs 7.2 L / 6.1 R) |
| `NYJ @ MIA` | NYJ 23 – MIA 12 | 22 | 3.83 | 2.98 | 3.39 | Ollie Gordon II (MIA RB: 18.3 act vs 8.1 L / 8.0 R) |
| `ATL @ MIN` | ATL 14 – MIN 28 | 15 | 5.50 | 5.55 | 5.53 | Bijan Robinson (ATL RB: 26.3 act vs 9.3 L / 9.2 R) |
| `DEN @ PIT` | DEN 5 – PIT 27 | 18 | 2.87 | 3.27 | 3.05 | Jonah Coleman (DEN RB: 15.2 act vs 15.6 L / 22.4 R) |
| `NE @ LAC` | NE 35 – LAC 10 | 15 | 6.14 | 6.63 | 6.39 | Rhamondre Stevenson (NE RB: 42.0 act vs 10.8 L / 9.7 R) |
| `WAS @ ARI` | WAS 27 – ARI 17 | 17 | 3.80 | 3.80 | 3.78 | Trey McBride (ARI TE: 18.7 act vs 18.3 L / 19.9 R) |
| `SEA @ SF` | SEA 17 – SF 20 | 17 | 2.81 | 3.53 | 3.17 | Jaxon Smith-Njigba (SEA WR: 26.8 act vs 29.3 L / 28.1 R) |
| `PHI @ DAL` | PHI 39 – DAL 38 | 13 | 7.60 | 7.94 | 7.77 | DeVonta Smith (PHI WR: 43.0 act vs 9.0 L / 8.6 R) |
| `GB @ LA` | GB 13 – LA 26 | 18 | 5.31 | 4.66 | 4.98 | Blake Corum (LA RB: 28.5 act vs 15.1 L / 19.1 R) |
| `CAR @ TB` | CAR 38 – TB 20 | 21 | 6.92 | 6.91 | 6.86 | Chuba Hubbard (CAR RB: 44.0 act vs 14.8 L / 15.5 R) |
| `KC @ BUF` | KC 10 – BUF 13 | 21 | 3.37 | 3.34 | 3.17 | Emmett Johnson (KC RB: 19.6 act vs 17.1 L / 22.3 R) |
| `LV @ CLE` | LV 16 – CLE 13 | 19 | 3.45 | 3.63 | 3.38 | Michael Mayer (LV TE: 18.3 act vs 6.4 L / 6.4 R) |

## 5. DraftKings / Vegas Prop Betting Backtest (`-110` Standard Juice)

| Tier | Graded | `W–L–P` | Win % | Profit (Units) | ROI % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Value+ (Recommended) | 506 | 279-227-0 | 55.1% | +26.64u | +5.3% |
| Strong Plays | 311 | 166-145-0 | 53.4% | +5.91u | +1.9% |
| Lean+ | 615 | 333-282-0 | 54.1% | +20.73u | +3.4% |
| LGBM+V1 Agree Value+ | 266 | 140-126-0 | 52.6% | +1.27u | +0.5% |
| All Props | 753 | 400-353-0 | 53.1% | +10.64u | +1.4% |
