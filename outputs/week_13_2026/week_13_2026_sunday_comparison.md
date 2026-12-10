# 2026 NFL Week 13 Sunday Slate: Pre-Game Predictions vs. Actuals

Prospective pre-game comparison across **all 12 Sunday Week 13 games (`2026-12-06`)** and **286 predicted players** (`QB: 25`, `RB: 74`, `WR: 119`, `TE: 68`). Predictions were generated on **Friday, Dec 4, 2026** using `week <= 12` game logs (`time_steps=4`), Week 12 opponent defensive multipliers, and Friday roster/practice injury reports — then evaluated against Sunday's actual `nflreadpy` box scores (`week = 13`).

> [!NOTE]
> **Scope & Scoring Conventions**
> - **Sunday Slate Only (`gameday = 2026-12-06`):** Excludes Thursday Night Football (`KC @ LA`, Dec 3) and Monday Night Football (`DAL @ SEA`, Dec 7).
> - **Primary Cohort (`Active & Played`, `n = 216`):** Active/questionable/limited/DNP-scaled players (`Availability_Mult > 0`) who appeared in Sunday Week 13 `player_stats`.
> - **Apples-to-Apples PPR FPTS:** Calculated strictly from each position's predicted stat columns (`QB`: passing stats only; `RB`: rushing + receiving; `WR`/`TE`: receiving).

---

## 1. Executive Summary

| Cohort | Sample (`n`) | Actual Mean FPTS | LSTM MAE / RMSE | LSTM `r` | RNN MAE / RMSE | RNN `r` | H2H Close Wins (LSTM – RNN – Tie) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Active & Played** | **216** | **7.45** | **4.50** / **6.58** | **0.6107** | 4.57 / 6.64 | 0.5939 | **114** – 95 – 7 |
| **Full Sunday Slate** | **286** | **5.72** | **4.12** / 6.34 | **0.6109** | 4.13 / **6.27** | 0.6093 | **134** – 117 – 35 |

- **LSTM Won Sunday Overall:** Across the `216` active players who logged stats on Sunday, **LSTM** outperformed **SimpleRNN** on **FPTS MAE (`4.50` vs. `4.57`)**, **RMSE (`6.58` vs. `6.64`)**, **Pearson correlation (`r = 0.6107` vs. `0.5939`)**, and **head-to-head proximity (`114–95–7`)**.
- **By Position (`Active & Played`):**
  - **QB (`n = 18`) — Split (SimpleRNN MAE, LSTM H2H/`r`):** **SimpleRNN** had lower FPTS MAE (`9.26` vs. `9.84`) and passing yards MAE (`96.88` vs. `101.84`), while **LSTM** won more player-by-player FPTS matchups (`11–7`) and had positive passing yards correlation (`0.1428` vs. `0.0886`).
  - **RB (`n = 57`) — LSTM won clearly:** `3.81` vs. `4.04` FPTS MAE (`r = 0.7507` vs. `0.7258`, `33–23–1` H2H).
  - **WR (`n = 87`) — LSTM won:** `4.87` vs. `4.91` FPTS MAE (`24.68` vs. `25.56` receiving yards MAE, `45–37–5` H2H on yards, `targets` `r = 0.7759` LSTM / `0.7879` RNN).
  - **TE (`n = 54`) — LSTM won cleanly:** `2.85` vs. `3.03` FPTS MAE (`11.81` vs. `12.87` receiving yards MAE, `29–23–2` FPTS H2H).
- **Pre-Game DNP & Rest Signal Validated:**
  - `DNP (Practice)` (`0.60x`, `n = 30`): **21 / 30 (`70%`) sat out Sunday**; `0.60x` scaling slashed FPTS MAE (**LSTM:** `7.18 -> 4.69`; **RNN:** `7.09 -> 4.32`).
  - `Active (Rest)` (`1.00x`, `n = 9`): **8 / 9 (`89%`) played Sunday**, averaging **`15.68` FPTS** (vs. `17.01` LSTM / `16.55` RNN).

---

## 2. Positional & Per-Stat Accuracy

### 2A. Active & Played Cohort (`n = 216`)

| Pos | `n` | Stat | Actual Mean | LSTM Mean | LSTM MAE | LSTM RMSE | LSTM Bias | LSTM `r` | RNN Mean | RNN MAE | RNN RMSE | RNN Bias | RNN `r` |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **QB** | 18 | **PPR FPTS (Pass)** | **12.99** | 14.24 | 9.84 | 11.85 | +1.26 | **0.0824** | 13.96 | **9.26** | **11.40** | +0.97 | -0.0783 |
| QB | 18 | `completions` | 17.39 | 19.94 | 7.01 | **9.88** | +2.55 | **0.1799** | 19.76 | **6.09** | 10.29 | +2.37 | 0.0751 |
| QB | 18 | `attempts` | 28.22 | 30.98 | 9.70 | **14.05** | +2.76 | **0.2699** | 30.11 | **8.56** | 14.14 | +1.88 | 0.2278 |
| QB | 18 | `passing_yards` | 216.39 | 237.33 | 101.84 | 135.23 | +20.94 | **0.1428** | 225.82 | **96.88** | **132.91** | +9.43 | 0.0886 |
| QB | 18 | `passing_tds` | 1.44 | 1.68 | 1.43 | 1.82 | +0.24 | **0.0312** | 1.60 | **1.34** | **1.62** | +0.16 | -0.1162 |
| QB | 18 | `passing_interceptions` | 0.72 | 0.99 | 0.89 | 1.12 | +0.27 | -0.0169 | 0.73 | **0.77** | **1.06** | +0.01 | **0.0589** |
| **RB** | 57 | **PPR FPTS** | **7.22** | 7.77 | **3.81** | **5.51** | +0.55 | **0.7507** | 7.97 | 4.04 | 5.72 | +0.75 | 0.7258 |
| RB | 57 | `carries` | 8.42 | 7.70 | 3.81 | 5.62 | -0.72 | 0.7320 | 8.06 | **3.49** | **5.38** | -0.36 | **0.7575** |
| RB | 57 | `rushing_yards` | 32.84 | 31.09 | **22.06** | **32.29** | -1.75 | **0.5396** | 31.68 | 22.22 | 33.59 | -1.16 | 0.5165 |
| RB | 57 | `rushing_tds` | 0.18 | 0.31 | **0.27** | 0.51 | +0.13 | 0.4121 | 0.31 | 0.29 | **0.50** | +0.14 | **0.4126** |
| RB | 57 | `receptions` | 1.30 | 1.39 | **0.84** | **1.29** | +0.09 | **0.6252** | 1.50 | 0.90 | 1.40 | +0.20 | 0.5796 |
| RB | 57 | `receiving_yards` | 11.61 | 10.26 | **8.95** | **14.08** | -1.35 | **0.6394** | 10.42 | 9.64 | 15.75 | -1.20 | 0.5261 |
| RB | 57 | `receiving_tds` | 0.07 | 0.07 | 0.10 | **0.23** | 0.00 | **0.4553** | 0.07 | 0.10 | 0.24 | 0.00 | 0.3553 |
| **WR** | 87 | **PPR FPTS** | **8.27** | 6.71 | **4.87** | **6.93** | -1.56 | **0.6272** | 6.82 | 4.91 | 7.05 | -1.45 | 0.6087 |
| WR | 87 | `targets` | 4.41 | 4.08 | 1.72 | 2.53 | -0.33 | 0.7759 | 4.16 | **1.66** | **2.46** | -0.25 | **0.7879** |
| WR | 87 | `receptions` | 2.76 | 2.42 | 1.31 | 1.78 | -0.34 | 0.7434 | 2.47 | **1.20** | **1.63** | -0.29 | **0.7885** |
| WR | 87 | `receiving_yards` | 39.95 | 30.64 | **24.68** | **36.98** | -9.31 | **0.6051** | 31.79 | 25.56 | 38.48 | -8.16 | 0.5520 |
| WR | 87 | `receiving_tds` | 0.25 | 0.20 | **0.32** | **0.52** | -0.05 | **0.1840** | 0.20 | 0.34 | 0.56 | -0.06 | 0.0615 |
| **TE** | 54 | **PPR FPTS** | **4.52** | 4.87 | **2.85** | **4.13** | +0.35 | **0.6433** | 4.85 | 3.03 | 4.26 | +0.33 | 0.6125 |
| TE | 54 | `targets` | 2.43 | 2.75 | 1.46 | **1.98** | +0.33 | **0.6654** | 2.71 | **1.44** | 2.01 | +0.28 | 0.6541 |
| TE | 54 | `receptions` | 1.57 | 1.95 | **1.12** | **1.65** | +0.37 | **0.5560** | 1.92 | 1.23 | 1.70 | +0.35 | 0.5235 |
| TE | 54 | `receiving_yards` | 18.33 | 19.41 | **11.81** | 18.13 | +1.08 | 0.5991 | 19.62 | 12.87 | **17.90** | +1.28 | **0.6009** |
| TE | 54 | `receiving_tds` | 0.19 | 0.16 | **0.24** | **0.39** | -0.02 | **0.2599** | 0.16 | 0.25 | 0.40 | -0.02 | 0.2047 |

### 2B. Full Sunday Predicted Slate (`n = 286`, including pre-game IR & non-playing depth players)

| Pos | `n` | Headline Stat | Actual Mean FPTS | LSTM FPTS MAE (`r`) | RNN FPTS MAE (`r`) | Headline LSTM MAE (`r`) | Headline RNN MAE (`r`) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **QB** | 25 | `passing_yards` | 9.35 | 8.35 (**0.3502**) | **7.65** (0.3360) | 91.54 (**0.5349**) | **87.05** (0.5223) |
| **RB** | 74 | `rushing_yards` | 5.80 | **3.65** (**0.7189**) | 3.79 (0.7064) | **18.95** (**0.5868**) | 19.15 (0.5647) |
| **WR** | 119 | `receiving_yards` | 6.12 | **4.42** (**0.6050**) | **4.42** (0.6047) | **22.05** (**0.5838**) | 22.64 (0.5565) |
| **TE** | 68 | `receiving_yards` | 3.59 | **2.57** (**0.6650**) | 2.69 (0.6422) | **10.63** (0.6220) | 11.57 (**0.6222**) |

---

## 3. Pre-Game Injury, DNP & Rest-Day Audit

- **Zeroed Players (`IR / Reserve` `0.00x`, `n = 24`):**
  - `21 / 24` did not appear in Sunday stats.
  - `3` players who were listed on Friday's `IR / Reserve` were activated in time for Sunday's games and logged stats ("false zeros" in a 2-day-early forecast): **RJ Harvey** (`DEN RB`: `17` rush yds, `17.6` PPR FPTS), **Dyami Brown** (`WAS WR`: `35` rec yds, `4.5` PPR FPTS), and **Romeo Doubs** (`NE WR`: `29` rec yds, `3.9` PPR FPTS).
- **Scaled Injury-Report Players (`0.60x` / `0.88x`, `n = 59`):**
  - Overall across all `59` players (`35` played, `24` sat out), availability scaling cut FPTS MAE significantly (**LSTM:** `5.55 -> 4.58`; **SimpleRNN:** `5.95 -> 4.77`).
  - Splitting `DNP (Practice)` from `Limited` worked as intended: **70% of `DNP (Practice)` players sat out Sunday** (lowering MAE from `~7.1` to `~4.5`), whereas **90% of `Limited` players played** (averaging `10.21` FPTS).

| Status | Multiplier | Total (`n`) | Played / DNP | Actual Mean FPTS | LSTM Scaled vs. Unscaled MAE | RNN Scaled vs. Unscaled MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `DNP (Practice)` | `0.60x` | 30 | 9 / 21 | 2.77 | **4.69** vs. 7.18 | **4.32** vs. 7.09 |
| `Limited` | `0.88x` | 29 | 26 / 3 | 10.21 | 4.46 vs. **3.87** | 5.25 vs. **4.77** |

- **Veteran Rest-Day Rule (`Active (Rest)` `1.00x`, `n = 9`):**
  - **8 / 9 (`89%`) played on Sunday**, averaging **`15.68` actual FPTS** (`LSTM mean: 17.01`, `RNN mean: 16.55`), including **Justin Jefferson** (`40.9` FPTS), **Christian McCaffrey** (`24.8`), **Keenan Allen** (`22.9`), **Bijan Robinson** (`15.2`), **Chuba Hubbard** (`13.2`), and **Tony Pollard** (`11.7`). Only **Courtland Sutton** (`DEN WR`) sat out (`0.0`).

---

## 4. Sunday Positional Leaderboards (Actual vs. Predicted)

### Quarterbacks (Top 8 by Actual Passing FPTS)

| Player | Team | Opp | Pass Yds (Act / LSTM / RNN) | Pass TD (Act / LSTM / RNN) | FPTS (Act / LSTM / RNN) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Brock Purdy** | SF | @ NYG | **308** / 134.1 / 180.7 | **4** / 2.81 / 1.67 | **28.32** / 13.33 / 11.93 |
| **Jordan Love** | GB | @ NO | **344** / 351.8 / 273.8 | **3** / 2.38 / 1.82 | **23.76** / 22.79 / 17.09 |
| **Bo Nix** | DEN | vs MIA | **258** / 157.1 / 140.0 | **3** / 1.19 / 1.09 | **22.32** / 10.94 / 9.68 |
| **Caleb Williams** | CHI | vs JAX | **234** / 233.3 / 230.0 | **3** / 1.27 / 1.52 | **21.36** / 9.83 / 9.84 |
| **Kirk Cousins** | MIN | vs CAR | **382** / 202.1 / 220.0 | **2** / 0.69 / 1.28 | **21.28** / 9.85 / 12.54 |
| **Cam Ward** | TEN | vs WAS | **285** / 200.8 / 208.3 | **2** / 0.77 / 1.61 | **19.40** / 8.33 / 13.33 |
| **Bryce Young** | CAR | @ MIN | **255** / 178.0 / 168.5 | **2** / 0.56 / 0.48 | **18.20** / 7.72 / 7.40 |
| **Josh Allen** | BUF | @ NE | **217** / 283.6 / 258.1 | **2** / 1.86 / 1.96 | **14.68** / 17.18 / 17.80 |

### Running Backs (Top 10 by Actual PPR FPTS)

| Player | Team | Opp | Rush Yds (Act / LSTM / RNN) | Rec Yds (Act / LSTM / RNN) | FPTS (Act / LSTM / RNN) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Christian McCaffrey** | SF | @ NYG | **95** / 68.3 / 65.9 | **43** / 50.2 / 57.8 | **24.80** / 28.63 / 25.07 |
| **Saquon Barkley** | PHI | @ ARI | **100** / 50.8 / 41.3 | **8** / 12.0 / 10.0 | **23.80** / 13.18 / 12.63 |
| **Jahmyr Gibbs** | DET | @ ATL | **34** / 138.6 / 130.6 | **91** / 44.9 / 35.1 | **23.50** / 30.66 / 28.78 |
| **Tyler Allgeier** | ARI | vs PHI | **141** / 45.2 / 23.0 | **7** / 8.4 / 16.2 | **21.80** / 7.74 / 7.29 |
| **Bucky Irving** | TB | vs LAC | **85** / 148.1 / 160.0 | **33** / 17.5 / 17.1 | **20.80** / 36.44 / 37.33 |
| **Aaron Jones Sr.** | MIN | vs CAR | **56** / 49.1 / 54.0 | **32** / 5.8 / 4.5 | **16.80** / 10.40 / 10.33 |
| **Jonah Coleman** | DEN | vs MIA | **90** / 41.9 / 42.7 | **3** / 27.3 / 34.4 | **16.30** / 16.41 / 20.69 |
| **Rhamondre Stevenson** | NE | vs BUF | **92** / 49.7 / 46.4 | **24** / 30.3 / 26.0 | **15.60** / 15.29 / 15.09 |
| **Bijan Robinson** | ATL | vs DET | **18** / 66.1 / 71.4 | **74** / 27.0 / 16.7 | **15.20** / 14.26 / 12.42 |
| **James Cook III** | BUF | @ NE | **53** / 68.6 / 65.2 | **10** / 15.0 / 20.7 | **14.30** / 14.04 / 14.07 |

### Wide Receivers (Top 10 by Actual PPR FPTS)

| Player | Team | Opp | Rec (Act / LSTM / RNN) | Rec Yds (Act / LSTM / RNN) | FPTS (Act / LSTM / RNN) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Justin Jefferson** | MIN | vs CAR | **13** / 8.73 / 8.36 | **219** / 54.5 / 58.0 | **40.90** / 18.74 / 17.58 |
| **Pat Bryant** | DEN | vs MIA | **8** / 2.39 / 4.99 | **115** / 32.8 / 60.6 | **31.50** / 8.73 / 12.73 |
| **Carnell Tate** | TEN | vs WAS | **6** / 3.96 / 3.93 | **187** / 55.6 / 38.7 | **30.70** / 14.56 / 11.88 |
| **Rome Odunze** | CHI | vs JAX | **5** / 4.37 / 4.62 | **129** / 60.6 / 64.1 | **29.90** / 11.69 / 11.87 |
| **Ja'Marr Chase** | CIN | @ CLE | **12** / 7.42 / 6.97 | **172** / 118.5 / 118.5 | **29.20** / 24.73 / 26.32 |
| **Matthew Golden** | GB | @ NO | **6** / 6.96 / 6.61 | **136** / 109.6 / 73.0 | **25.60** / 21.88 / 17.39 |
| **Keenan Allen** | SF | @ NYG | **7** / 3.74 / 3.35 | **99** / 33.7 / 30.2 | **22.90** / 7.23 / 6.49 |
| **Drake London** | ATL | vs DET | **8** / 5.47 / 5.96 | **88** / 66.1 / 84.7 | **22.80** / 13.58 / 16.53 |
| **Tetairoa McMillan** | CAR | @ MIN | **5** / 3.14 / 2.60 | **94** / 32.6 / 29.4 | **20.40** / 7.00 / 5.54 |
| **Christian Watson** | GB | @ NO | **4** / 4.66 / 4.00 | **103** / 94.8 / 79.8 | **20.30** / 18.82 / 15.22 |

### Tight Ends (Top 8 by Actual PPR FPTS)

| Player | Team | Opp | Rec (Act / LSTM / RNN) | Rec Yds (Act / LSTM / RNN) | FPTS (Act / LSTM / RNN) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Isaiah Likely** | NYG | vs SF | **7** / 7.06 / 6.17 | **57** / 69.8 / 66.5 | **18.70** / 19.50 / 17.50 |
| **Trey McBride** | ARI | vs PHI | **3** / 6.64 / 6.44 | **64** / 60.7 / 57.1 | **15.40** / 14.87 / 14.19 |
| **George Kittle** | SF | @ NYG | **3** / 5.28 / 5.22 | **58** / 55.5 / 46.8 | **14.80** / 12.39 / 12.00 |
| **Eli Raridon** | NE | vs BUF | **2** / 2.46 / 1.54 | **61** / 35.6 / 28.0 | **14.10** / 8.18 / 5.72 |
| **Dalton Kincaid** | BUF | @ NE | **4** / 4.27 / 4.78 | **41** / 34.0 / 56.7 | **14.10** / 8.15 / 10.93 |
| **Pat Freiermuth** | PIT | vs HOU | **4** / 1.49 / 1.17 | **28** / 15.9 / 12.1 | **12.80** / 4.88 / 3.33 |
| **Darren Waller** | CAR | @ MIN | **3** / 1.84 / 1.00 | **31** / 31.7 / 24.2 | **12.10** / 6.63 / 4.56 |
| **Hunter Henry** | NE | vs BUF | **2** / 3.06 / 3.48 | **33** / 33.6 / 39.5 | **11.30** / 8.10 / 9.59 |

---

## 5. Best Hits & Biggest Misses (Active Starters)

### Top 8 Best Hits (Active Starters with `Actual FPTS >= 8.0`)
| Player | Pos / Team | Game | Status | Actual FPTS | LSTM (Err) | RNN (Err) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **T.J. Hockenson** | TE (MIN) | `CAR @ MIN` | Active | 10.80 | **10.87 (`+0.07`)** | **10.90 (`+0.10`)** |
| **James Cook III** | RB (BUF) | `BUF @ NE` | DNP (`0.60x`) | 14.30 | 14.04 (`-0.26`) | **14.07 (`-0.23`)** |
| **Rhamondre Stevenson** | RB (NE) | `BUF @ NE` | Active | 15.60 | **15.29 (`-0.31`)** | 15.09 (`-0.51`) |
| **Quinshon Judkins** | RB (CLE) | `CIN @ CLE` | Active | 10.40 | **9.78 (`-0.62`)** | 9.46 (`-0.94`) |
| **Trey McBride** | TE (ARI) | `PHI @ ARI` | Active | 15.40 | **14.87 (`-0.53`)** | 14.19 (`-1.21`) |
| **J.J. McCarthy** | QB (NYG) | `SF @ NYG` | Active | 13.52 | **13.33 (`-0.19`)** | 11.72 (`-1.80`) |
| **Isaiah Likely** | TE (NYG) | `SF @ NYG` | Active | 18.70 | **19.50 (`+0.80`)** | 17.50 (`-1.20`) |
| **Mack Hollins** | WR (NE) | `BUF @ NE` | Limited (`0.88x`) | 9.20 | 7.52 (`-1.68`) | **9.98 (`+0.79`)** |

### Top 8 Biggest Misses (Blowups & Zero/Exit Games)
| Player | Pos / Team | Game | Actual FPTS | LSTM (Err) | RNN (Err) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Justin Jefferson** | WR (MIN) | `CAR @ MIN` | 40.90 | 18.74 (`-22.16`) | 17.58 (`-23.32`) |
| **Trevor Lawrence** | QB (JAX) | `JAX @ CHI` | -0.04 | 20.43 (`+20.47`) | 21.42 (`+21.46`) |
| **Pat Bryant** | WR (DEN) | `MIA @ DEN` | 31.50 | 8.73 (`-22.77`) | 12.73 (`-18.77`) |
| **Jayden Daniels** | QB (WAS) | `WAS @ TEN` | 0.00 | 18.12 (`+18.12`) | 18.79 (`+18.79`) |
| **Rome Odunze** | WR (CHI) | `JAX @ CHI` | 29.90 | 11.69 (`-18.21`) | 11.87 (`-18.03`) |
| **Carnell Tate** | WR (TEN) | `WAS @ TEN` | 30.70 | 14.56 (`-16.14`) | 11.88 (`-18.82`) |
| **Bucky Irving** | RB (TB) | `LAC @ TB` | 20.80 | 36.44 (`+15.64`) | 37.33 (`+16.53`) |
| **Keenan Allen** | WR (SF) | `SF @ NYG` | 22.90 | 7.23 (`-15.67`) | 6.49 (`-16.41`) |

---

## 6. Game-by-Game Accuracy (All 12 Sunday Games)

| Matchup | Final Score | Active Played | LSTM FPTS MAE | RNN FPTS MAE | Top Actual Performer vs. Projections |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `DET @ ATL` | **DET 20** – ATL 12 | 21 | 4.40 | **4.23** | Jahmyr Gibbs (DET RB: 23.5 act vs 30.7 LSTM / 28.8 RNN) |
| `JAX @ CHI` | JAX 9 – **CHI 27** | 17 | **7.17** | 7.32 | Rome Odunze (CHI WR: 29.9 act vs 11.7 LSTM / 11.9 RNN) |
| `CIN @ CLE` | CIN 10 – **CLE 27** | 19 | 3.22 | **3.04** | Ja'Marr Chase (CIN WR: 29.2 act vs 24.7 LSTM / 26.3 RNN) |
| `GB @ NO` | **GB 33** – NO 20 | 18 | **3.97** | 4.81 | Matthew Golden (GB WR: 25.6 act vs 21.9 LSTM / 17.4 RNN) |
| `SF @ NYG` | **SF 33** – NYG 23 | 18 | **4.79** | 4.93 | Brock Purdy (SF QB: 28.3 act vs 13.3 LSTM / 11.9 RNN) |
| `LAC @ TB` | LAC 12 – **TB 20** | 18 | 4.05 | **3.66** | Bucky Irving (TB RB: 20.8 act vs 36.4 LSTM / 37.3 RNN) |
| `WAS @ TEN` | WAS 20 – **TEN 27** | 16 | 7.27 | **7.18** | Carnell Tate (TEN WR: 30.7 act vs 14.6 LSTM / 11.9 RNN) |
| `PHI @ ARI` | PHI 38 – **ARI 39** | 11 | **4.71** | 4.80 | Saquon Barkley (PHI RB: 23.8 act vs 13.2 LSTM / 12.6 RNN) |
| `MIA @ DEN` | MIA 10 – **DEN 41** | 19 | **3.75** | 4.21 | Pat Bryant (DEN WR: 31.5 act vs 8.7 LSTM / 12.7 RNN) |
| `CAR @ MIN` | CAR 17 – **MIN 30** | 21 | **4.52** | 4.57 | Justin Jefferson (MIN WR: 40.9 act vs 18.7 LSTM / 17.6 RNN) |
| `BUF @ NE` | BUF 24 – **NE 26** | 20 | 2.91 | **2.85** | Khalil Shakir (BUF WR: 20.0 act vs 11.3 LSTM / 11.7 RNN) |
| `HOU @ PIT` | HOU 10 – **PIT 13** | 18 | **4.07** | 4.17 | Pat Freiermuth (PIT TE: 12.8 act vs 4.9 LSTM / 3.3 RNN) |
