# 2026 NFL Week 12 Backtest: LSTM vs. SimpleRNN vs. Actuals

Leak-free Week 12 retrospective evaluation across all **16 NFL games** (Nov 25–Nov 30, 2026) and **375 depth-chart skill players** (`QB: 34`, `RB: 95`, `WR: 157`, `TE: 89`). Both models were trained strictly on `week <= 11` game logs (`time_steps=4`), scaled by Week 11 opponent defensive multipliers, and adjusted using Week 12 roster/injury availability.

> [!NOTE]
> **Evaluation Cohorts & Scoring Conventions**
> - **Primary Cohort (`Active & Played`, `n = 287`):** Players with `Availability_Mult > 0` who appeared in Week 12 `nflreadpy` `player_stats`. This avoids inflating accuracy metrics with `0 vs. 0` inactive players.
> - **Gameday Inactives in Historical `rosters_weekly`:** Because Week 12 is completed, `load_rosters_weekly` includes gameday inactive designations (`INA`, `27` players) announced ~90 minutes prior to kickoff alongside `IR / Reserve` (`29`) and `Not Active` (`3`).
> - **Apples-to-Apples PPR FPTS:** Fantasy points are computed strictly from each position's predicted stat columns (`QB` excludes rushing stats; `RB` includes rushing + receiving; `WR`/`TE` include receptions + receiving yards + receiving TDs).

---

## 1. Executive Summary

| Cohort | Sample (`n`) | Actual Mean FPTS | LSTM MAE / RMSE | LSTM `r` | RNN MAE / RMSE | RNN `r` | H2H Close Wins (LSTM – RNN – Tie) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Active & Played** | **287** | **7.57** | **5.01** / 7.81 | 0.4922 | 5.03 / **7.59** | **0.5227** | **147** – 132 – 8 |
| **Full Predicted Slate** | **375** | **5.80** | **4.04** / 6.96 | 0.5633 | 4.06 / **6.76** | **0.5906** | **160** – 144 – 71 |

- **Overall Toss-Up with Distinct Positional Strengths:** Across the `287` active players who recorded stats, **LSTM** held a marginal edge in **FPTS MAE (`5.01` vs. `5.03`)** and **head-to-head proximity (`147` vs. `132` wins)**, while **SimpleRNN** delivered lower **RMSE (`7.59` vs. `7.81`)**, smaller negative bias (`-0.52` vs. `-0.73`), and higher **rank correlation (`r = 0.5227` vs. `0.4922`)**.
- **By Position (`Active & Played`):**
  - **QB (`n = 24`):** **SimpleRNN clearly outperformed LSTM** (`6.40` vs. `7.00` FPTS MAE; `77.55` vs. `86.46` passing yards MAE; `13–11` H2H).
  - **RB (`n = 76`):** **LSTM won** (`5.64` vs. `5.71` FPTS MAE; `24.53` vs. `25.40` rushing yards MAE; `42–33–1` H2H), with both models showing strong volume correlation on `carries` (`r = 0.7281` LSTM / `0.7113` RNN).
  - **WR (`n = 121`):** **LSTM won** (`4.83` vs. `4.98` FPTS MAE; `24.39` vs. `25.45` receiving yards MAE; `63–54–4` H2H), backed by `r = 0.6903` correlation on `targets`.
  - **TE (`n = 66`):** **Split verdict** — **SimpleRNN** edged FPTS MAE (`3.85` vs. `3.92`) and receiving yards H2H (`37–24–5`), whereas **LSTM** had lower receiving yards MAE (`15.72` vs. `16.45`, `r = 0.4515` vs. `0.4019`).
- **Injury Filter Validation:** Every single player zeroed out (`59 / 59`) recorded `0` stats (`0` false zeros), and scaling reduced FPTS MAE for both models across the `17` `Questionable` / `Limited` / `DNP (Practice)` players (LSTM `3.05 -> 2.85`, SimpleRNN `2.75 -> 2.49`).

---

## 2. Positional & Per-Stat Accuracy

### 2A. Active & Played Cohort (`n = 287`)

| Pos | `n` | Stat | Actual Mean | LSTM Mean | LSTM MAE | LSTM RMSE | LSTM Bias | LSTM `r` | RNN Mean | RNN MAE | RNN RMSE | RNN Bias | RNN `r` |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **QB** | 24 | **PPR FPTS (Pass)** | **10.73** | 12.35 | 7.00 | 9.23 | +1.62 | 0.1173 | 11.96 | **6.40** | **7.91** | +1.23 | **0.1834** |
| QB | 24 | `completions` | 18.92 | 19.77 | 6.85 | 9.14 | +0.85 | 0.1241 | 19.01 | **5.89** | **7.57** | +0.09 | **0.2509** |
| QB | 24 | `attempts` | 29.42 | 31.73 | 9.97 | 12.34 | +2.31 | 0.2189 | 30.11 | **8.56** | **10.62** | +0.69 | **0.3247** |
| QB | 24 | `passing_yards` | 222.42 | 223.24 | 86.46 | 107.40 | +0.82 | 0.1647 | 207.79 | **77.55** | **95.10** | -14.63 | **0.2236** |
| QB | 24 | `passing_tds` | 0.88 | 1.22 | 0.87 | 1.26 | +0.34 | **0.1394** | 1.25 | **0.82** | **1.14** | +0.37 | 0.0621 |
| QB | 24 | `passing_interceptions` | 0.83 | 0.72 | 0.90 | 1.10 | -0.11 | 0.0738 | 0.67 | **0.83** | **0.98** | -0.16 | **0.1629** |
| **RB** | 76 | **PPR FPTS** | **10.00** | 7.51 | **5.64** | 9.11 | -2.49 | 0.6296 | 8.00 | 5.71 | **8.84** | -2.00 | **0.6429** |
| RB | 76 | `carries` | 9.37 | 8.45 | **4.00** | **5.88** | -0.92 | **0.7281** | 8.17 | 4.18 | 6.10 | -1.20 | 0.7113 |
| RB | 76 | `rushing_yards` | 41.14 | 33.10 | **24.53** | **39.04** | -8.04 | **0.6144** | 34.41 | 25.40 | 39.29 | -6.74 | 0.6062 |
| RB | 76 | `rushing_tds` | 0.42 | 0.25 | **0.43** | **0.80** | -0.17 | **0.3468** | 0.29 | 0.45 | 0.81 | -0.13 | 0.3282 |
| RB | 76 | `receptions` | 1.72 | 1.43 | 1.24 | **1.77** | -0.30 | 0.4769 | 1.47 | **1.23** | 1.82 | -0.26 | **0.4803** |
| RB | 76 | `receiving_yards` | 13.18 | 10.07 | 10.63 | 16.50 | -3.12 | 0.4115 | 10.02 | **10.23** | **16.27** | -3.16 | **0.4624** |
| RB | 76 | `receiving_tds` | 0.05 | 0.05 | **0.09** | 0.23 | -0.01 | 0.1362 | 0.06 | 0.10 | **0.22** | +0.01 | **0.2153** |
| **WR** | 121 | **PPR FPTS** | **6.97** | 6.21 | **4.83** | 7.52 | -0.76 | 0.4479 | 6.50 | 4.98 | **7.47** | -0.47 | **0.4503** |
| WR | 121 | `targets` | 3.96 | 3.98 | **2.03** | **2.65** | +0.02 | **0.6903** | 4.00 | 2.09 | 2.70 | +0.04 | 0.6752 |
| WR | 121 | `receptions` | 2.42 | 2.40 | **1.51** | **2.19** | -0.03 | 0.5554 | 2.45 | 1.57 | 2.20 | +0.03 | **0.5555** |
| WR | 121 | `receiving_yards` | 35.55 | 28.60 | **24.39** | **38.08** | -6.96 | **0.4834** | 30.15 | 25.45 | 38.72 | -5.40 | 0.4609 |
| WR | 121 | `receiving_tds` | 0.17 | 0.16 | **0.28** | 0.49 | -0.01 | -0.0140 | 0.17 | 0.29 | 0.49 | +0.01 | -0.0345 |
| **TE** | 66 | **PPR FPTS** | **4.75** | 5.23 | 3.92 | **5.93** | +0.49 | 0.3570 | 5.20 | **3.85** | 5.97 | +0.46 | **0.3629** |
| TE | 66 | `targets` | 2.97 | 3.11 | 1.65 | 2.53 | +0.14 | 0.4996 | 3.07 | **1.61** | **2.52** | +0.10 | **0.5070** |
| TE | 66 | `receptions` | 2.00 | 2.16 | 1.47 | 2.19 | +0.16 | 0.3708 | 2.16 | **1.43** | **2.10** | +0.16 | **0.4092** |
| TE | 66 | `receiving_yards` | 20.18 | 20.89 | **15.72** | **22.46** | +0.70 | **0.4515** | 22.10 | 16.45 | 24.64 | +1.92 | 0.4019 |
| TE | 66 | `receiving_tds` | 0.12 | 0.16 | 0.23 | 0.42 | +0.04 | 0.0696 | 0.14 | **0.21** | **0.41** | +0.02 | **0.0721** |

### 2B. Full Predicted Slate Summary (`n = 375`, including inactive & non-playing depth players)

| Pos | `n` | Headline Stat | Actual Mean FPTS | LSTM FPTS MAE (`r`) | RNN FPTS MAE (`r`) | Headline LSTM MAE (`r`) | Headline RNN MAE (`r`) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **QB** | 34 | `passing_yards` | 7.57 | 5.46 (0.4564) | **4.91** (**0.5435**) | 67.32 (0.6821) | **59.85** (**0.7343**) |
| **RB** | 95 | `rushing_yards` | 8.00 | **4.51** (0.6896) | 4.57 (**0.6996**) | **19.62** (**0.6726**) | 20.32 (0.6634) |
| **WR** | 157 | `receiving_yards` | 5.37 | **3.93** (0.5224) | 4.08 (**0.5239**) | **19.69** (**0.5490**) | 20.61 (0.5310) |
| **TE** | 89 | `receiving_yards` | 3.52 | 3.18 (**0.4475**) | **3.16** (0.4462) | **12.63** (**0.5321**) | 13.18 (0.4888) |

---

## 3. Injury & DNP Availability Audit

- **Zeroed Players (`Availability_Mult = 0.00`, `n = 59`):**
  - Breakdown: `IR / Reserve` (`29`), `Inactive` (`27`), `Not Active` (`3`).
  - Result: **59 / 59 (`100%`) did not appear in Week 12 `player_stats`** and logged `0` stats (`0` false zeros).
- **Scaled Players (`0.00 < Availability_Mult < 1.00`, `n = 17`):**
  - `16` played and `1` (`Questionable`) did not record stats.
  - Applying availability scaling **reduced FPTS MAE** overall across all `17` players (**LSTM:** `3.05 -> 2.85`, **SimpleRNN:** `2.75 -> 2.49`) and across the `16` who played (**LSTM:** `3.24 -> 3.02`, **SimpleRNN:** `2.92 -> 2.64`).

| Status | Multiplier | Total (`n`) | Played / DNP | Actual Mean FPTS | LSTM Scaled vs. Unscaled MAE | RNN Scaled vs. Unscaled MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Questionable` | `0.85x` | 8 | 7 / 1 | 2.69 | **1.81** vs. 2.23 | **1.51** vs. 1.91 |
| `Limited` | `0.88x` | 6 | 6 / 0 | 5.52 | **4.50** vs. 4.53 | 4.09 vs. **4.08** |
| `Questionable (DNP)` | `0.65x` | 2 | 2 / 0 | 0.00 | **1.43** vs. 2.21 | **1.14** vs. 1.76 |
| `DNP (Practice)` | `0.60x` | 1 | 1 / 0 | 13.60 | 4.03 vs. **2.36** | **3.38** vs. 3.43 |

---

## 4. Week 12 Positional Leaderboards (Actual vs. Predicted)

### Quarterbacks (Top 8 by Actual Passing FPTS)

| Player | Team | Opp | Pass Yds (Act / LSTM / RNN) | Pass TD (Act / LSTM / RNN) | FPTS (Act / LSTM / RNN) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **C.J. Stroud** | HOU | vs BAL | **346** / 269.6 / 262.4 | **2** / 2.23 / 2.28 | **21.84** / 19.00 / 18.96 |
| **Caleb Williams** | CHI | @ DET | **345** / 259.6 / 202.6 | **2** / 2.25 / 1.12 | **21.80** / 16.44 / 9.96 |
| **Bryce Young** | CAR | @ TB | **304** / 203.2 / 232.2 | **2** / 1.26 / 1.18 | **20.16** / 7.87 / 11.41 |
| **Dak Prescott** | DAL | vs PHI | **291** / 278.7 / 237.0 | **2** / 1.08 / 1.43 | **17.64** / 14.19 / 14.68 |
| **Deshaun Watson** | CLE | vs LV | **270** / 356.5 / 219.0 | **1** / 0.06 / 0.81 | **14.80** / 14.04 / 12.00 |
| **Jared Goff** | DET | vs CHI | **313** / 166.9 / 200.9 | **1** / 0.00 / 1.02 | **14.52** / 5.88 / 11.11 |
| **Cam Ward** | TEN | @ JAX | **253** / 164.3 / 173.6 | **1** / 0.63 / 0.10 | **14.12** / 5.47 / 3.62 |
| **Jacoby Brissett** | BAL | @ HOU | **251** / 290.4 / 278.8 | **1** / 1.32 / 1.38 | **14.04** / 16.02 / 15.89 |

### Running Backs (Top 10 by Actual PPR FPTS)

| Player | Team | Opp | Rush Yds (Act / LSTM / RNN) | Rec Yds (Act / LSTM / RNN) | FPTS (Act / LSTM / RNN) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Jahmyr Gibbs** | DET | vs CHI | **205** / 84.4 / 101.2 | **47** / 11.6 / 23.4 | **48.20** / 16.10 / 19.38 |
| **Chuba Hubbard** | CAR | @ TB | **198** / 51.2 / 65.6 | **22** / 29.8 / 29.1 | **44.00** / 14.84 / 15.54 |
| **Rhamondre Stevenson** | NE | @ LAC | **109** / 47.4 / 30.5 | **31** / 11.4 / 22.7 | **42.00** / 10.81 / 9.75 |
| **Javonte Williams** | DAL | vs PHI | **101** / 73.6 / 105.2 | **22** / 10.7 / 5.8 | **33.30** / 14.55 / 17.95 |
| **Jonathan Taylor** | IND | vs NYG | **133** / 40.5 / 55.0 | **46** / 15.5 / 19.4 | **32.90** / 8.35 / 11.32 |
| **Bucky Irving** | TB | vs CAR | **144** / 140.9 / 152.3 | **13** / 9.8 / 9.1 | **29.70** / 28.65 / 31.72 |
| **D'Andre Swift** | CHI | @ DET | **65** / 43.1 / 39.0 | **97** / 16.3 / 23.0 | **29.20** / 17.46 / 17.38 |
| **Blake Corum** | LA | vs GB | **184** / 49.0 / 69.4 | **21** / 11.3 / 16.3 | **28.50** / 15.07 / 19.05 |
| **Bijan Robinson** | ATL | @ MIN | **151** / 68.8 / 57.1 | **32** / 6.3 / 14.1 | **26.30** / 9.32 / 9.21 |
| **Chris Rodriguez Jr.** | JAX | vs TEN | **38** / 53.4 / 45.6 | **0** / 8.9 / 14.4 | **21.80** / 12.92 / 12.47 |

### Wide Receivers (Top 10 by Actual PPR FPTS)

| Player | Team | Opp | Rec (Act / LSTM / RNN) | Rec Yds (Act / LSTM / RNN) | FPTS (Act / LSTM / RNN) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DeVonta Smith** | PHI | @ DAL | **11** / 4.63 / 5.35 | **200** / 43.9 / 33.0 | **43.00** / 9.02 / 8.64 |
| **Jalen Coker** | CAR | @ TB | **6** / 1.10 / 1.15 | **162** / 15.9 / 16.3 | **28.20** / 4.31 / 3.32 |
| **Jaxon Smith-Njigba** | SEA | @ SF | **7** / 10.97 / 10.85 | **138** / 144.9 / 144.4 | **26.80** / 29.29 / 28.11 |
| **Rome Odunze** | CHI | @ DET | **6** / 3.87 / 4.19 | **87** / 63.1 / 64.5 | **26.70** / 10.60 / 10.64 |
| **Malachi Fields** | NYG | @ IND | **4** / 2.52 / 2.05 | **140** / 36.5 / 33.3 | **24.00** / 6.17 / 5.38 |
| **Carnell Tate** | TEN | @ JAX | **8** / 3.41 / 3.09 | **141** / 33.4 / 26.2 | **22.10** / 7.17 / 6.07 |
| **Zay Flowers** | BAL | @ HOU | **5** / 3.29 / 3.87 | **110** / 50.6 / 61.5 | **22.00** / 9.61 / 11.52 |
| **Amon-Ra St. Brown** | DET | vs CHI | **7** / 6.11 / 5.67 | **146** / 89.2 / 66.7 | **21.60** / 15.15 / 12.70 |
| **CeeDee Lamb** | DAL | vs PHI | **7** / 6.98 / 5.93 | **134** / 77.4 / 79.0 | **20.40** / 17.42 / 17.13 |
| **Emeka Egbuka** | TB | vs CAR | **7** / 3.96 / 5.52 | **74** / 32.6 / 32.0 | **20.40** / 8.36 / 10.40 |

### Tight Ends (Top 8 by Actual PPR FPTS)

| Player | Team | Opp | Rec (Act / LSTM / RNN) | Rec Yds (Act / LSTM / RNN) | FPTS (Act / LSTM / RNN) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Trey McBride** | ARI | vs WAS | **6** / 8.37 / 8.69 | **67** / 66.0 / 67.5 | **18.70** / 18.33 / 19.94 |
| **T.J. Hockenson** | MIN | vs ATL | **5** / 4.06 / 3.38 | **73** / 38.7 / 29.1 | **18.30** / 11.95 / 9.65 |
| **Michael Mayer** | LV | @ CLE | **5** / 3.01 / 2.97 | **73** / 31.5 / 34.6 | **18.30** / 6.40 / 6.43 |
| **Greg Dulcich** | MIA | vs NYJ | **7** / 1.96 / 1.84 | **48** / 22.6 / 25.9 | **17.80** / 4.22 / 4.43 |
| **Sam LaPorta** | DET | vs CHI | **4** / 1.77 / 1.88 | **44** / 27.6 / 33.9 | **14.40** / 4.95 / 6.65 |
| **George Kittle** | SF | vs SEA | **2** / 5.20 / 5.15 | **55** / 49.7 / 34.1 | **13.50** / 12.15 / 8.56 |
| **Tyler Warren** | IND | vs NYG | **6** / 2.31 / 2.65 | **63** / 15.2 / 19.9 | **12.30** / 4.25 / 4.70 |
| **Dalton Schultz** | HOU | vs BAL | **3** / 2.23 / 3.17 | **26** / 25.9 / 30.5 | **11.60** / 4.94 / 6.22 |

---

## 5. Best Hits & Biggest Misses (Active Starters)

### Top 8 Best Hits (Active Starters with `Actual FPTS >= 8.0`)
| Player | Pos / Team | Game | Actual FPTS | LSTM (Err) | RNN (Err) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Jakobi Meyers** | WR (JAX) | `TEN @ JAX` | 12.00 | 11.52 (`-0.48`) | **11.91 (`-0.09`)** |
| **J.J. McCarthy** | QB (NYG) | `NYG @ IND` | 12.72 | **12.98 (`+0.26`)** | 11.73 (`-0.99`) |
| **Travis Kelce** | TE (KC) | `KC @ BUF` | 11.10 | **10.89 (`-0.21`)** | 12.26 (`+1.16`) |
| **Trey McBride** | TE (ARI) | `WAS @ ARI` | 18.70 | **18.33 (`-0.37`)** | 19.94 (`+1.24`) |
| **KC Concepcion** | WR (CLE) | `LV @ CLE` | 11.20 | **11.47 (`+0.27`)** | 9.04 (`-2.16`) |
| **James Cook III** | RB (BUF) | `KC @ BUF` | 19.50 | 17.99 (`-1.51`) | **18.44 (`-1.06`)** |
| **Justice Hill** | RB (BAL) | `BAL @ HOU` | 14.50 | 16.13 (`+1.63`) | **15.90 (`+1.40`)** |
| **Bucky Irving** | RB (TB) | `CAR @ TB` | 29.70 | **28.65 (`-1.05`)** | 31.72 (`+2.02`) |

### Top 8 Biggest Misses (Outlier Blowups & Busts)
| Player | Pos / Team | Game | Actual FPTS | LSTM (Err) | RNN (Err) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DeVonta Smith** | WR (PHI) | `PHI @ DAL` | 43.00 | 9.02 (`-33.98`) | 8.64 (`-34.36`) |
| **Rhamondre Stevenson** | RB (NE) | `NE @ LAC` | 42.00 | 10.81 (`-31.19`) | 9.75 (`-32.25`) |
| **Jahmyr Gibbs** | RB (DET) | `CHI @ DET` | 48.20 | 16.10 (`-32.10`) | 19.38 (`-28.82`) |
| **Colston Loveland** | TE (CHI) | `CHI @ DET` | 1.50 | 29.88 (`+28.38`) | 33.20 (`+31.70`) |
| **Chuba Hubbard** | RB (CAR) | `CAR @ TB` | 44.00 | 14.84 (`-29.16`) | 15.54 (`-28.46`) |
| **Ja'Marr Chase** | WR (CIN) | `NO @ CIN` | 2.50 | 33.12 (`+30.62`) | 27.37 (`+24.87`) |
| **Jalen Coker** | WR (CAR) | `CAR @ TB` | 28.20 | 4.31 (`-23.89`) | 3.32 (`-24.88`) |
| **Jonathan Taylor** | RB (IND) | `NYG @ IND` | 32.90 | 8.35 (`-24.55`) | 11.32 (`-21.58`) |

---

## 6. Game-by-Game Accuracy (All 16 Week 12 Matchups)

| Matchup | Final Score | Active Played | LSTM FPTS MAE | RNN FPTS MAE | Top Actual Performer vs. Projections |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `GB @ LA` (Nov 25) | GB 13 – **LA 26** | 18 | 5.31 | **4.66** | Blake Corum (LA RB: 28.5 act vs 15.1 LSTM / 19.1 RNN) |
| `CHI @ DET` (Nov 26) | **CHI 39** – DET 35 | 21 | **8.06** | 8.31 | Jahmyr Gibbs (DET RB: 48.2 act vs 16.1 LSTM / 19.4 RNN) |
| `PHI @ DAL` (Nov 26) | **PHI 39** – DAL 38 | 13 | **7.60** | 7.94 | DeVonta Smith (PHI WR: 43.0 act vs 9.0 LSTM / 8.6 RNN) |
| `KC @ BUF` (Nov 26) | KC 10 – **BUF 13** | 21 | 3.37 | **3.34** | Emmett Johnson (KC RB: 19.6 act vs 17.1 LSTM / 22.3 RNN) |
| `DEN @ PIT` (Nov 27) | DEN 5 – **PIT 27** | 18 | **2.87** | 3.27 | Jonah Coleman (DEN RB: 15.2 act vs 15.6 LSTM / 22.4 RNN) |
| `NO @ CIN` (Nov 29) | NO 9 – **CIN 19** | 16 | 7.08 | **5.82** | Chris Olave (NO WR: 19.9 act vs 11.9 LSTM / 13.8 RNN) |
| `BAL @ HOU` (Nov 29) | BAL 23 – **HOU 26** | 19 | **3.77** | 3.87 | Zay Flowers (BAL WR: 22.0 act vs 9.6 LSTM / 11.5 RNN) |
| `NYG @ IND` (Nov 29) | **NYG 34** – IND 30 | 15 | **5.93** | 6.17 | Jonathan Taylor (IND RB: 32.9 act vs 8.3 LSTM / 11.3 RNN) |
| `TEN @ JAX` (Nov 29) | TEN 20 – **JAX 37** | 20 | **4.86** | 5.36 | Carnell Tate (TEN WR: 22.1 act vs 7.2 LSTM / 6.1 RNN) |
| `NYJ @ MIA` (Nov 29) | **NYJ 23** – MIA 12 | 22 | 3.83 | **2.98** | Ollie Gordon II (MIA RB: 18.3 act vs 8.1 LSTM / 8.0 RNN) |
| `ATL @ MIN` (Nov 29) | ATL 14 – **MIN 28** | 15 | **5.50** | 5.55 | Bijan Robinson (ATL RB: 26.3 act vs 9.3 LSTM / 9.2 RNN) |
| `NE @ LAC` (Nov 29) | **NE 35** – LAC 10 | 15 | **6.14** | 6.63 | Rhamondre Stevenson (NE RB: 42.0 act vs 10.8 LSTM / 9.7 RNN) |
| `WAS @ ARI` (Nov 29) | **WAS 27** – ARI 17 | 17 | **3.80** | **3.80** | Trey McBride (ARI TE: 18.7 act vs 18.3 LSTM / 19.9 RNN) |
| `SEA @ SF` (Nov 29) | SEA 17 – **SF 20** | 17 | **2.81** | 3.53 | Jaxon Smith-Njigba (SEA WR: 26.8 act vs 29.3 LSTM / 28.1 RNN) |
| `LV @ CLE` (Nov 29) | **LV 16** – CLE 13 | 19 | **3.45** | 3.63 | Michael Mayer (LV TE: 18.3 act vs 6.4 LSTM / 6.4 RNN) |
| `CAR @ TB` (Nov 30) | **CAR 38** – TB 20 | 21 | 6.92 | **6.91** | Chuba Hubbard (CAR RB: 44.0 act vs 14.8 LSTM / 15.5 RNN) |
