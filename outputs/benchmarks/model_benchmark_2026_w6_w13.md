# 2026 NFL Model Benchmark: Rolling Baseline vs. Global LightGBM vs. LSTM vs. SimpleRNN

Strict point-in-time backtests using **2021–2026** nflverse training data (`nflreadpy` usage, snap counts, Vegas spreads/totals, weather, shrunk position-specific defense, and vacated teammate workload).

## 1. 8-Week Rolling Backtest (`2026 Weeks 6–13`, `Active & Played` Cohort)

- **Sample Size:** `n = 2421` player-games (`Weeks 6–13`)
- **Rolling Baseline (0.6×Roll5 + 0.4×SznAvg × Def × Inj):** `4.52` PPR FPTS MAE | `6.34` RMSE | `r = 0.6278`
- **Global LightGBM (2021–2026):** **`4.40` PPR FPTS MAE** | **`6.00` RMSE** | **`r = 0.6622`** (H2H wins: **1172** vs. 1248, 1 ties)

### Weekly Progression (`2026 Weeks 6–13`)

| Week | `n` | Actual Mean | Baseline MAE (`r`) | LightGBM MAE (`r`) | H2H (LGB – Base) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Week 6 | 303 | 7.57 | 4.51 (0.6163) | **4.28** (0.6578) | 145 – 158 |
| Week 7 | 290 | 8.11 | 4.57 (0.6418) | **4.37** (0.6905) | 144 – 146 |
| Week 8 | 292 | 7.83 | 4.73 (0.6102) | **4.69** (0.637) | 144 – 147 |
| Week 9 | 320 | 7.32 | 4.23 (0.6495) | **4.20** (0.6563) | 152 – 168 |
| Week 10 | 297 | 7.97 | 4.85 (0.6407) | **4.80** (0.6539) | 147 – 150 |
| Week 11 | 283 | 7.47 | 4.32 (0.6462) | **4.26** (0.6786) | 140 – 143 |
| Week 12 | 334 | 7.34 | 4.55 (0.637) | **4.44** (0.6731) | 153 – 181 |
| Week 13 | 302 | 7.40 | 4.41 (0.5931) | **4.19** (0.6644) | 147 – 155 |

### Positional & Individual Prop Accuracy (`Weeks 6–13`)

| Pos | Prop / Stat | `n` | Act Mean | Baseline MAE (`r`) | LightGBM MAE (`r`) | H2H (LGB – Base) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **QB** | **PPR Fantasy Points (incl. Rush)** | 267 | 13.48 | 6.54 (0.4428) | **5.91** (0.5605) | 148–119 |
| QB | Completions | 267 | 17.13 | 5.93 (0.5446) | 5.36 (0.6266) | 138–129 |
| QB | Pass Attempts | 267 | 27.03 | 9.13 (0.5148) | 7.95 (0.6365) | 144–122 |
| QB | Passing Yards | 267 | 196.48 | 73.43 (0.519) | 62.95 (0.6441) | 157–110 |
| QB | Passing TDs | 267 | 1.22 | 0.96 (0.3022) | 0.85 (0.4759) | 145–118 |
| QB | Interceptions | 267 | 0.66 | 0.66 (0.1174) | 0.67 (0.1288) | 124–138 |
| QB | Rushing Yards | 267 | 12.08 | 11.70 (0.2409) | 11.64 (0.2365) | 123–144 |
| QB | Rushing TDs | 267 | 0.14 | 0.24 (0.1005) | 0.25 (0.1436) | 101–161 |
| **RB** | **PPR Fantasy Points** | 589 | 8.57 | 4.66 (0.6529) | **4.65** (0.6732) | 268–321 |
| RB | Carries | 589 | 8.60 | 3.71 (0.7518) | 3.47 (0.7867) | 297–290 |
| RB | Rushing Yards | 589 | 35.98 | 20.39 (0.6581) | 20.70 (0.6691) | 269–320 |
| RB | Rushing TDs | 589 | 0.28 | 0.35 (0.3524) | 0.35 (0.4444) | 213–368 |
| RB | Receptions | 589 | 1.59 | 1.09 (0.5493) | 1.09 (0.5964) | 278–310 |
| RB | Receiving Yards | 589 | 12.60 | 11.06 (0.4169) | 11.15 (0.4602) | 272–316 |
| RB | Receiving TDs | 589 | 0.07 | 0.11 (0.1872) | 0.12 (0.2038) | 122–458 |
| **WR** | **PPR Fantasy Points** | 1005 | 6.92 | 4.36 (0.6019) | **4.35** (0.6237) | 488–516 |
| WR | Targets | 1005 | 4.05 | 1.89 (0.7069) | 1.86 (0.7252) | 506–492 |
| WR | Receptions | 1005 | 2.47 | 1.33 (0.679) | 1.34 (0.6813) | 484–514 |
| WR | Receiving Yards | 1005 | 33.10 | 21.33 (0.598) | 21.14 (0.6156) | 486–519 |
| WR | Receiving TDs | 1005 | 0.19 | 0.28 (0.1389) | 0.29 (0.2808) | 375–610 |
| **TE** | **PPR Fantasy Points** | 560 | 5.08 | 3.69 (0.5329) | **3.51** (0.5661) | 268–292 |
| TE | Targets | 560 | 2.88 | 1.45 (0.693) | 1.42 (0.7048) | 274–280 |
| TE | Receptions | 560 | 2.01 | 1.27 (0.6024) | 1.20 (0.632) | 293–263 |
| TE | Receiving Yards | 560 | 21.19 | 14.70 (0.559) | 14.76 (0.5853) | 243–316 |
| TE | Receiving TDs | 560 | 0.16 | 0.29 (0.0926) | 0.27 (0.1781) | 221–333 |

## 2. 4-Model Head-to-Head Comparison (`2026 Weeks 12–13` Shared Active Cohort)

Evaluated on the exact `535` active player-games predicted by **all 4 models** (QB FPTS use passing stats only for apples-to-apples fairness with LSTM/SimpleRNN):

| Pos | Prop / Stat | `n` | LSTM MAE (`r`) | RNN MAE (`r`) | V1 Avg MAE (`r`) | Baseline MAE (`r`) | LightGBM MAE (`r`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ALL** | **PPR FPTS (QB Pass-Only)** | **535** | 4.84 (0.5242) | 4.85 (0.5371) | 4.80 (0.5375) | 4.54 (0.6202) | **4.38** (0.6554) |
| **QB** | **PPR FPTS (Pass)** | 46 | 8.05 (0.1216) | 7.41 (0.0639) | 7.53 (0.1025) | 6.69 (0.2958) | **5.78** (0.4994) |
| QB | Completions | 46 | 7.52 (0.0797) | 6.17 (0.1357) | 6.67 (0.11) | 5.55 (0.4139) | 6.04 (0.2444) |
| QB | Pass Attempts | 46 | 10.88 (0.1571) | 9.11 (0.2347) | 9.94 (0.1984) | 8.17 (0.4845) | 8.79 (0.3586) |
| QB | Passing Yards | 46 | 95.89 (0.0912) | 85.62 (0.1294) | 87.65 (0.1136) | 68.80 (0.4112) | 69.43 (0.4094) |
| QB | Passing TDs | 46 | 1.06 (0.1406) | 1.03 (0.0207) | 1.00 (0.0966) | 1.01 (0.1313) | 0.90 (0.3356) |
| QB | Interceptions | 46 | 0.85 (0.1359) | 0.82 (0.0912) | 0.83 (0.1256) | 0.79 (0.1123) | 0.78 (0.0092) |
| **RB** | **PPR FPTS** | 140 | 5.03 (0.5991) | 5.13 (0.6168) | 5.04 (0.6126) | 4.62 (0.6864) | **4.60** (0.6974) |
| RB | Carries | 140 | 4.01 (0.7252) | 3.98 (0.7224) | 3.95 (0.7292) | 3.77 (0.7746) | 3.47 (0.8181) |
| RB | Rushing Yards | 140 | 23.80 (0.5704) | 24.14 (0.5717) | 23.80 (0.5777) | 22.21 (0.6521) | 22.59 (0.6629) |
| RB | Rushing TDs | 140 | 0.37 (0.3022) | 0.38 (0.3167) | 0.37 (0.3147) | 0.38 (0.3516) | 0.39 (0.4473) |
| RB | Receptions | 140 | 1.10 (0.5025) | 1.10 (0.4934) | 1.08 (0.5065) | 1.04 (0.5719) | 1.03 (0.604) |
| RB | Receiving Yards | 140 | 10.33 (0.487) | 10.59 (0.4542) | 10.38 (0.4806) | 10.74 (0.4849) | 10.26 (0.5582) |
| RB | Receiving TDs | 140 | 0.10 (0.2512) | 0.11 (0.2377) | 0.10 (0.2569) | 0.10 (0.3502) | 0.11 (0.2929) |
| **WR** | **PPR FPTS** | 222 | 4.89 (0.5084) | 4.98 (0.5035) | 4.92 (0.5099) | 4.66 (0.5817) | **4.56** (0.6201) |
| WR | Targets | 222 | 1.99 (0.6977) | 1.98 (0.7018) | 1.97 (0.7064) | 1.88 (0.7127) | 1.83 (0.731) |
| WR | Receptions | 222 | 1.46 (0.6109) | 1.44 (0.6328) | 1.44 (0.6276) | 1.35 (0.6656) | 1.38 (0.6621) |
| WR | Receiving Yards | 222 | 24.80 (0.5145) | 25.62 (0.4842) | 25.13 (0.5049) | 22.96 (0.6081) | 22.84 (0.6384) |
| WR | Receiving TDs | 222 | 0.29 (0.0917) | 0.31 (0.0185) | 0.30 (0.0559) | 0.31 (0.0877) | 0.30 (0.2517) |
| **TE** | **PPR FPTS** | 127 | 3.36 (0.4726) | 3.38 (0.4597) | 3.33 (0.4714) | 3.46 (0.5476) | **3.32** (0.6351) |
| TE | Targets | 127 | 1.53 (0.577) | 1.50 (0.5754) | 1.50 (0.5812) | 1.37 (0.6937) | 1.45 (0.6925) |
| TE | Receptions | 127 | 1.28 (0.4525) | 1.30 (0.4594) | 1.27 (0.4604) | 1.20 (0.5882) | 1.19 (0.6318) |
| TE | Receiving Yards | 127 | 13.92 (0.5027) | 14.88 (0.4653) | 14.29 (0.4919) | 13.98 (0.6023) | 13.78 (0.6406) |
| TE | Receiving TDs | 127 | 0.23 (0.1536) | 0.22 (0.134) | 0.23 (0.1477) | 0.26 (0.0944) | 0.25 (0.3087) |

- **Full QB FPTS (incl. Rushing Yards & TDs, `n = 46`):** LightGBM MAE `5.57` (`r = 0.5198`) vs. Baseline MAE `6.35` (`r = 0.334`).
- **Extra Returning / Low-Game Players Covered by LightGBM (`n = 101` in Weeks 12–13):** Skipped by LSTM/RNN due to `<= 4` 2026 games; LightGBM achieved `4.08` MAE (`r = 0.619`).

## 3. Top Features Learned by LightGBM (Week 13 Headline Yards)

- **QB (`passing_yards`):** `implied_team_total` (105), `vacated_same_pos_carry_share` (68), `wind` (63), `opp_def_passing_yards_mult` (56), `depth_rank` (56), `played_last_week` (55), `total_line` (53), `opp_def_rushing_tds_mult` (52)
- **RB (`rushing_yards`):** `vacated_same_pos_carry_share` (100), `opp_def_rushing_yards_mult` (95), `lag1_carry_share` (83), `ewm4_carry_share` (74), `depth_rank` (68), `vacated_same_pos_target_share` (66), `vacated_team_carry_share` (61), `lag1_offense_pct` (60)
- **WR (`receiving_yards`):** `lag1_offense_pct` (90), `implied_team_total` (74), `total_line` (68), `roll8_receiving_yards` (66), `opp_def_receiving_yards_mult` (60), `vacated_same_pos_target_share` (57), `temp` (52), `opp_def_receiving_tds_mult` (52)
- **TE (`receiving_yards`):** `lag1_offense_pct` (56), `opp_def_fantasy_points_ppr_mult` (51), `roll8_target_share` (50), `implied_team_total` (48), `total_line` (41), `opp_def_receiving_tds_mult` (39), `opp_def_receptions_mult` (38), `roll8_wopr` (38)
