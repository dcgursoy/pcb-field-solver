Written by `analysis/phase3_validation.py`.

| Test | Case | Measure | Measured | Limit | Result |
|---|---|---|---|---|---|
| T1 | SL | \|Zc / Z_G - 1\| | 3.02e-08 | 0.0001 | pass |
| T1 | SL | \|Im Zc / Re Zc\| | 5.16e-09 | 0.0001 | pass |
| T1 | SL | \|eps_eff_corr / eps_r - 1\| | 6.26e-08 | 0.0001 | pass |
| T1 | SL | largest residual r_V, r_I | 1.11e-08 | 1e-05 | pass |
| T1 | SL | \|B/A\| in dB | -85.7 | -60 | pass |
| B-014 | SL | change of Zc, eps_eff with a record twice as long | 6.31e-08 |  | report |
| T2 | SL | float32 against float64, Zc | 8.51e-07 | 0.0003 | pass |
| T2 | SL | float32 against float64, eps_eff_corr | 9.4e-07 | 0.0003 | pass |
| T4 | SL | \|\|Gamma\| - 1\| | 2.8e-09 | 0.001 | pass |
| T4 | SL | angle of Gamma from 180 degrees | 2.51e-07 | 0.1 | pass |
| T5 | SL | max \|S - S of the chain\| | 3.75e-08 | 0.0001 | pass |
| T5b | SL | max \|S - S of ideal junctions\| | 0.000253 | 0.002 | pass |
| T5c | SL | \|S12 - S21\| | 5.43e-10 | 0.0001 | pass |
| T5c | SL | \|\|S11\|^2 + \|S21\|^2 - 1\| | 2.78e-08 | 0.0001 | pass |
| T5 | SL | largest \|S11\| (the section reflects) | 0.312 |  | report |
| T5 | SL | largest residual of the four fits | 4.95e-08 |  | report |
| T6 | SL | \|gamma / gamma_ref - 1\| | 5.41e-10 | 1e-08 | pass |
| T6 | SL | \|Zc / Zc_ref - 1\| | 5.31e-10 | 1e-08 | pass |
| T6 | SL | steps of the run, quiet at a tenth of the limit | 1.8e+04 |  | report |
| T9 | SL | corrected Zc, G against G/2 | 1.24e-09 | 0.0005 | pass |
| T9 | SL | corrected eps_eff, G against G/2 | 3.61e-08 | 0.0005 | pass |
| T9 | SL | Z_G against Z_G/2 of Laplace (report) | 0.00786 |  | report |
| T7 | MS, box at 10 h | Zc at f = 0 against Z_G | 1.9e-06 | 0.0002 | pass |
| T7 | MS, box at 10 h | eps_eff at f = 0 against eps_eff_G | 3.6e-06 | 0.0002 | pass |
| T8 | MS, box at 10 h | planes from 1 mm against 12 mm, 1 to 20 GHz | 0.000135 | 0.0003 | pass |
| T8 | MS, box at 10 h | planes from 2 mm against 12 mm, 1 to 20 GHz | 2.98e-05 | 0.0003 | pass |
| T7 | MS, box at 10 h | largest residual, planes at the gap | 0.0002 |  | report |
| T7 | MS, box at 10 h | \|B/A\| in dB, planes at the gap | -78.8 |  | report |
| B-014 | MS, box at 10 h | change of Zc, eps_eff with a record twice as long | 1.11e-07 |  | report |
| T9 | MS, box at 10 h | corrected Zc, G against G/2 | 0.00011 | 0.0005 | pass |
| T9 | MS, box at 10 h | corrected eps_eff, G against G/2 | 0.000134 | 0.0005 | pass |
| T10 | MS, box at 10 h | source gap in the box at 15 h, mm | 2 |  | report |
| T10 | MS, box at 10 h | source gap in the box at 20 h, mm | 2 |  | report |
| T10 | MS, boxes at 15 h and 20 h | corrected Zc, 15 h against 20 h | 0.00018 | 0.0005 | pass |
| T10 | MS, boxes at 15 h and 20 h | corrected eps_eff, 15 h against 20 h | 0.000145 | 0.0005 | pass |
| T10 | MS, box at 10 h | corrected Zc, 10 h against 15 h (report, B-016) | 0.000463 |  | report |
| T10 | MS, box at 10 h | corrected eps_eff, 10 h against 15 h (report, B-016) | 0.000565 |  | report |
| T10 | MS, box at 10 h | corrected Zc, planes from 1 mm in 10 h, 2 mm in 15 h | 0.000463 |  | report |
| T10 | MS, box at 10 h | corrected eps_eff, planes from 1 mm in 10 h, 2 mm in 15 h | 0.000565 |  | report |
| T10 | MS, box at 10 h | corrected Zc, planes from 1 mm in 10 h, 12 mm in 15 h | 0.000399 |  | report |
| T10 | MS, box at 10 h | corrected eps_eff, planes from 1 mm in 10 h, 12 mm in 15 h | 0.00054 |  | report |
| T10 | MS, box at 10 h | corrected Zc, planes from 2 mm in 10 h, 2 mm in 15 h | 0.000503 |  | report |
| T10 | MS, box at 10 h | corrected eps_eff, planes from 2 mm in 10 h, 2 mm in 15 h | 0.000514 |  | report |
| T10 | MS, box at 10 h | corrected Zc, planes from 2 mm in 10 h, 12 mm in 15 h | 0.000402 |  | report |
| T10 | MS, box at 10 h | corrected eps_eff, planes from 2 mm in 10 h, 12 mm in 15 h | 0.000474 |  | report |
| T10 | MS, box at 10 h | corrected Zc, planes from 12 mm in 10 h, 2 mm in 15 h | 0.000532 |  | report |
| T10 | MS, box at 10 h | corrected eps_eff, planes from 12 mm in 10 h, 2 mm in 15 h | 0.000528 |  | report |
| T10 | MS, box at 10 h | corrected Zc, planes from 12 mm in 10 h, 12 mm in 15 h | 0.000429 |  | report |
| T10 | MS, box at 10 h | corrected eps_eff, planes from 12 mm in 10 h, 12 mm in 15 h | 0.00048 |  | report |
| T10 | MS, boxes at 15 h and 20 h | corrected Zc, planes from 2 mm in 15 h, 2 mm in 20 h | 0.00018 |  | report |
| T10 | MS, boxes at 15 h and 20 h | corrected eps_eff, planes from 2 mm in 15 h, 2 mm in 20 h | 0.000145 |  | report |
| T10 | MS, boxes at 15 h and 20 h | corrected Zc, planes from 2 mm in 15 h, 12 mm in 20 h | 0.00013 |  | report |
| T10 | MS, boxes at 15 h and 20 h | corrected eps_eff, planes from 2 mm in 15 h, 12 mm in 20 h | 0.000189 |  | report |
| T10 | MS, boxes at 15 h and 20 h | corrected Zc, planes from 12 mm in 15 h, 2 mm in 20 h | 0.000255 |  | report |
| T10 | MS, boxes at 15 h and 20 h | corrected eps_eff, planes from 12 mm in 15 h, 2 mm in 20 h | 0.000204 |  | report |
| T10 | MS, boxes at 15 h and 20 h | corrected Zc, planes from 12 mm in 15 h, 12 mm in 20 h | 0.000149 |  | report |
| T10 | MS, boxes at 15 h and 20 h | corrected eps_eff, planes from 12 mm in 15 h, 12 mm in 20 h | 0.000156 |  | report |
| T11 | MD, box at 5 h | spacing of the planes, mm | 1.9 |  | report |
| T11 | MD, box at 5 h | beta spacing at 1 GHz (fit_port: >= 0.1) | 0.103 |  | report |
| T11 | MD, box at 5 h | beta spacing at 20 GHz (fit_port: <= 2.51) | 2.12 |  | report |
| T8 | MD, box at 5 h | planes from 1 mm against 12 mm | 0.00214 |  | report |
| T8 | MD, box at 5 h | planes from 2 mm against 12 mm | 0.000758 |  | report |
| T8 | MD, box at 5 h | planes from 3 mm against 12 mm | 0.000274 |  | report |
| T8 | MD, box at 5 h | planes from 4 mm against 12 mm | 9.96e-05 |  | report |
| T8 | MD, box at 5 h | planes from 6 mm against 12 mm | 1.32e-05 |  | report |
| T8 | MD, box at 5 h | planes from 8 mm against 12 mm | 1.84e-06 |  | report |
| T8 | MD, box at 5 h | smallest gap of 1 to 8 mm that meets T8, mm | 3 |  | report |
| T11 | MD, box at 5 h | eps_eff_0 (static limit of the run) | 6.71 |  | report |
| T11 | MD, box at 5 h | eps_eff_0 against eps_eff_G | 9.71e-06 |  | report |
| T11 | MD, box at 5 h | rise of the formula to 20 GHz (at least the limit) | 0.0436 |  | report |
| T11 | MD, box at 5 h | valid frequencies cover 1 to 15 GHz | True |  | report |
| T11 | MD, box at 5 h | valid frequencies, of 77 | 77 |  | report |
| T11 | MD, box at 5 h | max \|eps_eff / eps_eff_KJ - 1\|, valid (report, B-017) | 0.00991 |  | report |
| T11 | MD, box at 10 h | spacing of the planes, mm | 1.9 |  | report |
| T11 | MD, box at 10 h | beta spacing at 1 GHz (fit_port: >= 0.1) | 0.104 |  | report |
| T11 | MD, box at 10 h | beta spacing at 20 GHz (fit_port: <= 2.51) | 2.13 |  | report |
| T8 | MD, box at 10 h | planes from 1 mm against 12 mm | 0.0025 |  | report |
| T8 | MD, box at 10 h | planes from 2 mm against 12 mm | 0.0015 |  | report |
| T8 | MD, box at 10 h | planes from 3 mm against 12 mm | 0.00101 |  | report |
| T8 | MD, box at 10 h | planes from 4 mm against 12 mm | 0.000691 |  | report |
| T8 | MD, box at 10 h | planes from 6 mm against 12 mm | 0.000278 |  | report |
| T8 | MD, box at 10 h | planes from 8 mm against 12 mm | 0.000149 |  | report |
| T8 | MD, box at 10 h | smallest gap of 1 to 8 mm that meets T8, mm | 6 |  | report |
| T11 | MD, box at 10 h | eps_eff_0 (static limit of the run) | 6.82 |  | report |
| T11 | MD, box at 10 h | eps_eff_0 against eps_eff_G | 4.03e-05 |  | report |
| T11 | MD, box at 10 h | rise of the formula to 20 GHz (at least the limit) | 0.0416 | 0.02 | pass |
| T11 | MD, box at 10 h | valid frequencies cover 1 to 15 GHz | True | True | pass |
| T11 | MD, box at 10 h | valid frequencies, of 77 | 77 |  | report |
| T11 | MD, box at 10 h | max \|eps_eff / eps_eff_KJ - 1\|, valid | 0.00514 | 0.007 | pass |
| T11 | MD | corrected eps_eff, 5 h against 10 h (report, not within 2e-3) | 0.00668 |  | report |
| T11 | MD | raw eps_eff, 5 h against 10 h (report) | 0.017 |  | report |
| T12 | PR, pair on L3 | \|Zc / Z_even - 1\| | 8.06e-08 | 0.0001 | pass |
| T12 | PR, pair on L3 | \|eps_eff_corr / eps_eff_G - 1\|, even | 1.68e-07 | 0.0001 | pass |
| T12 | PR, pair on L3 | Z_even of Laplace on the same grid, ohm | 80.1 |  | report |
| T12 | PR, pair on L3 | \|Zc / Z_odd - 1\| | 8.06e-08 | 0.0001 | pass |
| T12 | PR, pair on L3 | \|eps_eff_corr / eps_eff_G - 1\|, odd | 1.68e-07 | 0.0001 | pass |
| T12 | PR, pair on L3 | Z_odd of Laplace on the same grid, ohm | 49.4 |  | report |
| T12 | PR, pair on L3 | \|Zdiff / (2 Zc of the odd half model) - 1\| | 1.34e-14 | 1e-06 | pass |
| T12 | PR, pair on L3 | largest residual of the three fits | 2.95e-08 |  | report |
| T3 | synthetic | four mistakes in the measurement chain | tests/test_transmission.py | each > 1e-3, correct chain < 1e-10 | test |

| Run | Precision | Cells | Points | Steps | Solver time (s) | Mcell/s |
|---|---|---|---|---|---|---|
| T1 SL | float64 | 21x18x166 | 69806 | 20000 | 48.0 | 29 |
| T2 SL | float32 | 21x18x166 | 69806 | 10000 | 28.7 | 24 |
| T4 SL short | float64 | 21x18x171 | 71896 | 16000 | 39.2 | 29 |
| T5 SL section | float64 | 21x18x402 | 168454 | 22000 | 91.7 | 40 |
| T5 SL section | float64 | 21x18x402 | 168454 | 22000 | 137.3 | 27 |
| T6 SL lossy | float64 | 21x18x166 | 69806 | 18000 | 102.0 | 12 |
| T9 SL G/2 | float64 | 27x26x166 | 126252 | 20000 | 145.7 | 17 |
| all runs, with setup and fits (wall time) |  |  |  |  | 597 |  |
| T7 T8 MS | float64 | 16x21x276 | 103598 | 28000 | 121.2 | 24 |
| T9 MS G/2 | float64 | 22x29x166 | 115230 | 16000 | 54.1 | 34 |
| T10 MS 15 h | float64 | 18x23x276 | 126312 | 48000 | 212.7 | 29 |
| T10 MS 20 h | float64 | 20x25x276 | 151242 | 98000 | 473.7 | 31 |
| all runs, with setup and fits (wall time) |  |  |  |  | 871 |  |
| T11 MD 5 h | float64 | 26x29x236 | 191970 | 62000 | 434.2 | 27 |
| T11 MD 10 h | float64 | 34x37x236 | 315210 | 110000 | 801.5 | 43 |
| all runs, with setup and fits (wall time) |  |  |  |  | 1258 |  |
| T12 PR even | float64 | 63x38x166 | 416832 | 18000 | 81.6 | 92 |
| T12 PR odd | float64 | 63x38x166 | 416832 | 18000 | 82.2 | 91 |
| T12 PR differential | float64 | 126x38x166 | 827151 | 18000 | 153.4 | 97 |
| all runs, with setup and fits (wall time) |  |  |  |  | 319 |  |
