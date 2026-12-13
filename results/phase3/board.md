Written by `analysis/phase3_board.py`.

| Test | Case | Measure | Measured | Limit | Result |
|---|---|---|---|---|---|
| board | L1, 50 ohm microstrip, box at 15 h | Z0 of Hammerstad and Jensen 1980 (thick), static, ohm | 49.6858 |  | report |
| board | L1, 50 ohm microstrip, box at 15 h | eps_eff of Hammerstad and Jensen 1980 (thick), static | 2.84149 |  | report |
| board | L1, 50 ohm microstrip, box at 15 h | Z0 of Phase 1, extrapolated, ohm | 49.9358 |  | report |
| board | L1, 50 ohm microstrip, box at 15 h | eps_eff of Phase 1, extrapolated | 2.83455 |  | report |
| board | L1, 50 ohm microstrip, box at 15 h | Z0 of Laplace on the grid of the run (Z_G), ohm | 48.1967 |  | report |
| board | L1, 50 ohm microstrip, box at 15 h | eps_eff of Laplace on the grid of the run | 2.87472 |  | report |
| board | L1, 50 ohm microstrip, box at 15 h | Z0, FDTD on its grid, 1 GHz, ohm | 48.1979 |  | report |
| board | L1, 50 ohm microstrip, box at 15 h | Z0, published (corrected), 1 GHz, ohm | 49.937 |  | report |
| board | L1, 50 ohm microstrip, box at 15 h | eps_eff, FDTD on its grid, 1 GHz | 2.87479 |  | report |
| board | L1, 50 ohm microstrip, box at 15 h | eps_eff, published (corrected), 1 GHz | 2.83462 |  | report |
| board | L1, 50 ohm microstrip, box at 15 h | eps_eff with the grid's dispersion (raw), 1 GHz | 2.87479 |  | report |
| board | L1, 50 ohm microstrip, box at 15 h | Z0, FDTD on its grid, 20 GHz, ohm | 48.6114 |  | report |
| board | L1, 50 ohm microstrip, box at 15 h | Z0, published (corrected), 20 GHz, ohm | 50.3654 |  | report |
| board | L1, 50 ohm microstrip, box at 15 h | eps_eff, FDTD on its grid, 20 GHz | 2.89727 |  | report |
| board | L1, 50 ohm microstrip, box at 15 h | eps_eff, published (corrected), 20 GHz | 2.85679 |  | report |
| board | L1, 50 ohm microstrip, box at 15 h | eps_eff with the grid's dispersion (raw), 20 GHz | 2.8985 |  | report |
| board | L1, 50 ohm microstrip, box at 15 h | largest \|Im Zc / Re Zc\| | 1.31912e-07 |  | report |
| board | L1, 50 ohm microstrip, box at 15 h | largest spread of the four port fits | 2.65471e-07 |  | report |
| board | L1, 50 ohm microstrip, box at 15 h | largest residual of the four port fits | 1.08242e-07 |  | report |
| board | L1, 50 ohm microstrip, box at 15 h | largest \|S11\| of the runs, referred to Zc | 1.45172e-07 |  | report |
| S check | L1, 50 ohm microstrip, box at 15 h | max \|S - S of line_abcd\|, FDTD in 50 ohm | 2.03715e-07 | 0.0001 | pass |
| board | L1, 50 ohm microstrip, box at 15 h | largest \|S11\|, published, in 50 ohm, dB | -43.1762 |  | report |
| board | L1, 50 ohm microstrip, box at 15 h | largest \|S11\|, FDTD, in 50 ohm, dB | -28.722 |  | report |
| board | L1, 50 ohm microstrip, box at 15 h | largest \|\|S11\|^2 + \|S21\|^2 - 1\|, FDTD | 1.8769e-07 |  | report |
| board | L1, 50 ohm microstrip, box at 15 h | angle of S21 at 20 GHz, published and FDTD, degrees | 65.18, 57.80 |  | report |
| board | L3, 100 ohm pair, odd mode | Zdiff of Phase 1, extrapolated, ohm | 99.9738 |  | report |
| board | L3, 100 ohm pair, odd mode | eps_eff of Phase 1, extrapolated | 4.2 |  | report |
| board | L3, 100 ohm pair, odd mode | Zdiff of Laplace on the grid of the run (Z_G), ohm | 98.792 |  | report |
| board | L3, 100 ohm pair, odd mode | eps_eff of Laplace on the grid of the run | 4.2 |  | report |
| board | L3, 100 ohm pair, odd mode | Zdiff, FDTD on its grid, 1 GHz, ohm | 98.792 |  | report |
| board | L3, 100 ohm pair, odd mode | Zdiff, published (corrected), 1 GHz, ohm | 99.9738 |  | report |
| board | L3, 100 ohm pair, odd mode | eps_eff, FDTD on its grid, 1 GHz | 4.2 |  | report |
| board | L3, 100 ohm pair, odd mode | eps_eff, published (corrected), 1 GHz | 4.2 |  | report |
| board | L3, 100 ohm pair, odd mode | eps_eff with the grid's dispersion (raw), 1 GHz | 4.20001 |  | report |
| board | L3, 100 ohm pair, odd mode | Zdiff, FDTD on its grid, 20 GHz, ohm | 98.792 |  | report |
| board | L3, 100 ohm pair, odd mode | Zdiff, published (corrected), 20 GHz, ohm | 99.9738 |  | report |
| board | L3, 100 ohm pair, odd mode | eps_eff, FDTD on its grid, 20 GHz | 4.2 |  | report |
| board | L3, 100 ohm pair, odd mode | eps_eff, published (corrected), 20 GHz | 4.2 |  | report |
| board | L3, 100 ohm pair, odd mode | eps_eff with the grid's dispersion (raw), 20 GHz | 4.20258 |  | report |
| board | L3, 100 ohm pair, odd mode | largest \|Im Zc / Re Zc\| | 6.52458e-10 |  | report |
| board | L3, 100 ohm pair, odd mode | largest spread of the four port fits | 2.88143e-09 |  | report |
| board | L3, 100 ohm pair, odd mode | largest residual of the four port fits | 9.99244e-10 |  | report |
| board | L3, 100 ohm pair, odd mode | largest \|S11\| of the runs, referred to Zc | 1.49867e-09 |  | report |
| S check | L3, 100 ohm pair, odd mode | max \|S - S of line_abcd\|, FDTD in 100 ohm | 4.83966e-09 | 0.0001 | pass |
| board | L3, 100 ohm pair, odd mode | largest \|S11\|, published, in 100 ohm, dB | -71.6354 |  | report |
| board | L3, 100 ohm pair, odd mode | largest \|S11\|, FDTD, in 100 ohm, dB | -38.3067 |  | report |
| board | L3, 100 ohm pair, odd mode | largest \|\|S11\|^2 + \|S21\|^2 - 1\|, FDTD | 5.35724e-09 |  | report |
| board | L3, 100 ohm pair, odd mode | angle of S21 at 20 GHz, published and FDTD, degrees | -150.49, -150.86 |  | report |

| Run | Precision | Cells | Points | Steps | Solver time (s) | Mcell/s |
|---|---|---|---|---|---|---|
| L1 | float64 | 18x23x772 | 352488 | 126000 | 662.0 | 67 |
| L1 | float64 | 18x23x772 | 352488 | 126000 | 590.5 | 75 |
| all runs, with setup and fits (wall time) |  |  |  |  | 1261 |  |
| L3 odd | float64 | 63x38x552 | 1380288 | 44000 | 633.3 | 96 |
| L3 odd | float64 | 63x38x552 | 1380288 | 44000 | 629.5 | 96 |
| all runs, with setup and fits (wall time) |  |  |  |  | 1267 |  |
