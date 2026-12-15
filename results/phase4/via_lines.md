Written by `analysis/phase4_via.py --lines`.

| test | case | measure | measured | limit | result |
|---|---|---|---|---|---|
| lines | L1 line of the board without the via, cells of 0.04 mm | spacing of the planes, mm | 2.9 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | steps of the run | 38000 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | time step dt, s | 5.34905e-14 |  | report |
| T23a | L1 line of the board without the via, cells of 0.04 mm | planes from 1 mm against 12 mm, 0.25 to 20 GHz | 0.00013121 |  | report |
| T23a | L1 line of the board without the via, cells of 0.04 mm | planes from 2 mm against 12 mm, 0.25 to 20 GHz | 4.4391e-05 |  | report |
| T23a | L1 line of the board without the via, cells of 0.04 mm | planes from 3 mm against 12 mm, 0.25 to 20 GHz | 1.18447e-05 |  | report |
| T23a | L1 line of the board without the via, cells of 0.04 mm | planes from 4 mm against 12 mm, 0.25 to 20 GHz | 2.46941e-06 |  | report |
| T23a | L1 line of the board without the via, cells of 0.04 mm | planes from 6 mm against 12 mm, 0.25 to 20 GHz | 1.70098e-06 |  | report |
| T23a | L1 line of the board without the via, cells of 0.04 mm | planes from 8 mm against 12 mm, 0.25 to 20 GHz | 1.31062e-06 |  | report |
| T23a | L1 line of the board without the via, cells of 0.04 mm | smallest gap of 1 to 8 mm within 0.0003 at every frequency, mm | 1 | 8 | pass |
| T23a | L6 line of the board without the via, cells of 0.04 mm | planes from 1 mm against 12 mm, 0.25 to 20 GHz | 0.00013121 |  | report |
| T23a | L6 line of the board without the via, cells of 0.04 mm | planes from 2 mm against 12 mm, 0.25 to 20 GHz | 4.4391e-05 |  | report |
| T23a | L6 line of the board without the via, cells of 0.04 mm | planes from 3 mm against 12 mm, 0.25 to 20 GHz | 1.18447e-05 |  | report |
| T23a | L6 line of the board without the via, cells of 0.04 mm | planes from 4 mm against 12 mm, 0.25 to 20 GHz | 2.46941e-06 |  | report |
| T23a | L6 line of the board without the via, cells of 0.04 mm | planes from 6 mm against 12 mm, 0.25 to 20 GHz | 1.70098e-06 |  | report |
| T23a | L6 line of the board without the via, cells of 0.04 mm | planes from 8 mm against 12 mm, 0.25 to 20 GHz | 1.31062e-06 |  | report |
| T23a | L6 line of the board without the via, cells of 0.04 mm | smallest gap of 1 to 8 mm within 0.0003 at every frequency, mm | 1 | 8 | pass |
| T23b | L6 against L1, every set of planes, 0.25 to 20 GHz | largest \|Zc(L6) / Zc(L1) - 1\| | 1.23105e-12 | 1e-09 | pass |
| T23b | L6 against L1, every set of planes, 0.25 to 20 GHz | largest \|gamma(L6) / gamma(L1) - 1\| | 1.24612e-12 | 1e-09 | pass |
| T23c | L1 line of the board without the via, cells of 0.04 mm | Zc at 0.25 to 1 GHz against a + b f^2 of 1 to 4 GHz | 3.69383e-05 | 0.0002 | pass |
| T23c | L1 line of the board without the via, cells of 0.04 mm | corrected eps_eff at 0.25 to 1 GHz against a + b f^2 of 1 to 4 GHz | 5.72563e-05 | 0.0002 | pass |
| lines | L1 line of the board without the via, cells of 0.04 mm | beta spacing at 0.25 GHz (fit_port: >= 0.02) | 0.0259566 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | beta spacing at 20 GHz (fit_port: <= 2.51) | 2.08129 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | valid frequencies, of 396 | 396 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | largest residual, planes at 12 mm | 9.80295e-07 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | residual at 0.25 GHz, planes at 12 mm | 9.80295e-07 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | \|B/A\| in dB, planes at 12 mm | -86.5471 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | largest \|Im Zc / Re Zc\| | 2.57819e-05 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | Zc, FDTD on its grid, 0.25 GHz, ohm | 48.097 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | corrected eps_eff, FDTD on its grid, 0.25 GHz | 2.9181 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | Zc, FDTD on its grid, 1 GHz, ohm | 48.0957 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | corrected eps_eff, FDTD on its grid, 1 GHz | 2.91792 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | Zc, FDTD on its grid, 20 GHz, ohm | 48.3589 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | corrected eps_eff, FDTD on its grid, 20 GHz | 2.93026 |  | report |
| record | L1 line of the board without the via, cells of 0.04 mm | change of Zc, eps_eff with a record twice as long, 0.25 GHz | 2.4694e-05 |  | report |
| record | L1 line of the board without the via, cells of 0.04 mm | change of Zc, eps_eff with a record twice as long, 1 GHz | 6.33719e-07 |  | report |
| record | L1 line of the board without the via, cells of 0.04 mm | change of Zc, eps_eff with a record twice as long, largest over 0.25 to 20 GHz | 2.4694e-05 |  | report |
| via | via with return vias, cells of 0.08 mm, gap 1 mm | echo_steps | 10536 |  | report |
| via | via with return vias, cells of 0.08 mm, gap 1 mm | steps of the runs (L1 source, L6 source) | [14000, 14000] |  | report |
| via | via with return vias, cells of 0.08 mm, gap 1 mm | \|S12 - S21\|, set F | 6.61643e-06 |  | report |
| via | via with return vias, cells of 0.08 mm, gap 1 mm | largest singular value of S - 1, set F | 2.33225e-05 |  | report |
| via | via with return vias, cells of 0.08 mm, gap 1 mm | \|S12 - S21\|, set N | 1.9337e-06 |  | report |
| via | via with return vias, cells of 0.08 mm, gap 1 mm | largest singular value of S - 1, set N | 1.60348e-05 |  | report |
| via | via with return vias, cells of 0.08 mm, gap 1 mm | largest \|S(N) - S(F)\| | 7.30298e-05 |  | report |
| via | via with return vias, cells of 0.08 mm, gap 1 mm | largest residual of the fits | 4.73187e-05 |  | report |
| via | via with return vias, cells of 0.08 mm, gap 1 mm | \|S21\| at 0.25 GHz, set F | 0.999846 |  | report |
| via | via with return vias, cells of 0.08 mm, gap 1 mm | \|S11\| at 0.25 GHz, set F | 0.000206046 |  | report |
| via | via with return vias, cells of 0.08 mm, gap 1 mm | \|S21\| at 1 GHz, set F | 0.999492 |  | report |
| via | via with return vias, cells of 0.08 mm, gap 1 mm | \|S11\| at 1 GHz, set F | 0.000652572 |  | report |
| via | via with return vias, cells of 0.08 mm, gap 1 mm | \|S21\| at 20 GHz, set F | 0.899945 |  | report |
| via | via with return vias, cells of 0.08 mm, gap 1 mm | \|S11\| at 20 GHz, set F | 0.0506199 |  | report |
| B-019 | via with return vias, cells of 0.08 mm, gap 1 mm | largest \|change of S\| with records twice as long, set F, 0.25 GHz | 0.000138855 | 0.001 | pass |
| record | via with return vias, cells of 0.08 mm, gap 1 mm | largest \|change of S\| with records twice as long, set F, 1 GHz | 8.87251e-06 |  | report |
| record | via with return vias, cells of 0.08 mm, gap 1 mm | largest \|change of S\| with records twice as long, set F, over 0.25 to 20 GHz | 0.000138855 |  | report |
| record | via with return vias, cells of 0.08 mm, gap 1 mm | frequency of the largest change, set F, GHz | 0.25 |  | report |
| B-019 | via with return vias, cells of 0.08 mm, gap 1 mm | largest \|change of S\| with records twice as long, set N, 0.25 GHz | 0.000168253 | 0.001 | pass |
| record | via with return vias, cells of 0.08 mm, gap 1 mm | largest \|change of S\| with records twice as long, set N, 1 GHz | 7.96974e-06 |  | report |
| record | via with return vias, cells of 0.08 mm, gap 1 mm | largest \|change of S\| with records twice as long, set N, over 0.25 to 20 GHz | 0.000168253 |  | report |
| record | via with return vias, cells of 0.08 mm, gap 1 mm | frequency of the largest change, set N, GHz | 0.25 |  | report |
| via | via without return vias, cells of 0.08 mm, gap 1 mm | echo_steps | 10536 |  | report |
| via | via without return vias, cells of 0.08 mm, gap 1 mm | steps of the runs (L1 source, L6 source) | [32000, 32000] |  | report |
| via | via without return vias, cells of 0.08 mm, gap 1 mm | \|S12 - S21\|, set F | 4.92009e-06 |  | report |
| via | via without return vias, cells of 0.08 mm, gap 1 mm | largest singular value of S - 1, set F | 0.000130165 |  | report |
| via | via without return vias, cells of 0.08 mm, gap 1 mm | \|S12 - S21\|, set N | 1.35579e-06 |  | report |
| via | via without return vias, cells of 0.08 mm, gap 1 mm | largest singular value of S - 1, set N | 0.000133196 |  | report |
| via | via without return vias, cells of 0.08 mm, gap 1 mm | largest \|S(N) - S(F)\| | 5.10392e-05 |  | report |
| via | via without return vias, cells of 0.08 mm, gap 1 mm | largest residual of the fits | 4.67512e-05 |  | report |
| via | via without return vias, cells of 0.08 mm, gap 1 mm | \|S21\| at 0.25 GHz, set F | 0.994105 |  | report |
| via | via without return vias, cells of 0.08 mm, gap 1 mm | \|S11\| at 0.25 GHz, set F | 0.0169468 |  | report |
| via | via without return vias, cells of 0.08 mm, gap 1 mm | \|S21\| at 1 GHz, set F | 0.975838 |  | report |
| via | via without return vias, cells of 0.08 mm, gap 1 mm | \|S11\| at 1 GHz, set F | 0.0475373 |  | report |
| via | via without return vias, cells of 0.08 mm, gap 1 mm | \|S21\| at 20 GHz, set F | 0.691784 |  | report |
| via | via without return vias, cells of 0.08 mm, gap 1 mm | \|S11\| at 20 GHz, set F | 0.2183 |  | report |
| B-019 | via without return vias, cells of 0.08 mm, gap 1 mm | largest \|change of S\| with records twice as long, set F, 0.25 GHz | 0.000205312 | 0.001 | pass |
| record | via without return vias, cells of 0.08 mm, gap 1 mm | largest \|change of S\| with records twice as long, set F, 1 GHz | 1.66897e-05 |  | report |
| record | via without return vias, cells of 0.08 mm, gap 1 mm | largest \|change of S\| with records twice as long, set F, over 0.25 to 20 GHz | 0.000205312 |  | report |
| record | via without return vias, cells of 0.08 mm, gap 1 mm | frequency of the largest change, set F, GHz | 0.25 |  | report |
| B-019 | via without return vias, cells of 0.08 mm, gap 1 mm | largest \|change of S\| with records twice as long, set N, 0.25 GHz | 0.000201777 | 0.001 | pass |
| record | via without return vias, cells of 0.08 mm, gap 1 mm | largest \|change of S\| with records twice as long, set N, 1 GHz | 1.58152e-05 |  | report |
| record | via without return vias, cells of 0.08 mm, gap 1 mm | largest \|change of S\| with records twice as long, set N, over 0.25 to 20 GHz | 0.000201777 |  | report |
| record | via without return vias, cells of 0.08 mm, gap 1 mm | frequency of the largest change, set N, GHz | 0.25 |  | report |

| run | precision | cells | points | steps | solver_s | mcell_s |
|---|---|---|---|---|---|---|
| board lines, 0.04 mm | float64 | 56x60x276 | 963129 | 76000 | 708.5 | 103 |
| via with return vias, 0.08 mm | float64 | 39x46x388 | 731320 | 28000 | 228.2 | 90 |
| via with return vias, 0.08 mm | float64 | 39x46x388 | 731320 | 28000 | 224.6 | 91 |
| via without return vias, 0.08 mm | float64 | 39x46x388 | 731320 | 64000 | 641.9 | 73 |
| via without return vias, 0.08 mm | float64 | 39x46x388 | 731320 | 64000 | 619.2 | 76 |
| all runs, with setup and fits (wall time), on AC |  |  |  |  | 2515 |  |
