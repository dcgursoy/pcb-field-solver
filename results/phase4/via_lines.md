Written by `analysis/phase4_via.py --lines`.

| test | case | measure | measured | limit | result |
|---|---|---|---|---|---|
| lines | L1 line of the board without the via, cells of 0.04 mm | spacing of the planes, mm | 2.9 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | steps of the run | 10000 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | time step dt, s | 5.34905e-14 |  | report |
| T23a | L1 line of the board without the via, cells of 0.04 mm | planes from 1 mm against 12 mm, 0.25 to 20 GHz | 0.00564513 |  | report |
| T23a | L1 line of the board without the via, cells of 0.04 mm | planes from 2 mm against 12 mm, 0.25 to 20 GHz | 0.00480724 |  | report |
| T23a | L1 line of the board without the via, cells of 0.04 mm | planes from 3 mm against 12 mm, 0.25 to 20 GHz | 0.00418804 |  | report |
| T23a | L1 line of the board without the via, cells of 0.04 mm | planes from 4 mm against 12 mm, 0.25 to 20 GHz | 0.00359135 |  | report |
| T23a | L1 line of the board without the via, cells of 0.04 mm | planes from 6 mm against 12 mm, 0.25 to 20 GHz | 0.00235396 |  | report |
| T23a | L1 line of the board without the via, cells of 0.04 mm | planes from 8 mm against 12 mm, 0.25 to 20 GHz | 0.00120298 |  | report |
| T23a | L1 line of the board without the via, cells of 0.04 mm | smallest gap of 1 to 8 mm within 0.0003 at every frequency, mm | none | 8 | FAIL |
| T23a | L6 line of the board without the via, cells of 0.04 mm | planes from 1 mm against 12 mm, 0.25 to 20 GHz | 0.00564513 |  | report |
| T23a | L6 line of the board without the via, cells of 0.04 mm | planes from 2 mm against 12 mm, 0.25 to 20 GHz | 0.00480724 |  | report |
| T23a | L6 line of the board without the via, cells of 0.04 mm | planes from 3 mm against 12 mm, 0.25 to 20 GHz | 0.00418804 |  | report |
| T23a | L6 line of the board without the via, cells of 0.04 mm | planes from 4 mm against 12 mm, 0.25 to 20 GHz | 0.00359135 |  | report |
| T23a | L6 line of the board without the via, cells of 0.04 mm | planes from 6 mm against 12 mm, 0.25 to 20 GHz | 0.00235396 |  | report |
| T23a | L6 line of the board without the via, cells of 0.04 mm | planes from 8 mm against 12 mm, 0.25 to 20 GHz | 0.00120298 |  | report |
| T23a | L6 line of the board without the via, cells of 0.04 mm | smallest gap of 1 to 8 mm within 0.0003 at every frequency, mm | none | 8 | FAIL |
| T23b | L6 against L1, every set of planes, 0.25 to 20 GHz | largest \|Zc(L6) / Zc(L1) - 1\| | 2.03993e-12 | 1e-09 | pass |
| T23b | L6 against L1, every set of planes, 0.25 to 20 GHz | largest \|gamma(L6) / gamma(L1) - 1\| | 2.03965e-12 | 1e-09 | pass |
| T23c | L1 line of the board without the via, cells of 0.04 mm | Zc at 0.25 to 1 GHz against a + b f^2 of 1 to 4 GHz | 0.00565161 | 0.0002 | FAIL |
| T23c | L1 line of the board without the via, cells of 0.04 mm | corrected eps_eff at 0.25 to 1 GHz against a + b f^2 of 1 to 4 GHz | 0.0115377 | 0.0002 | FAIL |
| lines | L1 line of the board without the via, cells of 0.04 mm | beta spacing at 0.25 GHz (fit_port: >= 0.02) | 0.0258665 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | beta spacing at 20 GHz (fit_port: <= 2.51) | 2.08129 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | valid frequencies, of 396 | 396 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | largest residual, planes at 12 mm | 0.000416551 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | residual at 0.25 GHz, planes at 12 mm | 0.000416551 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | \|B/A\| in dB, planes at 12 mm | -50.8525 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | largest \|Im Zc / Re Zc\| | 0.00502442 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | Zc, FDTD on its grid, 0.25 GHz, ohm | 48.2192 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | corrected eps_eff, FDTD on its grid, 0.25 GHz | 2.89782 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | Zc, FDTD on its grid, 1 GHz, ohm | 48.1002 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | corrected eps_eff, FDTD on its grid, 1 GHz | 2.91766 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | Zc, FDTD on its grid, 20 GHz, ohm | 48.3589 |  | report |
| lines | L1 line of the board without the via, cells of 0.04 mm | corrected eps_eff, FDTD on its grid, 20 GHz | 2.93026 |  | report |
| record | L1 line of the board without the via, cells of 0.04 mm | change of Zc, eps_eff with a record twice as long, 0.25 GHz | 0.0118835 |  | report |
| record | L1 line of the board without the via, cells of 0.04 mm | change of Zc, eps_eff with a record twice as long, 1 GHz | 0.000197707 |  | report |
| record | L1 line of the board without the via, cells of 0.04 mm | change of Zc, eps_eff with a record twice as long, largest over 0.25 to 20 GHz | 0.0118835 |  | report |

| run | precision | cells | points | steps | solver_s | mcell_s |
|---|---|---|---|---|---|---|
| board lines, 0.04 mm | float64 | 56x60x276 | 963129 | 20000 | 503.8 | 38 |
| all runs, with setup and fits (wall time), on AC |  |  |  |  | 516 |  |
