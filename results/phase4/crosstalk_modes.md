Written by `analysis/phase4_crosstalk.py --modes`.

| test | case | measure | measured | limit | result |
|---|---|---|---|---|---|
| modes | L3 pair | width w of se50_L3, mm | 0.302 |  | report |
| modes | L3 pair, s = 1 w, even mode | Z0 of Phase 1, extrapolated, ohm | 55.8684 |  | report |
| modes | L3 pair, s = 1 w, even mode | eps_eff of Phase 1, extrapolated | 4.2 |  | report |
| modes | L3 pair, s = 1 w, even mode | \|eps_eff / eps_r - 1\| | 1.11688e-13 |  | report |
| modes | L3 pair, s = 1 w, odd mode | Z0 of Phase 1, extrapolated, ohm | 43.4889 |  | report |
| modes | L3 pair, s = 1 w, odd mode | eps_eff of Phase 1, extrapolated | 4.2 |  | report |
| modes | L3 pair, s = 1 w, odd mode | \|eps_eff / eps_r - 1\| | 2.88658e-15 |  | report |
| modes | L3 pair, s = 2 w, even mode | Z0 of Phase 1, extrapolated, ohm | 51.7667 |  | report |
| modes | L3 pair, s = 2 w, even mode | eps_eff of Phase 1, extrapolated | 4.2 |  | report |
| modes | L3 pair, s = 2 w, even mode | \|eps_eff / eps_r - 1\| | 6.23945e-14 |  | report |
| modes | L3 pair, s = 2 w, odd mode | Z0 of Phase 1, extrapolated, ohm | 48.1918 |  | report |
| modes | L3 pair, s = 2 w, odd mode | eps_eff of Phase 1, extrapolated | 4.2 |  | report |
| modes | L3 pair, s = 2 w, odd mode | \|eps_eff / eps_r - 1\| | 5.26246e-14 |  | report |
| modes | L3 pair, s = 3 w, even mode | Z0 of Phase 1, extrapolated, ohm | 50.5253 |  | report |
| modes | L3 pair, s = 3 w, even mode | eps_eff of Phase 1, extrapolated | 4.2 |  | report |
| modes | L3 pair, s = 3 w, even mode | \|eps_eff / eps_r - 1\| | 7.68274e-14 |  | report |
| modes | L3 pair, s = 3 w, odd mode | Z0 of Phase 1, extrapolated, ohm | 49.482 |  | report |
| modes | L3 pair, s = 3 w, odd mode | eps_eff of Phase 1, extrapolated | 4.2 |  | report |
| modes | L3 pair, s = 3 w, odd mode | \|eps_eff / eps_r - 1\| | 8.72635e-14 |  | report |
| modes | L1 pair, s = 1 w | spacing s, mm | 0.144 |  | report |
| modes | L1 pair, s = 1 w, even mode | spacing of the planes, mm | 3.1 |  | report |
| modes | L1 pair, s = 1 w, even mode | steps of the run | 84000 |  | report |
| modes | L1 pair, s = 1 w, even mode | beta spacing at 1 GHz (fit_port: >= 0.1) | 0.11541 |  | report |
| modes | L1 pair, s = 1 w, even mode | beta spacing at 20 GHz (fit_port: <= 2.51) | 2.32246 |  | report |
| T19 | L1 pair, s = 1 w, even mode | planes from 1 mm against 12 mm, 1 to 20 GHz | 0.000618174 |  | report |
| T19 | L1 pair, s = 1 w, even mode | planes from 2 mm against 12 mm, 1 to 20 GHz | 0.000254437 |  | report |
| T19 | L1 pair, s = 1 w, even mode | planes from 3 mm against 12 mm, 1 to 20 GHz | 0.000106099 |  | report |
| T19 | L1 pair, s = 1 w, even mode | planes from 4 mm against 12 mm, 1 to 20 GHz | 4.43503e-05 |  | report |
| T19 | L1 pair, s = 1 w, even mode | planes from 6 mm against 12 mm, 1 to 20 GHz | 7.8e-06 |  | report |
| T19 | L1 pair, s = 1 w, even mode | planes from 8 mm against 12 mm, 1 to 20 GHz | 1.42911e-06 |  | report |
| T19 | L1 pair, s = 1 w, even mode | smallest gap of 1 to 8 mm within 0.0003 at every frequency, mm | 2 | 8 | pass |
| T18 | L1 pair, s = 1 w, even mode | Zc at f = 0 against Z_G, planes at 12 mm | 1.04805e-06 | 0.0002 | pass |
| T18 | L1 pair, s = 1 w, even mode | eps_eff at f = 0 against eps_eff_G, planes at 12 mm | 1.10795e-06 | 0.0002 | pass |
| T18 | L1 pair, s = 1 w, even mode | Zc at f = 0 against Z_G, planes at the gap (report) | 3.54877e-06 |  | report |
| T18 | L1 pair, s = 1 w, even mode | eps_eff at f = 0 against eps_eff_G, planes at the gap (report) | 7.11747e-06 |  | report |
| modes | L1 pair, s = 1 w, even mode | valid frequencies, of 381 | 381 |  | report |
| modes | L1 pair, s = 1 w, even mode | largest residual, planes at 12 mm | 1.81953e-07 |  | report |
| modes | L1 pair, s = 1 w, even mode | \|B/A\| in dB, planes at 12 mm | -86.947 |  | report |
| modes | L1 pair, s = 1 w, even mode | largest \|Im Zc / Re Zc\| | 2.81013e-07 |  | report |
| modes | L1 pair, s = 1 w, even mode | Z0 of Phase 1, extrapolated, ohm | 56.3791 |  | report |
| modes | L1 pair, s = 1 w, even mode | eps_eff of Phase 1, extrapolated | 3.12079 |  | report |
| modes | L1 pair, s = 1 w, even mode | Z0 of Laplace on the grid of the run (Z_G), ohm | 54.4814 |  | report |
| modes | L1 pair, s = 1 w, even mode | eps_eff of Laplace on the grid of the run | 3.15522 |  | report |
| modes | L1 pair, s = 1 w, even mode | Z0, FDTD on its grid, 1 GHz, ohm | 54.4834 |  | report |
| modes | L1 pair, s = 1 w, even mode | eps_eff, FDTD on its grid, 1 GHz | 3.15534 |  | report |
| modes | L1 pair, s = 1 w, even mode | Z0, FDTD on its grid, 20 GHz, ohm | 55.1306 |  | report |
| modes | L1 pair, s = 1 w, even mode | eps_eff, FDTD on its grid, 20 GHz | 3.19295 |  | report |
| modes | L1 pair, s = 1 w, even mode | Z0, published, 0.05 GHz (fit a + b f^2), ohm | 56.3792 |  | report |
| modes | L1 pair, s = 1 w, even mode | eps_eff, published, 0.05 GHz (fit a + b f^2) | 3.12079 |  | report |
| modes | L1 pair, s = 1 w, even mode | Z0, published, 1 GHz, ohm | 56.3812 |  | report |
| modes | L1 pair, s = 1 w, even mode | eps_eff, published, 1 GHz | 3.12091 |  | report |
| modes | L1 pair, s = 1 w, even mode | Z0, published, 20 GHz, ohm | 57.051 |  | report |
| modes | L1 pair, s = 1 w, even mode | eps_eff, published, 20 GHz | 3.15811 |  | report |
| B-014 | L1 pair, s = 1 w, even mode | change of Zc, eps_eff with a record twice as long | 4.8167e-07 |  | report |
| modes | L1 pair, s = 1 w, odd mode | spacing of the planes, mm | 3.1 |  | report |
| modes | L1 pair, s = 1 w, odd mode | steps of the run | 12000 |  | report |
| modes | L1 pair, s = 1 w, odd mode | beta spacing at 1 GHz (fit_port: >= 0.1) | 0.102354 |  | report |
| modes | L1 pair, s = 1 w, odd mode | beta spacing at 20 GHz (fit_port: <= 2.51) | 2.05001 |  | report |
| T19 | L1 pair, s = 1 w, odd mode | planes from 1 mm against 12 mm, 1 to 20 GHz | 4.0363e-06 |  | report |
| T19 | L1 pair, s = 1 w, odd mode | planes from 2 mm against 12 mm, 1 to 20 GHz | 4.9279e-07 |  | report |
| T19 | L1 pair, s = 1 w, odd mode | planes from 3 mm against 12 mm, 1 to 20 GHz | 8.07503e-08 |  | report |
| T19 | L1 pair, s = 1 w, odd mode | planes from 4 mm against 12 mm, 1 to 20 GHz | 8.98586e-08 |  | report |
| T19 | L1 pair, s = 1 w, odd mode | planes from 6 mm against 12 mm, 1 to 20 GHz | 1.37385e-07 |  | report |
| T19 | L1 pair, s = 1 w, odd mode | planes from 8 mm against 12 mm, 1 to 20 GHz | 2.07223e-07 |  | report |
| T19 | L1 pair, s = 1 w, odd mode | smallest gap of 1 to 8 mm within 0.0003 at every frequency, mm | 1 | 8 | pass |
| T18 | L1 pair, s = 1 w, odd mode | Zc at f = 0 against Z_G, planes at 12 mm | 1.53389e-08 | 0.0002 | pass |
| T18 | L1 pair, s = 1 w, odd mode | eps_eff at f = 0 against eps_eff_G, planes at 12 mm | 2.64171e-08 | 0.0002 | pass |
| T18 | L1 pair, s = 1 w, odd mode | Zc at f = 0 against Z_G, planes at the gap (report) | 5.19729e-08 |  | report |
| T18 | L1 pair, s = 1 w, odd mode | eps_eff at f = 0 against eps_eff_G, planes at the gap (report) | 9.84977e-08 |  | report |
| modes | L1 pair, s = 1 w, odd mode | valid frequencies, of 381 | 381 |  | report |
| modes | L1 pair, s = 1 w, odd mode | largest residual, planes at 12 mm | 9.12103e-09 |  | report |
| modes | L1 pair, s = 1 w, odd mode | \|B/A\| in dB, planes at 12 mm | -88.0522 |  | report |
| modes | L1 pair, s = 1 w, odd mode | largest \|Im Zc / Re Zc\| | 6.8766e-09 |  | report |
| modes | L1 pair, s = 1 w, odd mode | Z0 of Phase 1, extrapolated, ohm | 42.1193 |  | report |
| modes | L1 pair, s = 1 w, odd mode | eps_eff of Phase 1, extrapolated | 2.43694 |  | report |
| modes | L1 pair, s = 1 w, odd mode | Z0 of Laplace on the grid of the run (Z_G), ohm | 40.5728 |  | report |
| modes | L1 pair, s = 1 w, odd mode | eps_eff of Laplace on the grid of the run | 2.48179 |  | report |
| modes | L1 pair, s = 1 w, odd mode | Z0, FDTD on its grid, 1 GHz, ohm | 40.5732 |  | report |
| modes | L1 pair, s = 1 w, odd mode | eps_eff, FDTD on its grid, 1 GHz | 2.4818 |  | report |
| modes | L1 pair, s = 1 w, odd mode | Z0, FDTD on its grid, 20 GHz, ohm | 40.7334 |  | report |
| modes | L1 pair, s = 1 w, odd mode | eps_eff, FDTD on its grid, 20 GHz | 2.48801 |  | report |
| modes | L1 pair, s = 1 w, odd mode | Z0, published, 0.05 GHz (fit a + b f^2), ohm | 42.1193 |  | report |
| modes | L1 pair, s = 1 w, odd mode | eps_eff, published, 0.05 GHz (fit a + b f^2) | 2.43694 |  | report |
| modes | L1 pair, s = 1 w, odd mode | Z0, published, 1 GHz, ohm | 42.1197 |  | report |
| modes | L1 pair, s = 1 w, odd mode | eps_eff, published, 1 GHz | 2.43696 |  | report |
| modes | L1 pair, s = 1 w, odd mode | Z0, published, 20 GHz, ohm | 42.286 |  | report |
| modes | L1 pair, s = 1 w, odd mode | eps_eff, published, 20 GHz | 2.44305 |  | report |
| modes | L1 pair, s = 1 w | eps_even - eps_odd, published, 0.05 GHz | 0.683852 |  | report |
| modes | L1 pair, s = 1 w | Z_even / Z_odd, published, 0.05 GHz | 1.33856 |  | report |
| modes | L1 pair, s = 1 w | eps_even - eps_odd, published, 1 GHz | 0.68395 |  | report |
| modes | L1 pair, s = 1 w | Z_even / Z_odd, published, 1 GHz | 1.3386 |  | report |
| modes | L1 pair, s = 1 w | eps_even - eps_odd, published, 20 GHz | 0.715054 |  | report |
| modes | L1 pair, s = 1 w | Z_even / Z_odd, published, 20 GHz | 1.34917 |  | report |
| modes | L1 pair, s = 2 w | spacing s, mm | 0.288 |  | report |
| modes | L1 pair, s = 2 w, even mode | spacing of the planes, mm | 3 |  | report |
| modes | L1 pair, s = 2 w, even mode | steps of the run | 94000 |  | report |
| modes | L1 pair, s = 2 w, even mode | beta spacing at 1 GHz (fit_port: >= 0.1) | 0.109833 |  | report |
| modes | L1 pair, s = 2 w, even mode | beta spacing at 20 GHz (fit_port: <= 2.51) | 2.21042 |  | report |
| T19 | L1 pair, s = 2 w, even mode | planes from 1 mm against 12 mm, 1 to 20 GHz | 0.000669421 |  | report |
| T19 | L1 pair, s = 2 w, even mode | planes from 2 mm against 12 mm, 1 to 20 GHz | 0.000289325 |  | report |
| T19 | L1 pair, s = 2 w, even mode | planes from 3 mm against 12 mm, 1 to 20 GHz | 0.000126436 |  | report |
| T19 | L1 pair, s = 2 w, even mode | planes from 4 mm against 12 mm, 1 to 20 GHz | 5.53556e-05 |  | report |
| T19 | L1 pair, s = 2 w, even mode | planes from 6 mm against 12 mm, 1 to 20 GHz | 1.06642e-05 |  | report |
| T19 | L1 pair, s = 2 w, even mode | planes from 8 mm against 12 mm, 1 to 20 GHz | 2.10519e-06 |  | report |
| T19 | L1 pair, s = 2 w, even mode | smallest gap of 1 to 8 mm within 0.0003 at every frequency, mm | 2 | 8 | pass |
| T18 | L1 pair, s = 2 w, even mode | Zc at f = 0 against Z_G, planes at 12 mm | 1.10807e-06 | 0.0002 | pass |
| T18 | L1 pair, s = 2 w, even mode | eps_eff at f = 0 against eps_eff_G, planes at 12 mm | 1.40713e-06 | 0.0002 | pass |
| T18 | L1 pair, s = 2 w, even mode | Zc at f = 0 against Z_G, planes at the gap (report) | 4.45503e-06 |  | report |
| T18 | L1 pair, s = 2 w, even mode | eps_eff at f = 0 against eps_eff_G, planes at the gap (report) | 9.22998e-06 |  | report |
| modes | L1 pair, s = 2 w, even mode | valid frequencies, of 381 | 381 |  | report |
| modes | L1 pair, s = 2 w, even mode | largest residual, planes at 12 mm | 3.7917e-07 |  | report |
| modes | L1 pair, s = 2 w, even mode | \|B/A\| in dB, planes at 12 mm | -87.1057 |  | report |
| modes | L1 pair, s = 2 w, even mode | largest \|Im Zc / Re Zc\| | 1.45768e-06 |  | report |
| modes | L1 pair, s = 2 w, even mode | Z0 of Phase 1, extrapolated, ohm | 52.9492 |  | report |
| modes | L1 pair, s = 2 w, even mode | eps_eff of Phase 1, extrapolated | 3.01642 |  | report |
| modes | L1 pair, s = 2 w, even mode | Z0 of Laplace on the grid of the run (Z_G), ohm | 51.0262 |  | report |
| modes | L1 pair, s = 2 w, even mode | eps_eff of Laplace on the grid of the run | 3.05131 |  | report |
| modes | L1 pair, s = 2 w, even mode | Z0, FDTD on its grid, 1 GHz, ohm | 51.0282 |  | report |
| modes | L1 pair, s = 2 w, even mode | eps_eff, FDTD on its grid, 1 GHz | 3.05143 |  | report |
| modes | L1 pair, s = 2 w, even mode | Z0, FDTD on its grid, 20 GHz, ohm | 51.6531 |  | report |
| modes | L1 pair, s = 2 w, even mode | eps_eff, FDTD on its grid, 20 GHz | 3.08841 |  | report |
| modes | L1 pair, s = 2 w, even mode | Z0, published, 0.05 GHz (fit a + b f^2), ohm | 52.9493 |  | report |
| modes | L1 pair, s = 2 w, even mode | eps_eff, published, 0.05 GHz (fit a + b f^2) | 3.01643 |  | report |
| modes | L1 pair, s = 2 w, even mode | Z0, published, 1 GHz, ohm | 52.9513 |  | report |
| modes | L1 pair, s = 2 w, even mode | eps_eff, published, 1 GHz | 3.01655 |  | report |
| modes | L1 pair, s = 2 w, even mode | Z0, published, 20 GHz, ohm | 53.5997 |  | report |
| modes | L1 pair, s = 2 w, even mode | eps_eff, published, 20 GHz | 3.0531 |  | report |
| modes | L1 pair, s = 2 w, odd mode | spacing of the planes, mm | 3 |  | report |
| modes | L1 pair, s = 2 w, odd mode | steps of the run | 12000 |  | report |
| modes | L1 pair, s = 2 w, odd mode | beta spacing at 1 GHz (fit_port: >= 0.1) | 0.102869 |  | report |
| modes | L1 pair, s = 2 w, odd mode | beta spacing at 20 GHz (fit_port: <= 2.51) | 2.06137 |  | report |
| T19 | L1 pair, s = 2 w, odd mode | planes from 1 mm against 12 mm, 1 to 20 GHz | 9.72041e-06 |  | report |
| T19 | L1 pair, s = 2 w, odd mode | planes from 2 mm against 12 mm, 1 to 20 GHz | 1.31271e-06 |  | report |
| T19 | L1 pair, s = 2 w, odd mode | planes from 3 mm against 12 mm, 1 to 20 GHz | 2.03476e-07 |  | report |
| T19 | L1 pair, s = 2 w, odd mode | planes from 4 mm against 12 mm, 1 to 20 GHz | 2.34299e-07 |  | report |
| T19 | L1 pair, s = 2 w, odd mode | planes from 6 mm against 12 mm, 1 to 20 GHz | 3.1966e-07 |  | report |
| T19 | L1 pair, s = 2 w, odd mode | planes from 8 mm against 12 mm, 1 to 20 GHz | 3.14989e-07 |  | report |
| T19 | L1 pair, s = 2 w, odd mode | smallest gap of 1 to 8 mm within 0.0003 at every frequency, mm | 1 | 8 | pass |
| T18 | L1 pair, s = 2 w, odd mode | Zc at f = 0 against Z_G, planes at 12 mm | 4.208e-08 | 0.0002 | pass |
| T18 | L1 pair, s = 2 w, odd mode | eps_eff at f = 0 against eps_eff_G, planes at 12 mm | 5.4082e-08 | 0.0002 | pass |
| T18 | L1 pair, s = 2 w, odd mode | Zc at f = 0 against Z_G, planes at the gap (report) | 1.28202e-07 |  | report |
| T18 | L1 pair, s = 2 w, odd mode | eps_eff at f = 0 against eps_eff_G, planes at the gap (report) | 2.42247e-07 |  | report |
| modes | L1 pair, s = 2 w, odd mode | valid frequencies, of 381 | 381 |  | report |
| modes | L1 pair, s = 2 w, odd mode | largest residual, planes at 12 mm | 2.56864e-08 |  | report |
| modes | L1 pair, s = 2 w, odd mode | \|B/A\| in dB, planes at 12 mm | -87.7157 |  | report |
| modes | L1 pair, s = 2 w, odd mode | largest \|Im Zc / Re Zc\| | 2.30243e-08 |  | report |
| modes | L1 pair, s = 2 w, odd mode | Z0 of Phase 1, extrapolated, ohm | 46.6406 |  | report |
| modes | L1 pair, s = 2 w, odd mode | eps_eff of Phase 1, extrapolated | 2.6284 |  | report |
| modes | L1 pair, s = 2 w, odd mode | Z0 of Laplace on the grid of the run (Z_G), ohm | 45.1322 |  | report |
| modes | L1 pair, s = 2 w, odd mode | eps_eff of Laplace on the grid of the run | 2.67671 |  | report |
| modes | L1 pair, s = 2 w, odd mode | Z0, FDTD on its grid, 1 GHz, ohm | 45.1328 |  | report |
| modes | L1 pair, s = 2 w, odd mode | eps_eff, FDTD on its grid, 1 GHz | 2.67673 |  | report |
| modes | L1 pair, s = 2 w, odd mode | Z0, FDTD on its grid, 20 GHz, ohm | 45.3462 |  | report |
| modes | L1 pair, s = 2 w, odd mode | eps_eff, FDTD on its grid, 20 GHz | 2.6861 |  | report |
| modes | L1 pair, s = 2 w, odd mode | Z0, published, 0.05 GHz (fit a + b f^2), ohm | 46.6406 |  | report |
| modes | L1 pair, s = 2 w, odd mode | eps_eff, published, 0.05 GHz (fit a + b f^2) | 2.6284 |  | report |
| modes | L1 pair, s = 2 w, odd mode | Z0, published, 1 GHz, ohm | 46.6411 |  | report |
| modes | L1 pair, s = 2 w, odd mode | eps_eff, published, 1 GHz | 2.62842 |  | report |
| modes | L1 pair, s = 2 w, odd mode | Z0, published, 20 GHz, ohm | 46.8616 |  | report |
| modes | L1 pair, s = 2 w, odd mode | eps_eff, published, 20 GHz | 2.63762 |  | report |
| modes | L1 pair, s = 2 w | eps_even - eps_odd, published, 0.05 GHz | 0.388032 |  | report |
| modes | L1 pair, s = 2 w | Z_even / Z_odd, published, 0.05 GHz | 1.13526 |  | report |
| modes | L1 pair, s = 2 w | eps_even - eps_odd, published, 1 GHz | 0.388127 |  | report |
| modes | L1 pair, s = 2 w | Z_even / Z_odd, published, 1 GHz | 1.13529 |  | report |
| modes | L1 pair, s = 2 w | eps_even - eps_odd, published, 20 GHz | 0.415479 |  | report |
| modes | L1 pair, s = 2 w | Z_even / Z_odd, published, 20 GHz | 1.14379 |  | report |
| modes | L1 pair, s = 3 w | spacing s, mm | 0.432 |  | report |
| modes | L1 pair, s = 3 w, even mode | spacing of the planes, mm | 2.9 |  | report |
| modes | L1 pair, s = 3 w, even mode | steps of the run | 104000 |  | report |
| modes | L1 pair, s = 3 w, even mode | beta spacing at 1 GHz (fit_port: >= 0.1) | 0.104929 |  | report |
| modes | L1 pair, s = 3 w, even mode | beta spacing at 20 GHz (fit_port: <= 2.51) | 2.11162 |  | report |
| T19 | L1 pair, s = 3 w, even mode | planes from 1 mm against 12 mm, 1 to 20 GHz | 0.000723199 |  | report |
| T19 | L1 pair, s = 3 w, even mode | planes from 2 mm against 12 mm, 1 to 20 GHz | 0.00032365 |  | report |
| T19 | L1 pair, s = 3 w, even mode | planes from 3 mm against 12 mm, 1 to 20 GHz | 0.000146393 |  | report |
| T19 | L1 pair, s = 3 w, even mode | planes from 4 mm against 12 mm, 1 to 20 GHz | 6.64273e-05 |  | report |
| T19 | L1 pair, s = 3 w, even mode | planes from 6 mm against 12 mm, 1 to 20 GHz | 1.38916e-05 |  | report |
| T19 | L1 pair, s = 3 w, even mode | planes from 8 mm against 12 mm, 1 to 20 GHz | 3.07056e-06 |  | report |
| T19 | L1 pair, s = 3 w, even mode | smallest gap of 1 to 8 mm within 0.0003 at every frequency, mm | 3 | 8 | pass |
| T18 | L1 pair, s = 3 w, even mode | Zc at f = 0 against Z_G, planes at 12 mm | 1.20514e-06 | 0.0002 | pass |
| T18 | L1 pair, s = 3 w, even mode | eps_eff at f = 0 against eps_eff_G, planes at 12 mm | 1.4844e-06 | 0.0002 | pass |
| T18 | L1 pair, s = 3 w, even mode | Zc at f = 0 against Z_G, planes at the gap (report) | 2.43307e-06 |  | report |
| T18 | L1 pair, s = 3 w, even mode | eps_eff at f = 0 against eps_eff_G, planes at the gap (report) | 4.89623e-06 |  | report |
| modes | L1 pair, s = 3 w, even mode | valid frequencies, of 381 | 381 |  | report |
| modes | L1 pair, s = 3 w, even mode | largest residual, planes at 12 mm | 5.00633e-07 |  | report |
| modes | L1 pair, s = 3 w, even mode | \|B/A\| in dB, planes at 12 mm | -87.1955 |  | report |
| modes | L1 pair, s = 3 w, even mode | largest \|Im Zc / Re Zc\| | 1.07138e-06 |  | report |
| modes | L1 pair, s = 3 w, even mode | Z0 of Phase 1, extrapolated, ohm | 51.6615 |  | report |
| modes | L1 pair, s = 3 w, even mode | eps_eff of Phase 1, extrapolated | 2.94967 |  | report |
| modes | L1 pair, s = 3 w, even mode | Z0 of Laplace on the grid of the run (Z_G), ohm | 49.7886 |  | report |
| modes | L1 pair, s = 3 w, even mode | eps_eff of Laplace on the grid of the run | 2.98029 |  | report |
| modes | L1 pair, s = 3 w, even mode | Z0, FDTD on its grid, 1 GHz, ohm | 49.7905 |  | report |
| modes | L1 pair, s = 3 w, even mode | eps_eff, FDTD on its grid, 1 GHz | 2.98042 |  | report |
| modes | L1 pair, s = 3 w, even mode | Z0, FDTD on its grid, 20 GHz, ohm | 50.4024 |  | report |
| modes | L1 pair, s = 3 w, even mode | eps_eff, FDTD on its grid, 20 GHz | 3.01624 |  | report |
| modes | L1 pair, s = 3 w, even mode | Z0, published, 0.05 GHz (fit a + b f^2), ohm | 51.6615 |  | report |
| modes | L1 pair, s = 3 w, even mode | eps_eff, published, 0.05 GHz (fit a + b f^2) | 2.94967 |  | report |
| modes | L1 pair, s = 3 w, even mode | Z0, published, 1 GHz, ohm | 51.6635 |  | report |
| modes | L1 pair, s = 3 w, even mode | eps_eff, published, 1 GHz | 2.9498 |  | report |
| modes | L1 pair, s = 3 w, even mode | Z0, published, 20 GHz, ohm | 52.2983 |  | report |
| modes | L1 pair, s = 3 w, even mode | eps_eff, published, 20 GHz | 2.98525 |  | report |
| modes | L1 pair, s = 3 w, odd mode | spacing of the planes, mm | 2.9 |  | report |
| modes | L1 pair, s = 3 w, odd mode | steps of the run | 14000 |  | report |
| modes | L1 pair, s = 3 w, odd mode | beta spacing at 1 GHz (fit_port: >= 0.1) | 0.100986 |  | report |
| modes | L1 pair, s = 3 w, odd mode | beta spacing at 20 GHz (fit_port: <= 2.51) | 2.02438 |  | report |
| T19 | L1 pair, s = 3 w, odd mode | planes from 1 mm against 12 mm, 1 to 20 GHz | 1.85742e-05 |  | report |
| T19 | L1 pair, s = 3 w, odd mode | planes from 2 mm against 12 mm, 1 to 20 GHz | 2.76449e-06 |  | report |
| T19 | L1 pair, s = 3 w, odd mode | planes from 3 mm against 12 mm, 1 to 20 GHz | 4.64151e-07 |  | report |
| T19 | L1 pair, s = 3 w, odd mode | planes from 4 mm against 12 mm, 1 to 20 GHz | 8.01269e-08 |  | report |
| T19 | L1 pair, s = 3 w, odd mode | planes from 6 mm against 12 mm, 1 to 20 GHz | 2.59673e-08 |  | report |
| T19 | L1 pair, s = 3 w, odd mode | planes from 8 mm against 12 mm, 1 to 20 GHz | 2.38872e-08 |  | report |
| T19 | L1 pair, s = 3 w, odd mode | smallest gap of 1 to 8 mm within 0.0003 at every frequency, mm | 1 | 8 | pass |
| T18 | L1 pair, s = 3 w, odd mode | Zc at f = 0 against Z_G, planes at 12 mm | 2.65307e-08 | 0.0002 | pass |
| T18 | L1 pair, s = 3 w, odd mode | eps_eff at f = 0 against eps_eff_G, planes at 12 mm | 3.10504e-08 | 0.0002 | pass |
| T18 | L1 pair, s = 3 w, odd mode | Zc at f = 0 against Z_G, planes at the gap (report) | 2.47978e-07 |  | report |
| T18 | L1 pair, s = 3 w, odd mode | eps_eff at f = 0 against eps_eff_G, planes at the gap (report) | 4.7007e-07 |  | report |
| modes | L1 pair, s = 3 w, odd mode | valid frequencies, of 381 | 381 |  | report |
| modes | L1 pair, s = 3 w, odd mode | largest residual, planes at 12 mm | 3.69717e-09 |  | report |
| modes | L1 pair, s = 3 w, odd mode | \|B/A\| in dB, planes at 12 mm | -87.5765 |  | report |
| modes | L1 pair, s = 3 w, odd mode | largest \|Im Zc / Re Zc\| | 5.12394e-09 |  | report |
| modes | L1 pair, s = 3 w, odd mode | Z0 of Phase 1, extrapolated, ohm | 48.1207 |  | report |
| modes | L1 pair, s = 3 w, odd mode | eps_eff of Phase 1, extrapolated | 2.71171 |  | report |
| modes | L1 pair, s = 3 w, odd mode | Z0 of Laplace on the grid of the run (Z_G), ohm | 46.6555 |  | report |
| modes | L1 pair, s = 3 w, odd mode | eps_eff of Laplace on the grid of the run | 2.76062 |  | report |
| modes | L1 pair, s = 3 w, odd mode | Z0, FDTD on its grid, 1 GHz, ohm | 46.6561 |  | report |
| modes | L1 pair, s = 3 w, odd mode | eps_eff, FDTD on its grid, 1 GHz | 2.76065 |  | report |
| modes | L1 pair, s = 3 w, odd mode | Z0, FDTD on its grid, 20 GHz, ohm | 46.9042 |  | report |
| modes | L1 pair, s = 3 w, odd mode | eps_eff, FDTD on its grid, 20 GHz | 2.77226 |  | report |
| modes | L1 pair, s = 3 w, odd mode | Z0, published, 0.05 GHz (fit a + b f^2), ohm | 48.1207 |  | report |
| modes | L1 pair, s = 3 w, odd mode | eps_eff, published, 0.05 GHz (fit a + b f^2) | 2.71172 |  | report |
| modes | L1 pair, s = 3 w, odd mode | Z0, published, 1 GHz, ohm | 48.1214 |  | report |
| modes | L1 pair, s = 3 w, odd mode | eps_eff, published, 1 GHz | 2.71174 |  | report |
| modes | L1 pair, s = 3 w, odd mode | Z0, published, 20 GHz, ohm | 48.3773 |  | report |
| modes | L1 pair, s = 3 w, odd mode | eps_eff, published, 20 GHz | 2.72315 |  | report |
| modes | L1 pair, s = 3 w | eps_even - eps_odd, published, 0.05 GHz | 0.237959 |  | report |
| modes | L1 pair, s = 3 w | Z_even / Z_odd, published, 0.05 GHz | 1.07358 |  | report |
| modes | L1 pair, s = 3 w | eps_even - eps_odd, published, 1 GHz | 0.238051 |  | report |
| modes | L1 pair, s = 3 w | Z_even / Z_odd, published, 1 GHz | 1.07361 |  | report |
| modes | L1 pair, s = 3 w | eps_even - eps_odd, published, 20 GHz | 0.262097 |  | report |
| modes | L1 pair, s = 3 w | Z_even / Z_odd, published, 20 GHz | 1.08105 |  | report |
| T20 | L1 pair, s = 1 w, even mode, cells of 0.04 mm against 0.02 mm | corrected Zc, 1 to 20 GHz | 0.000137318 | 0.0005 | pass |
| T20 | L1 pair, s = 1 w, even mode, cells of 0.04 mm against 0.02 mm | corrected eps_eff, 1 to 20 GHz | 0.000200706 | 0.0005 | pass |
| T20 | L1 pair, s = 1 w, even mode, cells of 0.04 mm against 0.02 mm | steps of the coarse run | 56000 |  | report |
| T20 | L1 pair, s = 1 w, odd mode, cells of 0.04 mm against 0.02 mm | corrected Zc, 1 to 20 GHz | 0.000102145 | 0.0005 | pass |
| T20 | L1 pair, s = 1 w, odd mode, cells of 0.04 mm against 0.02 mm | corrected eps_eff, 1 to 20 GHz | 6.62936e-05 | 0.0005 | pass |
| T20 | L1 pair, s = 1 w, odd mode, cells of 0.04 mm against 0.02 mm | steps of the coarse run | 10000 |  | report |

| run | precision | cells | points | steps | solver_s | mcell_s |
|---|---|---|---|---|---|---|
| L1 s = 1 w even | float64 | 24x23x284 | 171000 | 168000 | 450.5 | 64 |
| L1 s = 1 w odd | float64 | 24x23x284 | 171000 | 12000 | 52.9 | 39 |
| L1 s = 2 w even | float64 | 26x23x280 | 182088 | 94000 | 206.6 | 83 |
| L1 s = 2 w odd | float64 | 26x23x280 | 182088 | 12000 | 23.7 | 92 |
| L1 s = 3 w even | float64 | 28x23x276 | 192792 | 104000 | 210.8 | 95 |
| L1 s = 3 w odd | float64 | 28x23x276 | 192792 | 14000 | 26.6 | 101 |
| L1 s = 1 w even, 0.04 mm | float64 | 18x17x284 | 97470 | 56000 | 42.2 | 129 |
| L1 s = 1 w odd, 0.04 mm | float64 | 18x17x284 | 97470 | 10000 | 7.5 | 129 |
| all runs, with setup and fits (wall time), on AC |  |  |  |  | 1173 |  |
