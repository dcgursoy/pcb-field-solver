# Cross-check with openEMS (Phase 3, T13, T13p, T14)

Written by `analysis/phase3_openems.py`; see the design log, D-026.

| test | case | measure | measured | limit | result |
|---|---|---|---|---|---|
| setup | SL, 50 ohm on L3 | width, mm (stackup.design_width, rounded) | 0.302 |  | report |
| setup | SL, 50 ohm on L3 | Z0 of Phase 1 at the width, ohm | 50 |  | report |
| setup | SL, 50 ohm on L3 | estimated box cutoff, GHz | 39.7 |  | report |
| setup | SL, 50 ohm on L3 | estimated box cutoff with sides at 5 b, GHz | 9.13 |  | report |
| T13p | SL | mesh openEMS was set up with equals the case | yes | exact | pass |
| T13p | SL | mesh read back from an XML file of 15 digits, largest difference | 6.33e-16 |  | report |
| T13p | SL | largest \|value\| in the last 2000 steps / peak | 3.21e-06 | 5e-05 | pass |
| T13 | SL, 50 ohm on L3 | strict, Zc against ours | 2.79e-06 | 0.001 | pass |
| T13 | SL, 50 ohm on L3 | strict, eps_eff_corr against ours | 5.11e-06 | 0.0005 | pass |
| T13p | SL, 50 ohm on L3 | strict, \|Im Zc / Re Zc\| | 2.79e-06 | 0.001 | pass |
| T13 | SL, 50 ohm on L3 | strict, largest residual | 9.73e-07 |  | report |
| T13 | SL, 50 ohm on L3 | ours, Zc at 1 and 20 GHz, ohm | 49.3690, 49.3690 |  | report |
| T14 | SL, 50 ohm on L3 | native, Zc against ours | 5.62e-05 | 0.01 | pass |
| T14 | SL, 50 ohm on L3 | native, eps_eff against ours | 0.00038 | 0.005 | pass |
| setup | MS, 50 ohm on L1, box at 15 h | width of the device, mm | 0.283 |  | report |
| T13p | MS0 | mesh openEMS was set up with equals the case | yes | exact | pass |
| T13p | MS0 | mesh read back from an XML file of 15 digits, largest difference | 2.39e-15 |  | report |
| T13p | MS0 | largest \|value\| in the last 2000 steps / peak | 3.31e-07 | 5e-05 | pass |
| T13p | MS1 | mesh openEMS was set up with equals the case | yes | exact | pass |
| T13p | MS1 | mesh read back from an XML file of 15 digits, largest difference | 2.39e-15 |  | report |
| T13p | MS1 | largest \|value\| in the last 2000 steps / peak | 3.4e-07 | 5e-05 | pass |
| T13 | MS, 50 ohm on L1, box at 15 h | strict, Zc against ours, 4 port fits | 2.01e-06 | 0.002 | pass |
| T13 | MS, 50 ohm on L1, box at 15 h | strict, eps_eff_corr against ours | 4.04e-06 | 0.001 | pass |
| T13 | MS, 50 ohm on L1, box at 15 h | strict, max \|S - S ours\| | 1.72e-06 | 0.005 | pass |
| T13 | MS, 50 ohm on L1, box at 15 h | strict, largest residual | 1.34e-07 |  | report |
| T13 | MS, 50 ohm on L1, box at 15 h | ours, largest residual | 4.38e-07 |  | report |
| T13 | MS, 50 ohm on L1, box at 15 h | ours, max \|S11\| of the device | 0.357 |  | report |
| T14 | MS, 50 ohm on L1, box at 15 h | native, Zc against ours | 0.000175 | 0.01 | pass |
| T14 | MS, 50 ohm on L1, box at 15 h | native, eps_eff against ours | 0.000951 | 0.005 | pass |
| T14 | MS, 50 ohm on L1, box at 15 h | native, max \|S - S ours\| | 0.00533 | 0.02 | pass |
| T14 | MS, 50 ohm on L1, box at 15 h | native, angle of S21 and S12 against ours, degrees | 0.314 | 2 | pass |

| run | solver | precision | cells | steps | dt_s | solver_s |
|---|---|---|---|---|---|---|
| SL | pcbfield C++ CPU | float64 | 26x26x276 | 12000 | 3.9879e-14 | 92.9 |
| SL | openEMS 0.37.0.post1.dev1+g305df56aa | float32 | 52x26x276 | 51453 | 8.39938e-14 | 141.8 |
| MS0 | pcbfield C++ CPU | float64 | 18x23x802 | 136000 | 4.01176e-14 | 804.9 |
| MS1 | pcbfield C++ CPU | float64 | 18x23x802 | 136000 | 4.01176e-14 | 648.6 |
| MS0 | openEMS 0.37.0.post1.dev1+g305df56aa | float32 | 36x23x802 | 52769 | 4.20821e-14 | 145.0 |
| MS1 | openEMS 0.37.0.post1.dev1+g305df56aa | float32 | 36x23x802 | 53206 | 4.20821e-14 | 145.1 |
| all, with setup and fits (wall time); power: AC |  |  |  |  |  | 1997 |
