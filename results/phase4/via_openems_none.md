# The via against openEMS, via without return vias, 0.0566 mm (T29)

Written by `analysis/phase4_openems.py --none`; see the design log, D-034.

| test | case | measure | measured | limit | result |
|---|---|---|---|---|---|
| T29 | via_none0 | mesh openEMS was set up with equals the case | yes | exact | pass |
| T29 | via_none0 | mesh read back from an XML file of 15 digits, largest difference | 1.65e-15 |  | report |
| T29 | via_none0 | largest \|value\| in the last 2000 steps / peak | 4.91e-07 | 5e-05 | pass |
| T29 | via_none1 | mesh openEMS was set up with equals the case | yes | exact | pass |
| T29 | via_none1 | mesh read back from an XML file of 15 digits, largest difference | 1.65e-15 |  | report |
| T29 | via_none1 | largest \|value\| in the last 2000 steps / peak | 4.81e-07 | 5e-05 | pass |
| T29 | via without return vias, 0.0566 mm | strict, largest \|S - S ours\|, set F, 1 to 20 GHz | 0.000128 |  | report |
| T29 | via without return vias, 0.0566 mm | strict, largest \|S - S ours\|, set F, 0.25 to 0.95 GHz | 0.000323 |  | report |
| T29 | via without return vias, 0.0566 mm | strict, largest \|S - S ours\|, set F, frequency of the largest, GHz | 0.25 |  | report |
| T29 | via without return vias, 0.0566 mm | strict, \|S11 - ours\|, 1 to 20 GHz | 0.000111 |  | report |
| T29 | via without return vias, 0.0566 mm | strict, \|S21 - ours\|, 1 to 20 GHz | 0.000128 |  | report |
| T29 | via without return vias, 0.0566 mm | strict, \|S12 - ours\|, 1 to 20 GHz | 0.000128 |  | report |
| T29 | via without return vias, 0.0566 mm | strict, \|S22 - ours\|, 1 to 20 GHz | 0.000106 |  | report |
| T29 | via without return vias, 0.0566 mm | openEMS, largest \|S12 - S21\| | 7.02e-06 |  | report |
| T29 | via without return vias, 0.0566 mm | openEMS, largest singular value of S - 1 | 2.49e-05 |  | report |
| T29 | via without return vias, 0.0566 mm | openEMS, largest \|S(N) - S(F)\| | 1.91e-05 |  | report |
| T29 | via without return vias, 0.0566 mm | openEMS, largest residual | 9.87e-06 |  | report |
| T29 | via without return vias, 0.0566 mm | ours, largest \|S11\| | 0.21 |  | report |
| T29 | via without return vias, 0.0566 mm | ours, largest \|S22\| | 0.256 |  | report |
| T29 | via without return vias, 0.0566 mm | largest difference of the power into the plane pairs | 0.000574 |  | report |
| T29 | via without return vias, 0.0566 mm | native, largest \|S - S ours\|, set F, 1 to 20 GHz | 0.00233 |  | report |
| T29 | via without return vias, 0.0566 mm | native, largest \|S - S ours\|, set F, 0.25 to 0.95 GHz | 0.00164 |  | report |
| T29 | via without return vias, 0.0566 mm | native, largest \|S - S ours\|, set F, frequency of the largest, GHz | 20 |  | report |

| run | solver | precision | cells | steps | dt_s | solver_s |
|---|---|---|---|---|---|---|
| via_none0 | openEMS 0.37.0.post1.dev1+g305df56aa | float32 | 106x50x440 | 62305 | 5.59841e-14 | 1058.1 |
| via_none1 | openEMS 0.37.0.post1.dev1+g305df56aa | float32 | 106x50x440 | 62479 | 5.59841e-14 | 935.3 |
| all, with setup and fits (wall time); power: AC |  |  |  |  |  | 2032 |
