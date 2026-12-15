# The via against openEMS, via with return vias, 0.0566 mm (T29)

Written by `analysis/phase4_openems.py --return`; see the design log, D-034.

| test | case | measure | measured | limit | result |
|---|---|---|---|---|---|
| T29 | via_return0 | mesh openEMS was set up with equals the case | yes | exact | pass |
| T29 | via_return0 | mesh read back from an XML file of 15 digits, largest difference | 1.65e-15 |  | report |
| T29 | via_return0 | largest \|value\| in the last 2000 steps / peak | 3.23e-07 | 5e-05 | pass |
| T29 | via_return1 | mesh openEMS was set up with equals the case | yes | exact | pass |
| T29 | via_return1 | mesh read back from an XML file of 15 digits, largest difference | 1.65e-15 |  | report |
| T29 | via_return1 | largest \|value\| in the last 2000 steps / peak | 2.96e-07 | 5e-05 | pass |
| T29 | via with return vias, 0.0566 mm | strict, zc against ours, 8 port fits, 1 to 20 GHz | 2.23e-05 |  | report |
| T29 | via with return vias, 0.0566 mm | strict, zc against ours, 8 port fits, 0.25 GHz | 0.00072 |  | report |
| T29 | via with return vias, 0.0566 mm | strict, eps_eff_corrected against ours, 8 port fits, 1 to 20 GHz | 8.02e-05 |  | report |
| T29 | via with return vias, 0.0566 mm | strict, eps_eff_corrected against ours, 8 port fits, 0.25 GHz | 0.00166 |  | report |
| T29 | via with return vias, 0.0566 mm | ours, \|S - S of the production run\|, 1 to 20 GHz | 7.3e-05 |  | report |
| T29 | via with return vias, 0.0566 mm | ours, \|S - S of the production run\|, 0.25 to 0.95 GHz | 5.9e-05 |  | report |
| T29 | via with return vias, 0.0566 mm | ours, \|S - S of the production run\|, frequency of the largest, GHz | 20 |  | report |
| T29 | via with return vias, 0.0566 mm | strict, largest \|S - S ours\|, set F, 1 to 20 GHz | 3.23e-05 | 0.005 | pass |
| T29 | via with return vias, 0.0566 mm | strict, largest \|S - S ours\|, set F, 0.25 to 0.95 GHz | 0.000263 |  | report |
| T29 | via with return vias, 0.0566 mm | strict, largest \|S - S ours\|, set F, frequency of the largest, GHz | 0.25 |  | report |
| T29 | via with return vias, 0.0566 mm | strict, \|S11 - ours\|, 1 to 20 GHz | 2.67e-05 |  | report |
| T29 | via with return vias, 0.0566 mm | strict, \|S21 - ours\|, 1 to 20 GHz | 3.21e-05 |  | report |
| T29 | via with return vias, 0.0566 mm | strict, \|S12 - ours\|, 1 to 20 GHz | 3.23e-05 |  | report |
| T29 | via with return vias, 0.0566 mm | strict, \|S22 - ours\|, 1 to 20 GHz | 2.47e-05 |  | report |
| T29 | via with return vias, 0.0566 mm | openEMS, largest \|S12 - S21\| | 8.27e-06 |  | report |
| T29 | via with return vias, 0.0566 mm | openEMS, largest singular value of S - 1 | 8.17e-05 |  | report |
| T29 | via with return vias, 0.0566 mm | openEMS, largest \|S(N) - S(F)\| | 0.000104 |  | report |
| T29 | via with return vias, 0.0566 mm | openEMS, largest residual | 1.02e-05 |  | report |
| T29 | via with return vias, 0.0566 mm | ours, largest \|S11\| | 0.05 |  | report |
| T29 | via with return vias, 0.0566 mm | ours, largest \|S22\| | 0.112 |  | report |
| T29 | via with return vias, 0.0566 mm | largest difference of the power into the plane pairs | 0.000161 |  | report |
| T29 | via with return vias, 0.0566 mm | native, largest \|S - S ours\|, set F, 1 to 20 GHz | 0.00295 |  | report |
| T29 | via with return vias, 0.0566 mm | native, largest \|S - S ours\|, set F, 0.25 to 0.95 GHz | 0.00271 |  | report |
| T29 | via with return vias, 0.0566 mm | native, largest \|S - S ours\|, set F, frequency of the largest, GHz | 20 |  | report |

| run | solver | precision | cells | steps | dt_s | solver_s |
|---|---|---|---|---|---|---|
| via_return0 | openEMS 0.37.0.post1.dev1+g305df56aa | float32 | 106x50x440 | 25940 | 5.59841e-14 | 471.0 |
| via_return1 | openEMS 0.37.0.post1.dev1+g305df56aa | float32 | 106x50x440 | 25992 | 5.59841e-14 | 459.0 |
| via, our solver | pcbfield C++ CPU | float64 | 53x48x440 | 16000 | 5.59841e-14 | 345.5 |
| via, our solver | pcbfield C++ CPU | float64 | 53x48x440 | 16000 | 5.59841e-14 | 351.3 |
| all, with setup and fits (wall time); power: battery |  |  |  |  |  | 1665 |
