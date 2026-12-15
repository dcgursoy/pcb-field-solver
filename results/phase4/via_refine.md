Written by `analysis/phase4_via.py --refine`.

| test | case | measure | measured | limit | result |
|---|---|---|---|---|---|
| via | via with return vias, x 0.0566, y 0.04, z 0.0566 mm | steps of the runs (L1 source, L6 source) | [18000, 18000] |  | report |
| via | via with return vias, x 0.0566, y 0.04, z 0.0566 mm | echo_steps | 14837 |  | report |
| via | via with return vias, x 0.0566, y 0.04, z 0.0566 mm | time step dt, s | 4.69349e-14 |  | report |
| T24 | via with return vias, x 0.0566, y 0.04, z 0.0566 mm | largest \|S12 - S21\|, set F | 5.79426e-06 | 0.001 | pass |
| T25 | via with return vias, x 0.0566, y 0.04, z 0.0566 mm | largest singular value of S - 1, set F | 2.02275e-05 | 0.001 | pass |
| T24 | via with return vias, x 0.0566, y 0.04, z 0.0566 mm | largest \|S12 - S21\|, set N | 1.8028e-06 | 0.001 | pass |
| T25 | via with return vias, x 0.0566, y 0.04, z 0.0566 mm | largest singular value of S - 1, set N | 1.45063e-05 | 0.001 | pass |
| T26 | via with return vias, x 0.0566, y 0.04, z 0.0566 mm | largest \|S(N) - S(F)\| | 9.18696e-05 | 0.002 | pass |
| via | via with return vias, x 0.0566, y 0.04, z 0.0566 mm | largest residual of the fits | 4.49669e-05 |  | report |
| via | via with return vias, x 0.0566, y 0.02, z 0.0566 mm | steps of the runs (L1 source, L6 source) | [22000, 22000] |  | report |
| via | via with return vias, x 0.0566, y 0.02, z 0.0566 mm | echo_steps | 19920 |  | report |
| via | via with return vias, x 0.0566, y 0.02, z 0.0566 mm | time step dt, s | 3.49558e-14 |  | report |
| T24 | via with return vias, x 0.0566, y 0.02, z 0.0566 mm | largest \|S12 - S21\|, set F | 5.66034e-06 | 0.001 | pass |
| T25 | via with return vias, x 0.0566, y 0.02, z 0.0566 mm | largest singular value of S - 1, set F | 5.64657e-05 | 0.001 | pass |
| T24 | via with return vias, x 0.0566, y 0.02, z 0.0566 mm | largest \|S12 - S21\|, set N | 1.77653e-06 | 0.001 | pass |
| T25 | via with return vias, x 0.0566, y 0.02, z 0.0566 mm | largest singular value of S - 1, set N | 8.95907e-06 | 0.001 | pass |
| T26 | via with return vias, x 0.0566, y 0.02, z 0.0566 mm | largest \|S(N) - S(F)\| | 0.000174835 | 0.002 | pass |
| via | via with return vias, x 0.0566, y 0.02, z 0.0566 mm | largest residual of the fits | 4.21084e-05 |  | report |
| via | via with return vias, x 0.02, y 0.0566, z 0.02 mm | steps of the runs (L1 source, L6 source) | [26000, 26000] |  | report |
| via | via with return vias, x 0.02, y 0.0566, z 0.02 mm | echo_steps | 23885 |  | report |
| via | via with return vias, x 0.02, y 0.0566, z 0.02 mm | time step dt, s | 2.91528e-14 |  | report |
| T24 | via with return vias, x 0.02, y 0.0566, z 0.02 mm | largest \|S12 - S21\|, set F | 6.05005e-06 | 0.001 | pass |
| T25 | via with return vias, x 0.02, y 0.0566, z 0.02 mm | largest singular value of S - 1, set F | 0.000122 | 0.001 | pass |
| T24 | via with return vias, x 0.02, y 0.0566, z 0.02 mm | largest \|S12 - S21\|, set N | 1.83087e-06 | 0.001 | pass |
| T25 | via with return vias, x 0.02, y 0.0566, z 0.02 mm | largest singular value of S - 1, set N | 7.86041e-06 | 0.001 | pass |
| T26 | via with return vias, x 0.02, y 0.0566, z 0.02 mm | largest \|S(N) - S(F)\| | 0.000194154 | 0.002 | pass |
| via | via with return vias, x 0.02, y 0.0566, z 0.02 mm | largest residual of the fits | 4.32335e-05 |  | report |
| via | via without return vias, x 0.02, y 0.0566, z 0.02 mm | steps of the runs (L1 source, L6 source) | [70000, 70000] |  | report |
| via | via without return vias, x 0.02, y 0.0566, z 0.02 mm | echo_steps | 23885 |  | report |
| via | via without return vias, x 0.02, y 0.0566, z 0.02 mm | time step dt, s | 2.91528e-14 |  | report |
| T24 | via without return vias, x 0.02, y 0.0566, z 0.02 mm | largest \|S12 - S21\|, set F | 4.61457e-06 | 0.001 | pass |
| T25 | via without return vias, x 0.02, y 0.0566, z 0.02 mm | largest singular value of S - 1, set F | 0.000140004 | 0.001 | pass |
| T24 | via without return vias, x 0.02, y 0.0566, z 0.02 mm | largest \|S12 - S21\|, set N | 1.36489e-06 | 0.001 | pass |
| T25 | via without return vias, x 0.02, y 0.0566, z 0.02 mm | largest singular value of S - 1, set N | 0.000142654 | 0.001 | pass |
| T26 | via without return vias, x 0.02, y 0.0566, z 0.02 mm | largest \|S(N) - S(F)\| | 5.14169e-05 | 0.002 | pass |
| via | via without return vias, x 0.02, y 0.0566, z 0.02 mm | largest residual of the fits | 4.519e-05 |  | report |

| run | precision | cells | points | steps | solver_s | mcell_s |
|---|---|---|---|---|---|---|
| via with return vias, x 0.0566, y 0.04, z 0.0566 mm | float64 | 53x60x400 | 1320894 | 18000 | 192.3 | 124 |
| via with return vias, x 0.0566, y 0.04, z 0.0566 mm | float64 | 53x60x400 | 1320894 | 18000 | 210.1 | 113 |
| via with return vias, x 0.0566, y 0.02, z 0.0566 mm | float64 | 53x86x400 | 1883898 | 22000 | 350.6 | 118 |
| via with return vias, x 0.0566, y 0.02, z 0.0566 mm | float64 | 53x86x400 | 1883898 | 22000 | 372.2 | 111 |
| via with return vias, x 0.02, y 0.0566, z 0.02 mm | float64 | 81x48x424 | 1707650 | 26000 | 388.8 | 114 |
| via with return vias, x 0.02, y 0.0566, z 0.02 mm | float64 | 81x48x424 | 1707650 | 26000 | 415.4 | 107 |
| via without return vias, x 0.02, y 0.0566, z 0.02 mm | float64 | 81x48x424 | 1707650 | 70000 | 1576.1 | 76 |
| via without return vias, x 0.02, y 0.0566, z 0.02 mm | float64 | 81x48x424 | 1707650 | 70000 | 2187.7 | 55 |
| all runs, with setup and fits (wall time), on AC, then battery |  |  |  |  | 5778 |  |
