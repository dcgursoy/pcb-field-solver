Written by `analysis/phase4_via.py --converge`.

| test | case | measure | measured | limit | result |
|---|---|---|---|---|---|
| via | via without return vias, 0.02 mm | steps of the runs (L1 source, L6 source) | [82000, 82000] |  | report |
| via | via without return vias, 0.02 mm | echo_steps | 28507 |  | report |
| via | via without return vias, 0.02 mm | time step dt, s | 2.44269e-14 |  | report |
| T24 | via without return vias, 0.02 mm | largest \|S12 - S21\|, set F | 4.06097e-06 | 0.001 | pass |
| T25 | via without return vias, 0.02 mm | largest singular value of S - 1, set F | 0.000139289 | 0.001 | pass |
| T24 | via without return vias, 0.02 mm | largest \|S12 - S21\|, set N | 1.34637e-06 | 0.001 | pass |
| T25 | via without return vias, 0.02 mm | largest singular value of S - 1, set N | 0.000142062 | 0.001 | pass |
| T26 | via without return vias, 0.02 mm | largest \|S(N) - S(F)\| | 4.895e-05 | 0.002 | pass |
| via | via without return vias, 0.02 mm | largest residual of the fits | 4.2315e-05 |  | report |
| via | via without return vias, 0.02 mm | largest \|S(0) - [[0, 1], [1, 0]]\|, fit a + b f + c f^2 over 0.25 to 2 GHz | 0.00652739 |  | report |
| T28 | via without return vias, grids 0.04, 0.02 mm | d2 = largest \|S(middle) - S(fine)\| | 0.0102275 | 0.01 | FAIL |
| T28 | via without return vias, grids 0.04, 0.02 mm | d1 | not run: two grids only (plan, section 6, rule 2) |  | report |
| T28 | via without return vias, grids 0.04, 0.02 mm | d2: frequency, GHz; entry | 20; S11 |  | report |
| T28 | via without return vias, grids 0.04, 0.02 mm | d2 at 0.25 GHz | 0.00050031 |  | report |
| T28 | via without return vias, grids 0.04, 0.02 mm | d2 at 1 GHz | 0.0015822 |  | report |
| T28 | via without return vias, grids 0.04, 0.02 mm | d2 at 5 GHz | 0.00477881 |  | report |
| T28 | via without return vias, grids 0.04, 0.02 mm | d2 at 10 GHz | 0.00696448 |  | report |
| T28 | via without return vias, grids 0.04, 0.02 mm | there: change of \|S21\| in dB; of its angle in degrees | 0.04223; 0.5084 |  | report |
| result | via without return vias, 0.02 mm, set F | \|S21\| in dB, 0.25 GHz | -0.0488146 |  | report |
| result | via without return vias, 0.02 mm, set F | \|S11\| in dB, 0.25 GHz | -35.8679 |  | report |
| result | via without return vias, 0.02 mm, set F | power into the plane pairs / incident, 0.25 GHz | 0.0109181 |  | report |
| result | via without return vias, 0.02 mm, set F | excess delay -angle(S21) / omega, 0.25 GHz, ps | 21.8027 |  | report |
| result | via without return vias, 0.02 mm, set F | \|S21\| in dB, 1 GHz | -0.201148 |  | report |
| result | via without return vias, 0.02 mm, set F | \|S11\| in dB, 1 GHz | -26.9203 |  | report |
| result | via without return vias, 0.02 mm, set F | power into the plane pairs / incident, 1 GHz | 0.0432277 |  | report |
| result | via without return vias, 0.02 mm, set F | excess delay -angle(S21) / omega, 1 GHz, ps | 18.6476 |  | report |
| result | via without return vias, 0.02 mm, set F | \|S21\| in dB, 5 GHz | -0.923714 |  | report |
| result | via without return vias, 0.02 mm, set F | \|S11\| in dB, 5 GHz | -18.4195 |  | report |
| result | via without return vias, 0.02 mm, set F | power into the plane pairs / incident, 5 GHz | 0.177206 |  | report |
| result | via without return vias, 0.02 mm, set F | excess delay -angle(S21) / omega, 5 GHz, ps | 14.7955 |  | report |
| result | via without return vias, 0.02 mm, set F | \|S21\| in dB, 10 GHz | -1.65106 |  | report |
| result | via without return vias, 0.02 mm, set F | \|S11\| in dB, 10 GHz | -15.8292 |  | report |
| result | via without return vias, 0.02 mm, set F | power into the plane pairs / incident, 10 GHz | 0.290128 |  | report |
| result | via without return vias, 0.02 mm, set F | excess delay -angle(S21) / omega, 10 GHz, ps | 13.3593 |  | report |
| result | via without return vias, 0.02 mm, set F | \|S21\| in dB, 20 GHz | -3.02183 |  | report |
| result | via without return vias, 0.02 mm, set F | \|S11\| in dB, 20 GHz | -13.7463 |  | report |
| result | via without return vias, 0.02 mm, set F | power into the plane pairs / incident, 20 GHz | 0.459119 |  | report |
| result | via without return vias, 0.02 mm, set F | excess delay -angle(S21) / omega, 20 GHz, ps | 12.3085 |  | report |
| result | via without return vias, 0.02 mm, set F | largest power into the plane pairs / incident | 0.459119 |  | report |
| result | via without return vias, 0.02 mm, set F | frequency of that, GHz | 20 |  | report |
| result | via without return vias, 0.02 mm, set F | largest \|A/B\| of the L6 port, source on L1, dB (the wave back from the +z absorbing layer) | -81.3917 |  | report |
| TDR | via without return vias, 0.02 mm, set F, 80 ps edge | highest Z(t) from the edge's middle to 0.6 ns, ohm; its time, ps | 56.6076; 40.47 |  | report |
| TDR | via without return vias, 0.02 mm, set F, 80 ps edge | lowest Z(t) from the edge's middle to 0.6 ns, ohm; its time, ps | 50.3458; 599.6 |  | report |
| TDR | via without return vias, 0.02 mm, set F, 80 ps edge | Z at 0.6 ns, ohm | 50.3458 |  | report |
| TDR | via without return vias, 0.02 mm, set F, 80 ps edge | largest \|Z(t) - Z(t) with the lowest S held to DC\|, ohm | 0.608673 |  | report |

| run | precision | cells | points | steps | solver_s | mcell_s |
|---|---|---|---|---|---|---|
| via without return vias, 0.02 mm | float64 | 81x86x424 | 3031950 | 82000 | 2892.1 | 86 |
| via without return vias, 0.02 mm | float64 | 81x86x424 | 3031950 | 82000 | 2877.4 | 86 |
| all runs, with setup and fits (wall time), on AC |  |  |  |  | 5810 |  |
