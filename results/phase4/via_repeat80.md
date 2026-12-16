Written by `analysis/phase4_via.py --repeat80`.

| test | case | measure | measured | limit | result |
|---|---|---|---|---|---|
| via | via with return vias, 0.08 mm | steps of the runs (L1 source, L6 source) | [14000, 14000] |  | report |
| via | via with return vias, 0.08 mm | echo_steps | 10536 |  | report |
| via | via with return vias, 0.08 mm | time step dt, s | 6.60943e-14 |  | report |
| T24 | via with return vias, 0.08 mm | largest \|S12 - S21\|, set F | 6.61643e-06 | 0.001 | pass |
| T25 | via with return vias, 0.08 mm | largest singular value of S - 1, set F | 2.33225e-05 | 0.001 | pass |
| T24 | via with return vias, 0.08 mm | largest \|S12 - S21\|, set N | 1.9337e-06 | 0.001 | pass |
| T25 | via with return vias, 0.08 mm | largest singular value of S - 1, set N | 1.60348e-05 | 0.001 | pass |
| T26 | via with return vias, 0.08 mm | largest \|S(N) - S(F)\| | 7.30298e-05 | 0.002 | pass |
| via | via with return vias, 0.08 mm | largest residual of the fits | 4.73187e-05 |  | report |
| line | L1 line in the via model, 0.08 mm, set F | Zc at 1 GHz, ohm | 46.6152 |  | report |
| line | L1 line in the via model, 0.08 mm, set F | corrected eps_eff at 1 GHz | 2.95219 |  | report |
| line | L1 line in the via model, 0.08 mm, set F | Zc / Zc of Phase 3 (15 h box, 0.02 mm) - 1 | -0.0328385 |  | report |
| line | L1 line in the via model, 0.08 mm, set F | eps_eff / eps_eff of Phase 3 - 1 | 0.026924 |  | report |
| repeat | via with return vias, 0.08 mm | largest \|S - saved S\| of --via | 6.84543e-10 |  | report |

| run | precision | cells | points | steps | solver_s | mcell_s |
|---|---|---|---|---|---|---|
| via with return vias, 0.08 mm | float64 | 39x46x388 | 731320 | 14000 | 219.7 | 47 |
| via with return vias, 0.08 mm | float64 | 39x46x388 | 731320 | 14000 | 160.0 | 64 |
| all runs, with setup and fits (wall time), on AC |  |  |  |  | 387 |  |
