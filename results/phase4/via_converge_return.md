Written by `analysis/phase4_via.py --converge`.

| test | case | measure | measured | limit | result |
|---|---|---|---|---|---|
| via | via with return vias, 0.02 mm | steps of the runs (L1 source, L6 source) | [32000, 32000] |  | report |
| via | via with return vias, 0.02 mm | echo_steps | 28507 |  | report |
| via | via with return vias, 0.02 mm | time step dt, s | 2.44269e-14 |  | report |
| T24 | via with return vias, 0.02 mm | largest \|S12 - S21\|, set F | 5.2549e-06 | 0.001 | pass |
| T25 | via with return vias, 0.02 mm | largest singular value of S - 1, set F | 1.43784e-05 | 0.001 | pass |
| T24 | via with return vias, 0.02 mm | largest \|S12 - S21\|, set N | 1.7259e-06 | 0.001 | pass |
| T25 | via with return vias, 0.02 mm | largest singular value of S - 1, set N | 1.02592e-05 | 0.001 | pass |
| T26 | via with return vias, 0.02 mm | largest \|S(N) - S(F)\| | 0.000156443 | 0.002 | pass |
| via | via with return vias, 0.02 mm | largest residual of the fits | 4.11302e-05 |  | report |
| T27 | via with return vias, 0.02 mm | largest \|S(0) - [[0, 1], [1, 0]]\|, fit a + b f + c f^2 over 0.25 to 2 GHz | 0.000158706 | 0.005 | pass |
| T28 | via with return vias, grids 0.08, 0.04, 0.02 mm | d2 = largest \|S(middle) - S(fine)\| | 0.0137537 | 0.01 | FAIL |
| T28 | via with return vias, grids 0.08, 0.04, 0.02 mm | d1 = largest \|S(coarse) - S(middle)\| | 0.0316938 |  | report |
| T28 | via with return vias, grids 0.08, 0.04, 0.02 mm | d2 < d1 | yes |  | pass |
| T28 | via with return vias, grids 0.08, 0.04, 0.02 mm | d2: frequency, GHz; entry | 20; S11 |  | report |
| T28 | via with return vias, grids 0.08, 0.04, 0.02 mm | d2 at 0.25 GHz | 0.000162172 |  | report |
| T28 | via with return vias, grids 0.08, 0.04, 0.02 mm | d2 at 1 GHz | 0.000669622 |  | report |
| T28 | via with return vias, grids 0.08, 0.04, 0.02 mm | d2 at 5 GHz | 0.00333588 |  | report |
| T28 | via with return vias, grids 0.08, 0.04, 0.02 mm | d2 at 10 GHz | 0.00678799 |  | report |
| T28 | via with return vias, grids 0.08, 0.04, 0.02 mm | there: change of \|S21\| in dB; of its angle in degrees | 0.007607; 0.6516 |  | report |
| T28 | via with return vias, grids 0.08, 0.04, 0.02 mm | d2 / d1 | 0.433956 |  | report |
| result | via with return vias, 0.02 mm, set F | \|S21\| in dB, 0.25 GHz | -0.00125492 |  | report |
| result | via with return vias, 0.02 mm, set F | \|S11\| in dB, 0.25 GHz | -68.4799 |  | report |
| result | via with return vias, 0.02 mm, set F | power into the plane pairs / incident, 0.25 GHz | 0.000288772 |  | report |
| result | via with return vias, 0.02 mm, set F | excess delay -angle(S21) / omega, 0.25 GHz, ps | 12.5272 |  | report |
| result | via with return vias, 0.02 mm, set F | \|S21\| in dB, 1 GHz | -0.00435761 |  | report |
| result | via with return vias, 0.02 mm, set F | \|S11\| in dB, 1 GHz | -62.5988 |  | report |
| result | via with return vias, 0.02 mm, set F | power into the plane pairs / incident, 1 GHz | 0.00100232 |  | report |
| result | via with return vias, 0.02 mm, set F | excess delay -angle(S21) / omega, 1 GHz, ps | 12.4924 |  | report |
| result | via with return vias, 0.02 mm, set F | \|S21\| in dB, 5 GHz | -0.0534541 |  | report |
| result | via with return vias, 0.02 mm, set F | \|S11\| in dB, 5 GHz | -48.4833 |  | report |
| result | via with return vias, 0.02 mm, set F | power into the plane pairs / incident, 5 GHz | 0.0122186 |  | report |
| result | via with return vias, 0.02 mm, set F | excess delay -angle(S21) / omega, 5 GHz, ps | 12.4462 |  | report |
| result | via with return vias, 0.02 mm, set F | \|S21\| in dB, 10 GHz | -0.185174 |  | report |
| result | via with return vias, 0.02 mm, set F | \|S11\| in dB, 10 GHz | -39.5471 |  | report |
| result | via with return vias, 0.02 mm, set F | power into the plane pairs / incident, 10 GHz | 0.0416306 |  | report |
| result | via with return vias, 0.02 mm, set F | excess delay -angle(S21) / omega, 10 GHz, ps | 12.4956 |  | report |
| result | via with return vias, 0.02 mm, set F | \|S21\| in dB, 20 GHz | -0.883821 |  | report |
| result | via with return vias, 0.02 mm, set F | \|S11\| in dB, 20 GHz | -28.8193 |  | report |
| result | via with return vias, 0.02 mm, set F | power into the plane pairs / incident, 20 GHz | 0.182823 |  | report |
| result | via with return vias, 0.02 mm, set F | excess delay -angle(S21) / omega, 20 GHz, ps | 12.775 |  | report |
| result | via with return vias, 0.02 mm, set F | largest power into the plane pairs / incident | 0.182823 |  | report |
| result | via with return vias, 0.02 mm, set F | frequency of that, GHz | 20 |  | report |
| result | via with return vias, 0.02 mm, set F | largest \|A/B\| of the L6 port, source on L1, dB (the wave back from the +z absorbing layer) | -79.6755 |  | report |
| TDR | via with return vias, 0.02 mm, set F, 80 ps edge | highest Z(t) from the edge's middle to 0.6 ns, ohm; its time, ps | 50.0859; 45.36 |  | report |
| TDR | via with return vias, 0.02 mm, set F, 80 ps edge | lowest Z(t) from the edge's middle to 0.6 ns, ohm; its time, ps | 49.9426; 599.6 |  | report |
| TDR | via with return vias, 0.02 mm, set F, 80 ps edge | Z at 0.6 ns, ohm | 49.9426 |  | report |
| TDR | via with return vias, 0.02 mm, set F, 80 ps edge | largest \|Z(t) - Z(t) with the lowest S held to DC\|, ohm | 0.0136989 |  | report |
| line | L1 line in the via model, 0.02 mm, set F | Zc at 1 GHz, ohm | 49.1387 |  | report |
| line | L1 line in the via model, 0.02 mm, set F | corrected eps_eff at 1 GHz | 2.88797 |  | report |
| line | L1 line in the via model, 0.02 mm, set F | Zc / Zc of Phase 3 (15 h box, 0.02 mm) - 1 | 0.019519 |  | report |
| line | L1 line in the via model, 0.02 mm, set F | eps_eff / eps_eff of Phase 3 - 1 | 0.00458748 |  | report |
| LC | via with return vias, 0.02 mm, set F, 0.25 to 5 GHz | pi network C/2 - L - C/2: C, pF | 0.254546 |  | report |
| LC | via with return vias, 0.02 mm, set F, 0.25 to 5 GHz | pi network: L, nH | 0.604394 |  | report |
| LC | via with return vias, 0.02 mm, set F, 0.25 to 5 GHz | pi network: largest \|S - S of the network\| | 0.00909996 |  | report |
| LC | Johnson and Graham, round barrel, pad and antipad of the squares' equivalent radius | round diameters of barrel, pad, antipad, mm | 0.295, 0.590, 0.944 |  | report |
| LC | Johnson and Graham, round barrel, pad and antipad of the squares' equivalent radius | L = 5.08 h (ln(4 h / d) + 1), nH | 1.26404 |  | report |
| LC | Johnson and Graham, round barrel, pad and antipad of the squares' equivalent radius | C = 1.41 eps_r T D1 / (D2 - D1), pF | 0.606189 |  | report |

| run | precision | cells | points | steps | solver_s | mcell_s |
|---|---|---|---|---|---|---|
| via with return vias, 0.02 mm | float64 | 81x86x424 | 3031950 | 32000 | 1094.4 | 89 |
| via with return vias, 0.02 mm | float64 | 81x86x424 | 3031950 | 32000 | 1201.2 | 81 |
| all runs, with setup and fits (wall time), on AC |  |  |  |  | 2314 |  |
