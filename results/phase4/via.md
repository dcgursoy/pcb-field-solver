Written by `analysis/phase4_via.py --via`.

| test | case | measure | measured | limit | result |
|---|---|---|---|---|---|
| via | gap g from --lines (T23a) | mm | 1 |  | report |
| via | via with return vias, 0.0566 mm | steps of the runs (L1 source, L6 source) | [16000, 16000] |  | report |
| via | via with return vias, 0.0566 mm | echo_steps | 12439 |  | report |
| via | via with return vias, 0.0566 mm | time step dt, s | 5.59841e-14 |  | report |
| T24 | via with return vias, 0.0566 mm | largest \|S12 - S21\|, set F | 6.28306e-06 | 0.001 | pass |
| T25 | via with return vias, 0.0566 mm | largest singular value of S - 1, set F | 2.27153e-05 | 0.001 | pass |
| T24 | via with return vias, 0.0566 mm | largest \|S12 - S21\|, set N | 1.86995e-06 | 0.001 | pass |
| T25 | via with return vias, 0.0566 mm | largest singular value of S - 1, set N | 1.60172e-05 | 0.001 | pass |
| T26 | via with return vias, 0.0566 mm | largest \|S(N) - S(F)\| | 7.24933e-05 | 0.002 | pass |
| via | via with return vias, 0.0566 mm | largest residual of the fits | 4.89214e-05 |  | report |
| via | via without return vias, 0.0566 mm | steps of the runs (L1 source, L6 source) | [38000, 38000] |  | report |
| via | via without return vias, 0.0566 mm | echo_steps | 12439 |  | report |
| via | via without return vias, 0.0566 mm | time step dt, s | 5.59841e-14 |  | report |
| T24 | via without return vias, 0.0566 mm | largest \|S12 - S21\|, set F | 4.76852e-06 | 0.001 | pass |
| T25 | via without return vias, 0.0566 mm | largest singular value of S - 1, set F | 0.000126577 | 0.001 | pass |
| T24 | via without return vias, 0.0566 mm | largest \|S12 - S21\|, set N | 1.36774e-06 | 0.001 | pass |
| T25 | via without return vias, 0.0566 mm | largest singular value of S - 1, set N | 0.000129444 | 0.001 | pass |
| T26 | via without return vias, 0.0566 mm | largest \|S(N) - S(F)\| | 5.14387e-05 | 0.002 | pass |
| via | via without return vias, 0.0566 mm | largest residual of the fits | 4.58401e-05 |  | report |
| rule | via with return vias, 0.04 mm | projected solver time of the longer run, min | 6.54217 |  | report |
| rule | via without return vias, 0.04 mm | projected solver time of the longer run, min | 11.3955 |  | report |
| rule | via with return vias, 0.0283 mm | projected solver time of the longer run, min | 15.5864 |  | report |
| rule | via without return vias, 0.0283 mm | projected solver time of the longer run, min | 27.1493 |  | report |
| rule | via, both cases at 56.6, 40 and 28.3 um | solver time of all runs, measured and projected, min | 136.422 |  | report |
| rule | via | rule of the plan's section 6 | 2: production at 40 um |  | report |
| via | via with return vias, 0.08 mm | steps of the runs (L1 source, L6 source) | [14000, 14000] |  | report |
| via | via with return vias, 0.08 mm | echo_steps | 10536 |  | report |
| via | via with return vias, 0.08 mm | time step dt, s | 6.60943e-14 |  | report |
| T24 | via with return vias, 0.08 mm | largest \|S12 - S21\|, set F | 6.61643e-06 | 0.001 | pass |
| T25 | via with return vias, 0.08 mm | largest singular value of S - 1, set F | 2.33225e-05 | 0.001 | pass |
| T24 | via with return vias, 0.08 mm | largest \|S12 - S21\|, set N | 1.9337e-06 | 0.001 | pass |
| T25 | via with return vias, 0.08 mm | largest singular value of S - 1, set N | 1.60348e-05 | 0.001 | pass |
| T26 | via with return vias, 0.08 mm | largest \|S(N) - S(F)\| | 7.30298e-05 | 0.002 | pass |
| via | via with return vias, 0.08 mm | largest residual of the fits | 4.73187e-05 |  | report |
| via | via with return vias, 0.04 mm | steps of the runs (L1 source, L6 source) | [18000, 18000] |  | report |
| via | via with return vias, 0.04 mm | echo_steps | 14837 |  | report |
| via | via with return vias, 0.04 mm | time step dt, s | 4.69349e-14 |  | report |
| T24 | via with return vias, 0.04 mm | largest \|S12 - S21\|, set F | 5.77592e-06 | 0.001 | pass |
| T25 | via with return vias, 0.04 mm | largest singular value of S - 1, set F | 2.02454e-05 | 0.001 | pass |
| T24 | via with return vias, 0.04 mm | largest \|S12 - S21\|, set N | 1.80124e-06 | 0.001 | pass |
| T25 | via with return vias, 0.04 mm | largest singular value of S - 1, set N | 1.45242e-05 | 0.001 | pass |
| T26 | via with return vias, 0.04 mm | largest \|S(N) - S(F)\| | 9.19509e-05 | 0.002 | pass |
| via | via with return vias, 0.04 mm | largest residual of the fits | 4.49947e-05 |  | report |
| via | via without return vias, 0.04 mm | steps of the runs (L1 source, L6 source) | [44000, 44000] |  | report |
| via | via without return vias, 0.04 mm | echo_steps | 14837 |  | report |
| via | via without return vias, 0.04 mm | time step dt, s | 4.69349e-14 |  | report |
| T24 | via without return vias, 0.04 mm | largest \|S12 - S21\|, set F | 4.40564e-06 | 0.001 | pass |
| T25 | via without return vias, 0.04 mm | largest singular value of S - 1, set F | 0.000134072 | 0.001 | pass |
| T24 | via without return vias, 0.04 mm | largest \|S12 - S21\|, set N | 1.36156e-06 | 0.001 | pass |
| T25 | via without return vias, 0.04 mm | largest singular value of S - 1, set N | 0.000136838 | 0.001 | pass |
| T26 | via without return vias, 0.04 mm | largest \|S(N) - S(F)\| | 5.01515e-05 | 0.002 | pass |
| via | via without return vias, 0.04 mm | largest residual of the fits | 4.39866e-05 |  | report |
| T27 | via with return vias, 0.08 mm | largest \|S(0) - [[0, 1], [1, 0]]\|, fit a + b f + c f^2 over 0.25 to 2 GHz | 0.000174792 | 0.005 | pass |
| T27 | via with return vias, 0.0566 mm | largest \|S(0) - [[0, 1], [1, 0]]\|, fit a + b f + c f^2 over 0.25 to 2 GHz | 0.000167236 | 0.005 | pass |
| T27 | via with return vias, 0.04 mm | largest \|S(0) - [[0, 1], [1, 0]]\|, fit a + b f + c f^2 over 0.25 to 2 GHz | 0.000140935 | 0.005 | pass |
| via | via without return vias, 0.0566 mm | largest \|S(0) - [[0, 1], [1, 0]]\|, fit a + b f + c f^2 over 0.25 to 2 GHz | 0.00680316 |  | report |
| via | via without return vias, 0.04 mm | largest \|S(0) - [[0, 1], [1, 0]]\|, fit a + b f + c f^2 over 0.25 to 2 GHz | 0.00666769 |  | report |
| T28 | via with return vias, grids 0.08, 0.0566, 0.04 mm | d2 = largest \|S(middle) - S(fine)\| | 0.0160802 | 0.01 | FAIL |
| T28 | via with return vias, grids 0.08, 0.0566, 0.04 mm | d1 = largest \|S(coarse) - S(middle)\| | 0.0261672 |  | report |
| T28 | via with return vias, grids 0.08, 0.0566, 0.04 mm | d2 < d1 | yes |  | pass |
| T28 | via with return vias, grids 0.08, 0.0566, 0.04 mm | d2: frequency, GHz; entry | 20; S11 |  | report |
| T28 | via with return vias, grids 0.08, 0.0566, 0.04 mm | d2 at 0.25 GHz | 0.0002633 |  | report |
| T28 | via with return vias, grids 0.08, 0.0566, 0.04 mm | d2 at 1 GHz | 0.00111317 |  | report |
| T28 | via with return vias, grids 0.08, 0.0566, 0.04 mm | d2 at 5 GHz | 0.00542926 |  | report |
| T28 | via with return vias, grids 0.08, 0.0566, 0.04 mm | d2 at 10 GHz | 0.0102635 |  | report |
| T28 | via with return vias, grids 0.08, 0.0566, 0.04 mm | there: change of \|S21\| in dB; of its angle in degrees | 0.007828; 0.3478 |  | report |
| T28 | via without return vias, grids 0.0566, 0.04 mm | d2 = largest \|S(middle) - S(fine)\| | 0.0124599 | 0.01 | FAIL |
| T28 | via without return vias, grids 0.0566, 0.04 mm | d1 | not run: two grids only (plan, section 6, rule 2) |  | report |
| T28 | via without return vias, grids 0.0566, 0.04 mm | d2: frequency, GHz; entry | 20; S11 |  | report |
| T28 | via without return vias, grids 0.0566, 0.04 mm | d2 at 0.25 GHz | 0.000583884 |  | report |
| T28 | via without return vias, grids 0.0566, 0.04 mm | d2 at 1 GHz | 0.00192486 |  | report |
| T28 | via without return vias, grids 0.0566, 0.04 mm | d2 at 5 GHz | 0.00631144 |  | report |
| T28 | via without return vias, grids 0.0566, 0.04 mm | d2 at 10 GHz | 0.00951251 |  | report |
| T28 | via without return vias, grids 0.0566, 0.04 mm | there: change of \|S21\| in dB; of its angle in degrees | 0.02251; 0.1759 |  | report |
| result | via with return vias, 0.04 mm, set F | \|S21\| in dB, 0.25 GHz | -0.00145625 |  | report |
| result | via with return vias, 0.04 mm, set F | \|S11\| in dB, 0.25 GHz | -67.7989 |  | report |
| result | via with return vias, 0.04 mm, set F | power into the plane pairs / incident, 0.25 GHz | 0.000335091 |  | report |
| result | via with return vias, 0.04 mm, set F | excess delay -angle(S21) / omega, 0.25 GHz, ps | 12.5788 |  | report |
| result | via with return vias, 0.04 mm, set F | \|S21\| in dB, 1 GHz | -0.0044015 |  | report |
| result | via with return vias, 0.04 mm, set F | \|S11\| in dB, 1 GHz | -57.3906 |  | report |
| result | via with return vias, 0.04 mm, set F | power into the plane pairs / incident, 1 GHz | 0.00101115 |  | report |
| result | via with return vias, 0.04 mm, set F | excess delay -angle(S21) / omega, 1 GHz, ps | 12.5781 |  | report |
| result | via with return vias, 0.04 mm, set F | \|S21\| in dB, 5 GHz | -0.0541075 |  | report |
| result | via with return vias, 0.04 mm, set F | \|S11\| in dB, 5 GHz | -45.2526 |  | report |
| result | via with return vias, 0.04 mm, set F | power into the plane pairs / incident, 5 GHz | 0.0123516 |  | report |
| result | via with return vias, 0.04 mm, set F | excess delay -angle(S21) / omega, 5 GHz, ps | 12.5304 |  | report |
| result | via with return vias, 0.04 mm, set F | \|S21\| in dB, 10 GHz | -0.187219 |  | report |
| result | via with return vias, 0.04 mm, set F | \|S11\| in dB, 10 GHz | -38.496 |  | report |
| result | via with return vias, 0.04 mm, set F | power into the plane pairs / incident, 10 GHz | 0.0420513 |  | report |
| result | via with return vias, 0.04 mm, set F | excess delay -angle(S21) / omega, 10 GHz, ps | 12.5804 |  | report |
| result | via with return vias, 0.04 mm, set F | \|S21\| in dB, 20 GHz | -0.891428 |  | report |
| result | via with return vias, 0.04 mm, set F | \|S11\| in dB, 20 GHz | -27.8768 |  | report |
| result | via with return vias, 0.04 mm, set F | power into the plane pairs / incident, 20 GHz | 0.183933 |  | report |
| result | via with return vias, 0.04 mm, set F | excess delay -angle(S21) / omega, 20 GHz, ps | 12.8655 |  | report |
| result | via with return vias, 0.04 mm, set F | largest power into the plane pairs / incident | 0.183933 |  | report |
| result | via with return vias, 0.04 mm, set F | frequency of that, GHz | 20 |  | report |
| result | via with return vias, 0.04 mm, set F | largest \|A/B\| of the L6 port, source on L1, dB (the wave back from the +z absorbing layer) | -71.4675 |  | report |
| TDR | via with return vias, 0.04 mm, set F, 80 ps edge | highest Z(t) from the edge's middle to 0.6 ns, ohm; its time, ps | 50.1803; 33.15 |  | report |
| TDR | via with return vias, 0.04 mm, set F, 80 ps edge | lowest Z(t) from the edge's middle to 0.6 ns, ohm; its time, ps | 49.9382; 599.6 |  | report |
| TDR | via with return vias, 0.04 mm, set F, 80 ps edge | Z at 0.6 ns, ohm | 49.9382 |  | report |
| TDR | via with return vias, 0.04 mm, set F, 80 ps edge | largest \|Z(t) - Z(t) with the lowest S held to DC\|, ohm | 0.0248997 |  | report |
| result | via without return vias, 0.04 mm, set F | \|S21\| in dB, 0.25 GHz | -0.0498191 |  | report |
| result | via without return vias, 0.04 mm, set F | \|S11\| in dB, 0.25 GHz | -35.6048 |  | report |
| result | via without return vias, 0.04 mm, set F | power into the plane pairs / incident, 0.25 GHz | 0.0111306 |  | report |
| result | via without return vias, 0.04 mm, set F | excess delay -angle(S21) / omega, 0.25 GHz, ps | 22.1144 |  | report |
| result | via without return vias, 0.04 mm, set F | \|S21\| in dB, 1 GHz | -0.205917 |  | report |
| result | via without return vias, 0.04 mm, set F | \|S11\| in dB, 1 GHz | -26.6249 |  | report |
| result | via without return vias, 0.04 mm, set F | power into the plane pairs / incident, 1 GHz | 0.0441323 |  | report |
| result | via without return vias, 0.04 mm, set F | excess delay -angle(S21) / omega, 1 GHz, ps | 18.8686 |  | report |
| result | via without return vias, 0.04 mm, set F | \|S21\| in dB, 5 GHz | -0.945001 |  | report |
| result | via without return vias, 0.04 mm, set F | \|S11\| in dB, 5 GHz | -18.1107 |  | report |
| result | via without return vias, 0.04 mm, set F | power into the plane pairs / incident, 5 GHz | 0.180098 |  | report |
| result | via without return vias, 0.04 mm, set F | excess delay -angle(S21) / omega, 5 GHz, ps | 14.9217 |  | report |
| result | via without return vias, 0.04 mm, set F | \|S21\| in dB, 10 GHz | -1.68489 |  | report |
| result | via without return vias, 0.04 mm, set F | \|S11\| in dB, 10 GHz | -15.5625 |  | report |
| result | via without return vias, 0.04 mm, set F | power into the plane pairs / incident, 10 GHz | 0.29378 |  | report |
| result | via without return vias, 0.04 mm, set F | excess delay -angle(S21) / omega, 10 GHz, ps | 13.4495 |  | report |
| result | via without return vias, 0.04 mm, set F | \|S21\| in dB, 20 GHz | -3.06406 |  | report |
| result | via without return vias, 0.04 mm, set F | \|S11\| in dB, 20 GHz | -13.6423 |  | report |
| result | via without return vias, 0.04 mm, set F | power into the plane pairs / incident, 20 GHz | 0.462923 |  | report |
| result | via without return vias, 0.04 mm, set F | excess delay -angle(S21) / omega, 20 GHz, ps | 12.3791 |  | report |
| result | via without return vias, 0.04 mm, set F | largest power into the plane pairs / incident | 0.462923 |  | report |
| result | via without return vias, 0.04 mm, set F | frequency of that, GHz | 20 |  | report |
| result | via without return vias, 0.04 mm, set F | largest \|A/B\| of the L6 port, source on L1, dB (the wave back from the +z absorbing layer) | -82.879 |  | report |
| TDR | via without return vias, 0.04 mm, set F, 80 ps edge | highest Z(t) from the edge's middle to 0.6 ns, ohm; its time, ps | 56.8601; 40.47 |  | report |
| TDR | via without return vias, 0.04 mm, set F, 80 ps edge | lowest Z(t) from the edge's middle to 0.6 ns, ohm; its time, ps | 50.3553; 599.6 |  | report |
| TDR | via without return vias, 0.04 mm, set F, 80 ps edge | Z at 0.6 ns, ohm | 50.3553 |  | report |
| TDR | via without return vias, 0.04 mm, set F, 80 ps edge | largest \|Z(t) - Z(t) with the lowest S held to DC\|, ohm | 0.623673 |  | report |
| line | L1 line in the via model, 0.04 mm, set F | Zc at 1 GHz, ohm | 48.0962 |  | report |
| line | L1 line in the via model, 0.04 mm, set F | corrected eps_eff at 1 GHz | 2.9179 |  | report |
| line | L1 line in the via model, 0.04 mm, set F | Zc / Zc of Phase 3 (15 h box, 0.02 mm) - 1 | -0.00211052 |  | report |
| line | L1 line in the via model, 0.04 mm, set F | eps_eff / eps_eff of Phase 3 - 1 | 0.0149961 |  | report |
| LC | via with return vias, 0.04 mm, set F, 0.25 to 5 GHz | pi network C/2 - L - C/2: C, pF | 0.259598 |  | report |
| LC | via with return vias, 0.04 mm, set F, 0.25 to 5 GHz | pi network: L, nH | 0.600591 |  | report |
| LC | via with return vias, 0.04 mm, set F, 0.25 to 5 GHz | pi network: largest \|S - S of the network\| | 0.00921684 |  | report |
| LC | Johnson and Graham, round barrel, pad and antipad of the squares' equivalent radius | round diameters of barrel, pad, antipad, mm | 0.295, 0.590, 0.944 |  | report |
| LC | Johnson and Graham, round barrel, pad and antipad of the squares' equivalent radius | L = 5.08 h (ln(4 h / d) + 1), nH | 1.26404 |  | report |
| LC | Johnson and Graham, round barrel, pad and antipad of the squares' equivalent radius | C = 1.41 eps_r T D1 / (D2 - D1), pF | 0.606189 |  | report |
| record | via without return vias, 0.04 mm | largest \|change of S\| with records twice as long, set F, 0.25 GHz | 0.000214891 |  | report |
| record | via without return vias, 0.04 mm | largest \|change of S\| with records twice as long, set F, 1 GHz | 1.70997e-05 |  | report |
| record | via without return vias, 0.04 mm | largest \|change of S\| with records twice as long, set F, over 0.25 to 20 GHz | 0.000214891 |  | report |
| record | via without return vias, 0.04 mm | largest \|change of S\| with records twice as long, set N, 0.25 GHz | 0.000211025 |  | report |
| record | via without return vias, 0.04 mm | largest \|change of S\| with records twice as long, set N, 1 GHz | 1.61886e-05 |  | report |
| record | via without return vias, 0.04 mm | largest \|change of S\| with records twice as long, set N, over 0.25 to 20 GHz | 0.000211025 |  | report |

| run | precision | cells | points | steps | solver_s | mcell_s |
|---|---|---|---|---|---|---|
| via with return vias, 0.0566 mm | float64 | 53x48x400 | 1061046 | 16000 | 220.5 | 77 |
| via with return vias, 0.0566 mm | float64 | 53x48x400 | 1061046 | 16000 | 246.7 | 69 |
| via without return vias, 0.0566 mm | float64 | 53x48x400 | 1061046 | 38000 | 429.7 | 94 |
| via without return vias, 0.0566 mm | float64 | 53x48x400 | 1061046 | 38000 | 385.6 | 105 |
| via with return vias, 0.08 mm | float64 | 39x46x388 | 731320 | 14000 | 97.4 | 105 |
| via with return vias, 0.08 mm | float64 | 39x46x388 | 731320 | 14000 | 107.3 | 95 |
| via with return vias, 0.04 mm | float64 | 56x60x404 | 1408185 | 18000 | 237.8 | 107 |
| via with return vias, 0.04 mm | float64 | 56x60x404 | 1408185 | 18000 | 256.0 | 99 |
| via without return vias, 0.04 mm | float64 | 56x60x404 | 1408185 | 88000 | 1207.9 | 103 |
| via without return vias, 0.04 mm | float64 | 56x60x404 | 1408185 | 88000 | 1238.5 | 100 |
| all runs, with setup and fits (wall time), on AC |  |  |  |  | 4528 |  |
