Written by `analysis/phase4_crosstalk.py --crosstalk` from the published modes of
`--modes` (`crosstalk_modes_frequencies.csv`): ideal resistors at the four ports,
and a step with an edge of 80 ps from 10 % to 90 %. Crosstalk in the rows is a
fraction of the incident step.

| test | case | measure | measured | limit | result |
|---|---|---|---|---|---|
| T21 | L3 stripline, s = 1 w, 50 mm, 50 ohm | (rho_e - rho_o) / 2, the plateau of NEXT | 0.0625384 |  | report |
| T21 | L3 stripline, s = 1 w, 50 mm, 50 ohm | largest \|NEXT(t) - (rho_e - rho_o) / 2\|, 4 sigma after the edge to 4 sigma before 2 T | 1.90804e-06 | 0.0001 | pass |
| T21 | L3 stripline, s = 2 w, 50 mm, 50 ohm | (rho_e - rho_o) / 2, the plateau of NEXT | 0.0178878 |  | report |
| T21 | L3 stripline, s = 2 w, 50 mm, 50 ohm | largest \|NEXT(t) - (rho_e - rho_o) / 2\|, 4 sigma after the edge to 4 sigma before 2 T | 5.4725e-07 | 0.0001 | pass |
| T21 | L3 stripline, s = 3 w, 50 mm, 50 ohm | (rho_e - rho_o) / 2, the plateau of NEXT | 0.00521634 |  | report |
| T21 | L3 stripline, s = 3 w, 50 mm, 50 ohm | largest \|NEXT(t) - (rho_e - rho_o) / 2\|, 4 sigma after the edge to 4 sigma before 2 T | 1.5962e-07 | 0.0001 | pass |
| T21 | L1 microstrip, s = 1 w, R = sqrt(Ze Zo) at 1 GHz = 48.7315 ohm | peak FEXT at 5 mm; at 10 mm | -0.0219254; -0.0436244 | both < 0 | pass |
| T21 | L1 microstrip, s = 1 w, R = sqrt(Ze Zo) at 1 GHz = 48.7315 ohm | peak FEXT at 10 mm / at 5 mm | 1.98967 |  | report |
| T21 | L1 microstrip, s = 1 w, R = sqrt(Ze Zo) at 1 GHz = 48.7315 ohm | \|peak FEXT at 10 mm / at 5 mm - 2\| | 0.0103277 | 0.1 | pass |
| report | L1 microstrip, s = 1 w | Lm / L; Cm / C, Phase 1 | 0.204699; 0.0837647 |  | report |
| report | L1 microstrip, s = 1 w | Kb = (Lm / L + Cm / C) / 4, Phase 1 | 0.072116 |  | report |
| report | L1 microstrip, s = 1 w | peak NEXT at 100 mm, sqrt(Ze Zo) | 0.0727698 |  | report |
| report | L1 microstrip, s = 1 w | peak NEXT at 100 mm, 50 ohm | 0.0727578 |  | report |
| report | L1 microstrip, s = 1 w | Kf = (Cm / C - Lm / L) / 2 T_d / t_r at 10 mm, Phase 1, T_d = l sqrt(L C), 1 / t_r the edge's largest slope | -0.0433487 |  | report |
| report | L1 microstrip, s = 1 w | peak FEXT at 10 mm, sqrt(Ze Zo) | -0.0436244 |  | report |
| report | L1 microstrip, s = 1 w | first-order FEXT at 10 mm, -l (sqrt(eps_e) - sqrt(eps_o)) / (2 c) / (sigma sqrt(2 pi)), eps_eff at 1 GHz | -0.0438145 |  | report |
| report | L1 microstrip, s = 1 w | delay of the even mode minus the odd mode, 100 mm, eps_eff at 1 GHz, ps | 68.5585 |  | report |
| report | L1 microstrip, s = 1 w | peak FEXT at 10 mm, 50 ohm, published; Phase 1's static modes | -0.0426978; -0.0425538 |  | report |
| report | L1 microstrip, s = 1 w | largest \|FEXT(t), published - Phase 1's static modes\|, 10 mm, 50 ohm | 0.000152271 |  | report |
| report | L1 microstrip, s = 1 w | peak FEXT at 100 mm, 50 ohm, published; Phase 1's static modes | -0.360847; -0.360961 |  | report |
| report | L1 microstrip, s = 1 w | largest \|FEXT(t), published - Phase 1's static modes\|, 100 mm, 50 ohm | 0.00184616 |  | report |
| report | L1 microstrip, s = 2 w | Lm / L; Cm / C, Phase 1 | 0.0975448; 0.0289989 |  | report |
| report | L1 microstrip, s = 2 w | Kb = (Lm / L + Cm / C) / 4, Phase 1 | 0.0316359 |  | report |
| report | L1 microstrip, s = 2 w | peak NEXT at 100 mm, sqrt(Ze Zo) | 0.0317052 |  | report |
| report | L1 microstrip, s = 2 w | peak NEXT at 100 mm, 50 ohm | 0.0317049 |  | report |
| report | L1 microstrip, s = 2 w | Kf = (Cm / C - Lm / L) / 2 T_d / t_r at 10 mm, Phase 1, T_d = l sqrt(L C), 1 / t_r the edge's largest slope | -0.0245834 |  | report |
| report | L1 microstrip, s = 2 w | peak FEXT at 10 mm, sqrt(Ze Zo) | -0.0247154 |  | report |
| report | L1 microstrip, s = 2 w | first-order FEXT at 10 mm, -l (sqrt(eps_e) - sqrt(eps_o)) / (2 c) / (sigma sqrt(2 pi)), eps_eff at 1 GHz | -0.0246389 |  | report |
| report | L1 microstrip, s = 2 w | delay of the even mode minus the odd mode, 100 mm, eps_eff at 1 GHz, ps | 38.5535 |  | report |
| report | L1 microstrip, s = 2 w | peak FEXT at 10 mm, 50 ohm, published; Phase 1's static modes | -0.0246209; -0.0244846 |  | report |
| report | L1 microstrip, s = 2 w | largest \|FEXT(t), published - Phase 1's static modes\|, 10 mm, 50 ohm | 0.000140631 |  | report |
| report | L1 microstrip, s = 2 w | peak FEXT at 100 mm, 50 ohm, published; Phase 1's static modes | -0.231907; -0.231174 |  | report |
| report | L1 microstrip, s = 2 w | largest \|FEXT(t), published - Phase 1's static modes\|, 100 mm, 50 ohm | 0.00189925 |  | report |
| report | L1 microstrip, s = 3 w | Lm / L; Cm / C, Phase 1 | 0.0564678; 0.0144709 |  | report |
| report | L1 microstrip, s = 3 w | Kb = (Lm / L + Cm / C) / 4, Phase 1 | 0.0177347 |  | report |
| report | L1 microstrip, s = 3 w | peak NEXT at 100 mm, sqrt(Ze Zo) | 0.0177483 |  | report |
| report | L1 microstrip, s = 3 w | peak NEXT at 100 mm, 50 ohm | 0.0177483 |  | report |
| report | L1 microstrip, s = 3 w | Kf = (Cm / C - Lm / L) / 2 T_d / t_r at 10 mm, Phase 1, T_d = l sqrt(L C), 1 / t_r the edge's largest slope | -0.0150687 |  | report |
| report | L1 microstrip, s = 3 w | peak FEXT at 10 mm, sqrt(Ze Zo) | -0.0151876 |  | report |
| report | L1 microstrip, s = 3 w | first-order FEXT at 10 mm, -l (sqrt(eps_e) - sqrt(eps_o)) / (2 c) / (sigma sqrt(2 pi)), eps_eff at 1 GHz | -0.0150841 |  | report |
| report | L1 microstrip, s = 3 w | delay of the even mode minus the odd mode, 100 mm, eps_eff at 1 GHz, ps | 23.6028 |  | report |
| report | L1 microstrip, s = 3 w | peak FEXT at 10 mm, 50 ohm, published; Phase 1's static modes | -0.0151635; -0.0150361 |  | report |
| report | L1 microstrip, s = 3 w | largest \|FEXT(t), published - Phase 1's static modes\|, 10 mm, 50 ohm | 0.00012956 |  | report |
| report | L1 microstrip, s = 3 w | peak FEXT at 100 mm, 50 ohm, published; Phase 1's static modes | -0.148124; -0.147162 |  | report |
| report | L1 microstrip, s = 3 w | largest \|FEXT(t), published - Phase 1's static modes\|, 100 mm, 50 ohm | 0.00167456 |  | report |
| report | L3 stripline, s = 1 w | Lm / L; Cm / C, Phase 1 | 0.124596; 0.124596 |  | report |
| report | L3 stripline, s = 1 w | Kb = (Lm / L + Cm / C) / 4, Phase 1 | 0.0622979 |  | report |
| report | L3 stripline, s = 1 w | peak NEXT at 100 mm, sqrt(Ze Zo) | 0.0625415 |  | report |
| report | L3 stripline, s = 1 w | peak NEXT at 100 mm, 50 ohm | 0.0625383 |  | report |
| report | L3 stripline, s = 1 w | Kf = (Cm / C - Lm / L) / 2 T_d / t_r at 10 mm, Phase 1, T_d = l sqrt(L C), 1 / t_r the edge's largest slope | -2.35133e-14 |  | report |
| report | L3 stripline, s = 1 w | peak FEXT at 10 mm, sqrt(Ze Zo) | 7.74649e-18 |  | report |
| report | L3 stripline, s = 1 w | (rho_o^2 - rho_e^2) / 2, FEXT in 50 ohm, first arrival | 0.000888938 |  | report |
| report | L3 stripline, s = 1 w | peak FEXT at 100 mm, 50 ohm | 0.000888943 |  | report |
| report | L3 stripline, s = 2 w | Lm / L; Cm / C, Phase 1 | 0.0357642; 0.0357642 |  | report |
| report | L3 stripline, s = 2 w | Kb = (Lm / L + Cm / C) / 4, Phase 1 | 0.0178821 |  | report |
| report | L3 stripline, s = 2 w | peak NEXT at 100 mm, sqrt(Ze Zo) | 0.0178878 |  | report |
| report | L3 stripline, s = 2 w | peak NEXT at 100 mm, 50 ohm | 0.0178878 |  | report |
| report | L3 stripline, s = 2 w | Kf = (Cm / C - Lm / L) / 2 T_d / t_r at 10 mm, Phase 1, T_d = l sqrt(L C), 1 / t_r the edge's largest slope | -2.16887e-15 |  | report |
| report | L3 stripline, s = 2 w | peak FEXT at 10 mm, sqrt(Ze Zo) | -6.65084e-18 |  | report |
| report | L3 stripline, s = 2 w | (rho_o^2 - rho_e^2) / 2, FEXT in 50 ohm, first arrival | 1.88689e-05 |  | report |
| report | L3 stripline, s = 2 w | peak FEXT at 100 mm, 50 ohm | 1.8869e-05 |  | report |
| report | L3 stripline, s = 3 w | Lm / L; Cm / C, Phase 1 | 0.0104324; 0.0104324 |  | report |
| report | L3 stripline, s = 3 w | Kb = (Lm / L + Cm / C) / 4, Phase 1 | 0.0052162 |  | report |
| report | L3 stripline, s = 3 w | peak NEXT at 100 mm, sqrt(Ze Zo) | 0.00521633 |  | report |
| report | L3 stripline, s = 3 w | peak NEXT at 100 mm, 50 ohm | 0.00521633 |  | report |
| report | L3 stripline, s = 3 w | Kf = (Cm / C - Lm / L) / 2 T_d / t_r at 10 mm, Phase 1, T_d = l sqrt(L C), 1 / t_r the edge's largest slope | 2.26841e-15 |  | report |
| report | L3 stripline, s = 3 w | peak FEXT at 10 mm, sqrt(Ze Zo) | -1.64902e-17 |  | report |
| report | L3 stripline, s = 3 w | (rho_o^2 - rho_e^2) / 2, FEXT in 50 ohm, first arrival | -9.79858e-08 |  | report |
| report | L3 stripline, s = 3 w | peak FEXT at 100 mm, 50 ohm | -9.79863e-08 |  | report |

Peak crosstalk of the step, in % of the incident step, with its sign.

| pair | length, mm | NEXT, 50 ohm | FEXT, 50 ohm | sqrt(Ze Zo), ohm | NEXT, sqrt(Ze Zo) | FEXT, sqrt(Ze Zo) |
|---|---|---|---|---|---|---|
| L1 microstrip, s = 1 w | 1 | 1.024 | -0.4181 | 48.7315 | 1.034 | -0.4442 |
| L1 microstrip, s = 1 w | 2 | 2.014 | -0.8372 | 48.7315 | 2.035 | -0.886 |
| L1 microstrip, s = 1 w | 5 | 4.522 | -2.106 | 48.7315 | 4.56 | -2.193 |
| L1 microstrip, s = 1 w | 10 | 6.684 | -4.27 | 48.7315 | 6.707 | -4.362 |
| L1 microstrip, s = 1 w | 20 | 7.271 | -8.577 | 48.7315 | 7.272 | -8.672 |
| L1 microstrip, s = 1 w | 50 | 7.276 | -20.69 | 48.7315 | 7.277 | -20.78 |
| L1 microstrip, s = 1 w | 100 | 7.276 | -36.08 | 48.7315 | 7.277 | -36.18 |
| L1 microstrip, s = 2 w | 1 | 0.4528 | -0.2456 | 49.6961 | 0.4543 | -0.2483 |
| L1 microstrip, s = 2 w | 2 | 0.8912 | -0.4913 | 49.6961 | 0.894 | -0.4964 |
| L1 microstrip, s = 2 w | 5 | 2.001 | -1.229 | 49.6961 | 2.006 | -1.238 |
| L1 microstrip, s = 2 w | 10 | 2.937 | -2.462 | 49.6961 | 2.94 | -2.472 |
| L1 microstrip, s = 2 w | 20 | 3.169 | -4.924 | 49.6961 | 3.169 | -4.934 |
| L1 microstrip, s = 2 w | 50 | 3.17 | -12.16 | 49.6961 | 3.171 | -12.17 |
| L1 microstrip, s = 2 w | 100 | 3.17 | -23.19 | 49.6961 | 3.171 | -23.2 |
| L1 microstrip, s = 3 w | 1 | 0.2551 | -0.1516 | 49.8610 | 0.2556 | -0.1523 |
| L1 microstrip, s = 3 w | 2 | 0.5021 | -0.3032 | 49.8610 | 0.5029 | -0.3045 |
| L1 microstrip, s = 3 w | 5 | 1.126 | -0.758 | 49.8610 | 1.128 | -0.7603 |
| L1 microstrip, s = 3 w | 10 | 1.649 | -1.516 | 49.8610 | 1.65 | -1.519 |
| L1 microstrip, s = 3 w | 20 | 1.774 | -3.033 | 49.8610 | 1.774 | -3.035 |
| L1 microstrip, s = 3 w | 50 | 1.775 | -7.546 | 49.8610 | 1.775 | -7.548 |
| L1 microstrip, s = 3 w | 100 | 1.775 | -14.81 | 49.8610 | 1.775 | -14.81 |
| L3 stripline, s = 1 w | 1 | 1.088 | 0.01552 | 49.2915 | 1.088 | -1.23e-16 |
| L3 stripline, s = 1 w | 2 | 2.124 | 0.03026 | 49.2915 | 2.124 | -2.146e-16 |
| L3 stripline, s = 1 w | 5 | 4.545 | 0.06465 | 49.2915 | 4.545 | -4.686e-16 |
| L3 stripline, s = 1 w | 10 | 6.075 | 0.08636 | 49.2915 | 6.076 | 7.746e-16 |
| L3 stripline, s = 1 w | 20 | 6.254 | 0.08889 | 49.2915 | 6.254 | 1.185e-15 |
| L3 stripline, s = 1 w | 50 | 6.254 | 0.08889 | 49.2915 | 6.254 | -1.946e-15 |
| L3 stripline, s = 1 w | 100 | 6.254 | 0.08889 | 49.2915 | 6.254 | -2.586e-15 |
| L3 stripline, s = 2 w | 1 | 0.3101 | 0.0003273 | 49.9473 | 0.3101 | 1.351e-16 |
| L3 stripline, s = 2 w | 2 | 0.6058 | 0.000639 | 49.9473 | 0.6058 | -2.934e-16 |
| L3 stripline, s = 2 w | 5 | 1.299 | 0.001371 | 49.9473 | 1.299 | -4.995e-16 |
| L3 stripline, s = 2 w | 10 | 1.738 | 0.001833 | 49.9473 | 1.738 | -6.651e-16 |
| L3 stripline, s = 2 w | 20 | 1.789 | 0.001887 | 49.9473 | 1.789 | -1.399e-15 |
| L3 stripline, s = 2 w | 50 | 1.789 | 0.001887 | 49.9473 | 1.789 | -2.163e-15 |
| L3 stripline, s = 2 w | 100 | 1.789 | 0.001887 | 49.9473 | 1.789 | -2.756e-15 |
| L3 stripline, s = 3 w | 1 | 0.09041 | -1.699e-06 | 50.0009 | 0.09041 | -2.707e-16 |
| L3 stripline, s = 3 w | 2 | 0.1766 | -3.317e-06 | 50.0009 | 0.1766 | -5.222e-16 |
| L3 stripline, s = 3 w | 5 | 0.3788 | -7.117e-06 | 50.0009 | 0.3788 | -1.526e-15 |
| L3 stripline, s = 3 w | 10 | 0.5067 | -9.518e-06 | 50.0009 | 0.5067 | -1.649e-15 |
| L3 stripline, s = 3 w | 20 | 0.5216 | -9.799e-06 | 50.0009 | 0.5216 | -2.24e-15 |
| L3 stripline, s = 3 w | 50 | 0.5216 | -9.799e-06 | 50.0009 | 0.5216 | -2.263e-15 |
| L3 stripline, s = 3 w | 100 | 0.5216 | -9.799e-06 | 50.0009 | 0.5216 | 2.237e-15 |

NEXT = |S31| and FEXT = |S41| in 50 ohm, in dB, 0.05 to 20 GHz.

| pair | length, mm | \|S31\| at 1 GHz | largest \|S31\| | \|S41\| at 1 GHz | \|S41\| at 20 GHz |
|---|---|---|---|---|---|
| L1 microstrip, s = 1 w | 1 | -45.94 | -20.39 | -53.78 | -27.24 |
| L1 microstrip, s = 1 w | 2 | -39.92 | -16.77 | -47.76 | -21.18 |
| L1 microstrip, s = 1 w | 5 | -32.00 | -16.81 | -39.80 | -13.03 |
| L1 microstrip, s = 1 w | 10 | -26.12 | -16.86 | -33.77 | -7.29 |
| L1 microstrip, s = 1 w | 20 | -20.67 | -16.87 | -27.71 | -2.21 |
| L1 microstrip, s = 1 w | 50 | -16.99 | -16.66 | -19.50 | -2.18 |
| L1 microstrip, s = 1 w | 100 | -27.46 | -16.71 | -13.39 | -0.26 |
| L1 microstrip, s = 2 w | 1 | -53.05 | -27.21 | -58.42 | -31.74 |
| L1 microstrip, s = 2 w | 2 | -47.03 | -23.60 | -52.40 | -25.77 |
| L1 microstrip, s = 2 w | 5 | -39.11 | -23.86 | -44.44 | -17.79 |
| L1 microstrip, s = 2 w | 10 | -33.23 | -23.94 | -38.41 | -11.86 |
| L1 microstrip, s = 2 w | 20 | -27.76 | -23.98 | -32.39 | -6.16 |
| L1 microstrip, s = 2 w | 50 | -24.14 | -23.99 | -24.38 | -0.35 |
| L1 microstrip, s = 2 w | 100 | -33.01 | -23.75 | -18.36 | -5.54 |
| L1 microstrip, s = 3 w | 1 | -58.06 | -31.90 | -62.63 | -35.72 |
| L1 microstrip, s = 3 w | 2 | -52.05 | -28.30 | -56.61 | -29.76 |
| L1 microstrip, s = 3 w | 5 | -44.13 | -28.78 | -48.65 | -21.79 |
| L1 microstrip, s = 3 w | 10 | -38.24 | -28.64 | -42.63 | -15.81 |
| L1 microstrip, s = 3 w | 20 | -32.77 | -28.92 | -36.61 | -9.92 |
| L1 microstrip, s = 3 w | 50 | -29.16 | -29.01 | -28.63 | -2.78 |
| L1 microstrip, s = 3 w | 100 | -37.70 | -28.24 | -22.61 | -0.01 |
| L3 stripline, s = 1 w | 1 | -45.36 | -20.48 | -82.28 | -57.43 |
| L3 stripline, s = 1 w | 2 | -39.35 | -18.09 | -76.26 | -55.16 |
| L3 stripline, s = 1 w | 5 | -31.45 | -18.09 | -68.37 | -55.83 |
| L3 stripline, s = 1 w | 10 | -25.64 | -18.09 | -62.57 | -57.61 |
| L3 stripline, s = 1 w | 20 | -20.48 | -18.09 | -57.43 | -55.11 |
| L3 stripline, s = 1 w | 50 | -19.60 | -18.09 | -56.56 | -56.37 |
| L3 stripline, s = 1 w | 100 | -18.86 | -18.09 | -55.83 | -56.13 |
| L3 stripline, s = 2 w | 1 | -56.27 | -31.34 | -115.80 | -90.88 |
| L3 stripline, s = 2 w | 2 | -50.26 | -28.93 | -109.79 | -88.56 |
| L3 stripline, s = 2 w | 5 | -42.35 | -28.93 | -101.89 | -89.25 |
| L3 stripline, s = 2 w | 10 | -36.54 | -28.93 | -96.07 | -91.07 |
| L3 stripline, s = 2 w | 20 | -31.34 | -28.93 | -90.88 | -88.51 |
| L3 stripline, s = 2 w | 50 | -30.46 | -28.93 | -90.00 | -89.80 |
| L3 stripline, s = 2 w | 100 | -29.71 | -28.93 | -89.25 | -89.55 |
| L3 stripline, s = 3 w | 1 | -66.97 | -42.05 | -161.50 | -136.57 |
| L3 stripline, s = 3 w | 2 | -60.96 | -39.63 | -155.49 | -134.25 |
| L3 stripline, s = 3 w | 5 | -53.06 | -39.63 | -147.58 | -134.94 |
| L3 stripline, s = 3 w | 10 | -47.24 | -39.63 | -141.76 | -136.76 |
| L3 stripline, s = 3 w | 20 | -42.05 | -39.63 | -136.57 | -134.20 |
| L3 stripline, s = 3 w | 50 | -41.17 | -39.63 | -135.69 | -135.49 |
| L3 stripline, s = 3 w | 100 | -40.41 | -39.63 | -134.94 | -135.24 |
