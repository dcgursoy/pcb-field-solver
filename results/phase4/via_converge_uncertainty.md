Written by `analysis/phase4_via_uncertainty.py`.

| test | case | measure | measured | limit | result |
|---|---|---|---|---|---|
| change | with return vias | 80 to 40 um, all axes (d1 of T28): largest \|change of S\| | 0.0316938 |  | report |
| change | with return vias | 80 to 40 um, all axes (d1 of T28): frequency, GHz; entry | 20; S21 |  | report |
| change | with return vias | 80 to 40 um, all axes (d1 of T28): largest of S21 | 0.0316938 |  | report |
| change | with return vias | 40 to 20 um, all axes (d2 of T28): largest \|change of S\| | 0.0137537 |  | report |
| change | with return vias | 40 to 20 um, all axes (d2 of T28): frequency, GHz; entry | 20; S11 |  | report |
| change | with return vias | 40 to 20 um, all axes (d2 of T28): largest of S21 | 0.0102987 |  | report |
| change | with return vias | S11 at 0.25 GHz: d1; d2; d2 / d1 | 0.0002235; 0.0001622; 0.726 |  | report |
| change | with return vias | S11 at 1 GHz: d1; d2; d2 / d1 | 0.0007824; 0.0006696; 0.856 |  | report |
| change | with return vias | S11 at 5 GHz: d1; d2; d2 / d1 | 0.003304; 0.003336; 1.01 |  | report |
| change | with return vias | S11 at 10 GHz: d1; d2; d2 / d1 | 0.003098; 0.006788; 2.19 |  | report |
| change | with return vias | S11 at 20 GHz: d1; d2; d2 / d1 | 0.01505; 0.01375; 0.914 |  | report |
| change | with return vias | S11: smallest; largest d2 / d1 at any frequency | 0.726; 99.2 |  | report |
| change | with return vias | S11: frequencies with d2 >= d1, GHz | 4.9 to 19.4 |  | report |
| change | with return vias | S21 at 0.25 GHz: d1; d2; d2 / d1 | 0.0003705; 8.433e-05; 0.228 |  | report |
| change | with return vias | S21 at 1 GHz: d1; d2; d2 / d1 | 0.001537; 0.000538; 0.35 |  | report |
| change | with return vias | S21 at 5 GHz: d1; d2; d2 / d1 | 0.007722; 0.002629; 0.341 |  | report |
| change | with return vias | S21 at 10 GHz: d1; d2; d2 / d1 | 0.01568; 0.005222; 0.333 |  | report |
| change | with return vias | S21 at 20 GHz: d1; d2; d2 / d1 | 0.03169; 0.0103; 0.325 |  | report |
| change | with return vias | S21: smallest; largest d2 / d1 at any frequency | 0.228; 0.35 |  | report |
| change | with return vias | S21: frequencies with d2 >= d1, GHz | none |  | report |
| change | with return vias | S22 at 0.25 GHz: d1; d2; d2 / d1 | 0.0002233; 0.0001616; 0.724 |  | report |
| change | with return vias | S22 at 1 GHz: d1; d2; d2 / d1 | 0.0007828; 0.0006695; 0.855 |  | report |
| change | with return vias | S22 at 5 GHz: d1; d2; d2 / d1 | 0.003349; 0.003323; 0.992 |  | report |
| change | with return vias | S22 at 10 GHz: d1; d2; d2 / d1 | 0.003512; 0.006681; 1.9 |  | report |
| change | with return vias | S22 at 20 GHz: d1; d2; d2 / d1 | 0.01278; 0.01279; 1 |  | report |
| change | with return vias | S22: smallest; largest d2 / d1 at any frequency | 0.724; 5.66 |  | report |
| change | with return vias | S22: frequencies with d2 >= d1, GHz | 5.15 to 20 |  | report |
| change | with return vias | largest d2 / u of the 40 um grid (B-020), any frequency | 0.584526 |  | report |
| change | with return vias | error at 40 um by the rule of D-035, 3 d2, / u of the 40 um grid, largest; at 20 GHz | 1.75; 1.75 |  | report |
| change | with return vias | share of the frequencies where 3 d2 is above u of the 40 um grid | 0.994949 |  | report |
| change | with return vias | S21 at 20 GHz, y alone, 2 to 4; 4 to 6 cells under the trace; ratio | 0.00438; 0.00217; 2.01 |  | report |
| S11 | with return vias | \|S11\| at 5; 10; 20 GHz, 80 um | 0.0037; 0.0107; 0.0506 |  | report |
| S11 | with return vias | \|S11\| at 5; 10; 20 GHz, 40 um | 0.0055; 0.0119; 0.0404 |  | report |
| S11 | with return vias | \|S11\| at 5; 10; 20 GHz, 20 um | 0.0038; 0.0105; 0.0362 |  | report |
| reference | with return vias, not a test | Zc of the line at 1 GHz, 80; 40; 20 um, ohm | 46.6152; 48.0962; 49.1387 |  | report |
| reference | with return vias, not a test | 40 to 20 um, S referred to 49.937 ohm on both: largest \|change of S\| | 0.0117145 |  | report |
| reference | with return vias, not a test | 40 to 20 um, S referred to 49.937 ohm on both: frequency, GHz; entry | 20; S21 |  | report |
| reference | with return vias, not a test | referred to 49.937 ohm, S11 at 0.25 GHz: d1; d2; d2 / d1 | 0.0008627; 0.0004034; 0.468 |  | report |
| reference | with return vias, not a test | referred to 49.937 ohm, S11 at 1 GHz: d1; d2; d2 / d1 | 0.003359; 0.001031; 0.307 |  | report |
| reference | with return vias, not a test | referred to 49.937 ohm, S11 at 5 GHz: d1; d2; d2 / d1 | 0.01574; 0.004881; 0.31 |  | report |
| reference | with return vias, not a test | referred to 49.937 ohm, S11 at 10 GHz: d1; d2; d2 / d1 | 0.02564; 0.008205; 0.32 |  | report |
| reference | with return vias, not a test | referred to 49.937 ohm, S11 at 20 GHz: d1; d2; d2 / d1 | 0.01317; 0.005674; 0.431 |  | report |
| reference | with return vias, not a test | referred to 49.937 ohm, S11: smallest; largest d2 / d1 at any frequency | 0.304; 0.468 |  | report |
| reference | with return vias, not a test | referred to 49.937 ohm, S11: frequencies with d2 >= d1, GHz | none |  | report |
| reference | with return vias, not a test | referred to 49.937 ohm, S21 at 0.25 GHz: d1; d2; d2 / d1 | 0.0004062; 8.685e-05; 0.214 |  | report |
| reference | with return vias, not a test | referred to 49.937 ohm, S21 at 1 GHz: d1; d2; d2 / d1 | 0.001686; 0.0005461; 0.324 |  | report |
| reference | with return vias, not a test | referred to 49.937 ohm, S21 at 5 GHz: d1; d2; d2 / d1 | 0.008486; 0.002753; 0.324 |  | report |
| reference | with return vias, not a test | referred to 49.937 ohm, S21 at 10 GHz: d1; d2; d2 / d1 | 0.01696; 0.00564; 0.332 |  | report |
| reference | with return vias, not a test | referred to 49.937 ohm, S21 at 20 GHz: d1; d2; d2 / d1 | 0.0339; 0.01171; 0.346 |  | report |
| reference | with return vias, not a test | referred to 49.937 ohm, S21: smallest; largest d2 / d1 at any frequency | 0.214; 0.346 |  | report |
| reference | with return vias, not a test | referred to 49.937 ohm, S21: frequencies with d2 >= d1, GHz | none |  | report |
| reference | with return vias, not a test | referred to 49.937 ohm, S22 at 0.25 GHz: d1; d2; d2 / d1 | 0.0008625; 0.000403; 0.467 |  | report |
| reference | with return vias, not a test | referred to 49.937 ohm, S22 at 1 GHz: d1; d2; d2 / d1 | 0.00336; 0.001031; 0.307 |  | report |
| reference | with return vias, not a test | referred to 49.937 ohm, S22 at 5 GHz: d1; d2; d2 / d1 | 0.01578; 0.004895; 0.31 |  | report |
| reference | with return vias, not a test | referred to 49.937 ohm, S22 at 10 GHz: d1; d2; d2 / d1 | 0.02599; 0.008325; 0.32 |  | report |
| reference | with return vias, not a test | referred to 49.937 ohm, S22 at 20 GHz: d1; d2; d2 / d1 | 0.01669; 0.006948; 0.416 |  | report |
| reference | with return vias, not a test | referred to 49.937 ohm, S22: smallest; largest d2 / d1 at any frequency | 0.304; 0.467 |  | report |
| reference | with return vias, not a test | referred to 49.937 ohm, S22: frequencies with d2 >= d1, GHz | none |  | report |
| result | with return vias, 20 um, set F | uncertainty u of S, 0.25 GHz | 0.000324343 |  | report |
| result | with return vias, 20 um, set F | \|S21\| in dB, 0.25 GHz | -0.00125492 |  | report |
| result | with return vias, 20 um, set F | \|S21\| - u; \|S21\| + u in dB, 0.25 GHz | -0.004073; 0.001562 |  | report |
| result | with return vias, 20 um, set F | \|S11\| in dB, 0.25 GHz | -68.4799 |  | report |
| result | with return vias, 20 um, set F | \|S11\| - u; \|S11\| + u in dB, 0.25 GHz | -85.62; -63.09 |  | report |
| result | with return vias, 20 um, set F | \|S22\| in dB, 0.25 GHz | -68.3973 |  | report |
| result | with return vias, 20 um, set F | \|S22\| - u; \|S22\| + u in dB, 0.25 GHz | -85.04; -63.04 |  | report |
| result | with return vias, 20 um, set F | power into the plane pairs / incident, 0.25 GHz | 0.000289 +- 0.00065 |  | report |
| result | with return vias, 20 um, set F | excess delay -angle(S21) / omega, ps, 0.25 GHz | 12.53 +- 0.21 |  | report |
| result | with return vias, 20 um, set F | uncertainty u of S, 1 GHz | 0.00133924 |  | report |
| result | with return vias, 20 um, set F | \|S21\| in dB, 1 GHz | -0.00435761 |  | report |
| result | with return vias, 20 um, set F | \|S21\| - u; \|S21\| + u in dB, 1 GHz | -0.016; 0.007273 |  | report |
| result | with return vias, 20 um, set F | \|S11\| in dB, 1 GHz | -62.5988 |  | report |
| result | with return vias, 20 um, set F | \|S11\| - u; \|S11\| + u in dB, 1 GHz | not resolved; -53.64 |  | report |
| result | with return vias, 20 um, set F | \|S22\| in dB, 1 GHz | -61.3037 |  | report |
| result | with return vias, 20 um, set F | \|S22\| - u; \|S22\| + u in dB, 1 GHz | not resolved; -53.15 |  | report |
| result | with return vias, 20 um, set F | power into the plane pairs / incident, 1 GHz | 0.001 +- 0.0027 |  | report |
| result | with return vias, 20 um, set F | excess delay -angle(S21) / omega, ps, 1 GHz | 12.49 +- 0.21 |  | report |
| result | with return vias, 20 um, set F | uncertainty u of S, 5 GHz | 0.00667176 |  | report |
| result | with return vias, 20 um, set F | \|S21\| in dB, 5 GHz | -0.0534541 |  | report |
| result | with return vias, 20 um, set F | \|S21\| - u; \|S21\| + u in dB, 5 GHz | -0.112; 0.004659 |  | report |
| result | with return vias, 20 um, set F | \|S11\| in dB, 5 GHz | -48.4833 |  | report |
| result | with return vias, 20 um, set F | \|S11\| - u; \|S11\| + u in dB, 5 GHz | not resolved; -39.63 |  | report |
| result | with return vias, 20 um, set F | \|S22\| in dB, 5 GHz | -41.5193 |  | report |
| result | with return vias, 20 um, set F | \|S22\| - u; \|S22\| + u in dB, 5 GHz | -55.27; -36.44 |  | report |
| result | with return vias, 20 um, set F | power into the plane pairs / incident, 5 GHz | 0.0122 +- 0.013 |  | report |
| result | with return vias, 20 um, set F | excess delay -angle(S21) / omega, ps, 5 GHz | 12.45 +- 0.21 |  | report |
| result | with return vias, 20 um, set F | uncertainty u of S, 10 GHz | 0.013576 |  | report |
| result | with return vias, 20 um, set F | \|S21\| in dB, 10 GHz | -0.185174 |  | report |
| result | with return vias, 20 um, set F | \|S21\| - u; \|S21\| + u in dB, 10 GHz | -0.3065; -0.06554 |  | report |
| result | with return vias, 20 um, set F | \|S11\| in dB, 10 GHz | -39.5471 |  | report |
| result | with return vias, 20 um, set F | \|S11\| - u; \|S11\| + u in dB, 10 GHz | not resolved; -32.36 |  | report |
| result | with return vias, 20 um, set F | \|S22\| in dB, 10 GHz | -30.7202 |  | report |
| result | with return vias, 20 um, set F | \|S22\| - u; \|S22\| + u in dB, 10 GHz | -36.18; -27.4 |  | report |
| result | with return vias, 20 um, set F | power into the plane pairs / incident, 10 GHz | 0.0416 +- 0.027 |  | report |
| result | with return vias, 20 um, set F | excess delay -angle(S21) / omega, ps, 10 GHz | 12.50 +- 0.22 |  | report |
| result | with return vias, 20 um, set F | uncertainty u of S, 20 GHz | 0.0275074 |  | report |
| result | with return vias, 20 um, set F | \|S21\| in dB, 20 GHz | -0.883821 |  | report |
| result | with return vias, 20 um, set F | \|S21\| - u; \|S21\| + u in dB, 20 GHz | -1.152; -0.6233 |  | report |
| result | with return vias, 20 um, set F | \|S11\| in dB, 20 GHz | -28.8193 |  | report |
| result | with return vias, 20 um, set F | \|S11\| - u; \|S11\| + u in dB, 20 GHz | -41.19; -23.91 |  | report |
| result | with return vias, 20 um, set F | \|S22\| in dB, 20 GHz | -19.3334 |  | report |
| result | with return vias, 20 um, set F | \|S22\| - u; \|S22\| + u in dB, 20 GHz | -21.89; -17.36 |  | report |
| result | with return vias, 20 um, set F | power into the plane pairs / incident, 20 GHz | 0.183 +- 0.052 |  | report |
| result | with return vias, 20 um, set F | excess delay -angle(S21) / omega, ps, 20 GHz | 12.78 +- 0.24 |  | report |
| result | with return vias, 20 um, set F | highest frequency with \|S11\| <= u, GHz | 14.65 |  | report |
| result | with return vias, 20 um, set F | highest frequency with \|S22\| <= u, GHz | 3.5 |  | report |
| result | with return vias, 20 um, set F | highest frequency with the power <= its uncertainty, GHz | 5.65 |  | report |
| TDR | with return vias | highest Z(t), 80 um, ohm | 50.0682 |  | report |
| TDR | with return vias | highest Z(t) - Z0, 80 um, ohm | 0.131187 |  | report |
| TDR | with return vias | highest Z(t), 40 um, ohm | 50.1803 |  | report |
| TDR | with return vias | highest Z(t) - Z0, 40 um, ohm | 0.243269 |  | report |
| TDR | with return vias | highest Z(t), 20 um, published, ohm | 50.0859 |  | report |
| TDR | with return vias | highest Z(t) - Z0, 20 um, published, ohm | 0.14891 |  | report |
| TDR | with return vias | uncertainty of Z(t) at the published peak, ohm | 0.15425 |  | report |
| TDR | with return vias | largest uncertainty of Z(t), ohm | 0.269755 |  | report |
| change | without return vias | 40 to 20 um, all axes (d2 of T28): largest \|change of S\| | 0.0102275 |  | report |
| change | without return vias | 40 to 20 um, all axes (d2 of T28): frequency, GHz; entry | 20; S11 |  | report |
| change | without return vias | 40 to 20 um, all axes (d2 of T28): largest of S21 | 0.00712817 |  | report |
| change | without return vias | S11 at 0.25 GHz: d2 | 0.0004965 |  | report |
| change | without return vias | S11 at 1 GHz: d2 | 0.001582 |  | report |
| change | without return vias | S11 at 5 GHz: d2 | 0.004779 |  | report |
| change | without return vias | S11 at 10 GHz: d2 | 0.006964 |  | report |
| change | without return vias | S11 at 20 GHz: d2 | 0.01023 |  | report |
| change | without return vias | S21 at 0.25 GHz: d2 | 0.0005003 |  | report |
| change | without return vias | S21 at 1 GHz: d2 | 0.001459 |  | report |
| change | without return vias | S21 at 5 GHz: d2 | 0.004184 |  | report |
| change | without return vias | S21 at 10 GHz: d2 | 0.005675 |  | report |
| change | without return vias | S21 at 20 GHz: d2 | 0.007128 |  | report |
| change | without return vias | S22 at 0.25 GHz: d2 | 0.0004964 |  | report |
| change | without return vias | S22 at 1 GHz: d2 | 0.001582 |  | report |
| change | without return vias | S22 at 5 GHz: d2 | 0.004753 |  | report |
| change | without return vias | S22 at 10 GHz: d2 | 0.006806 |  | report |
| change | without return vias | S22 at 20 GHz: d2 | 0.009362 |  | report |
| change | without return vias | largest d2 / u of the 40 um grid (B-020), any frequency | 0.618582 |  | report |
| change | without return vias | error at 40 um by the rule of D-035, 3 d2, / u of the 40 um grid, largest; at 20 GHz | 1.86; 1.64 |  | report |
| change | without return vias | share of the frequencies where 3 d2 is above u of the 40 um grid | 1 |  | report |
| S11 | without return vias | \|S11\| at 5; 10; 20 GHz, 40 um | 0.1243; 0.1667; 0.2079 |  | report |
| S11 | without return vias | \|S11\| at 5; 10; 20 GHz, 20 um | 0.1200; 0.1616; 0.2054 |  | report |
| reference | without return vias, not a test | Zc of the line at 1 GHz, 40; 20 um, ohm | 48.0962; 49.1387 |  | report |
| reference | without return vias, not a test | 40 to 20 um, S referred to 49.937 ohm on both: largest \|change of S\| | 0.0105063 |  | report |
| reference | without return vias, not a test | 40 to 20 um, S referred to 49.937 ohm on both: frequency, GHz; entry | 20; S12 |  | report |
| reference | without return vias, not a test | referred to 49.937 ohm, S11 at 0.25 GHz: d2 | 0.0002595 |  | report |
| reference | without return vias, not a test | referred to 49.937 ohm, S11 at 1 GHz: d2 | 0.0009656 |  | report |
| reference | without return vias, not a test | referred to 49.937 ohm, S11 at 5 GHz: d2 | 0.004387 |  | report |
| reference | without return vias, not a test | referred to 49.937 ohm, S11 at 10 GHz: d2 | 0.007339 |  | report |
| reference | without return vias, not a test | referred to 49.937 ohm, S11 at 20 GHz: d2 | 0.007111 |  | report |
| reference | without return vias, not a test | referred to 49.937 ohm, S21 at 0.25 GHz: d2 | 0.0001718 |  | report |
| reference | without return vias, not a test | referred to 49.937 ohm, S21 at 1 GHz: d2 | 0.0006038 |  | report |
| reference | without return vias, not a test | referred to 49.937 ohm, S21 at 5 GHz: d2 | 0.003209 |  | report |
| reference | without return vias, not a test | referred to 49.937 ohm, S21 at 10 GHz: d2 | 0.006377 |  | report |
| reference | without return vias, not a test | referred to 49.937 ohm, S21 at 20 GHz: d2 | 0.01051 |  | report |
| reference | without return vias, not a test | referred to 49.937 ohm, S22 at 0.25 GHz: d2 | 0.0002597 |  | report |
| reference | without return vias, not a test | referred to 49.937 ohm, S22 at 1 GHz: d2 | 0.000969 |  | report |
| reference | without return vias, not a test | referred to 49.937 ohm, S22 at 5 GHz: d2 | 0.004488 |  | report |
| reference | without return vias, not a test | referred to 49.937 ohm, S22 at 10 GHz: d2 | 0.007757 |  | report |
| reference | without return vias, not a test | referred to 49.937 ohm, S22 at 20 GHz: d2 | 0.008352 |  | report |
| result | without return vias, 20 um, set F | uncertainty u of S, 0.25 GHz | 0.00100062 |  | report |
| result | without return vias, 20 um, set F | \|S21\| in dB, 0.25 GHz | -0.0488146 |  | report |
| result | without return vias, 20 um, set F | \|S21\| - u; \|S21\| + u in dB, 0.25 GHz | -0.05756; -0.04008 |  | report |
| result | without return vias, 20 um, set F | \|S11\| in dB, 0.25 GHz | -35.8679 |  | report |
| result | without return vias, 20 um, set F | \|S11\| - u; \|S11\| + u in dB, 0.25 GHz | -36.43; -35.34 |  | report |
| result | without return vias, 20 um, set F | \|S22\| in dB, 0.25 GHz | -35.8656 |  | report |
| result | without return vias, 20 um, set F | \|S22\| - u; \|S22\| + u in dB, 0.25 GHz | -36.42; -35.34 |  | report |
| result | without return vias, 20 um, set F | power into the plane pairs / incident, 0.25 GHz | 0.0109 +- 0.002 |  | report |
| result | without return vias, 20 um, set F | excess delay -angle(S21) / omega, ps, 0.25 GHz | 21.80 +- 0.64 |  | report |
| result | without return vias, 20 um, set F | uncertainty u of S, 1 GHz | 0.00316441 |  | report |
| result | without return vias, 20 um, set F | \|S21\| in dB, 1 GHz | -0.201148 |  | report |
| result | without return vias, 20 um, set F | \|S21\| - u; \|S21\| + u in dB, 1 GHz | -0.2293; -0.1731 |  | report |
| result | without return vias, 20 um, set F | \|S11\| in dB, 1 GHz | -26.9203 |  | report |
| result | without return vias, 20 um, set F | \|S11\| - u; \|S11\| + u in dB, 1 GHz | -27.55; -26.33 |  | report |
| result | without return vias, 20 um, set F | \|S22\| in dB, 1 GHz | -26.9027 |  | report |
| result | without return vias, 20 um, set F | \|S22\| - u; \|S22\| + u in dB, 1 GHz | -27.53; -26.31 |  | report |
| result | without return vias, 20 um, set F | power into the plane pairs / incident, 1 GHz | 0.0432 +- 0.0065 |  | report |
| result | without return vias, 20 um, set F | excess delay -angle(S21) / omega, ps, 1 GHz | 18.65 +- 0.52 |  | report |
| result | without return vias, 20 um, set F | uncertainty u of S, 5 GHz | 0.00955761 |  | report |
| result | without return vias, 20 um, set F | \|S21\| in dB, 5 GHz | -0.923714 |  | report |
| result | without return vias, 20 um, set F | \|S21\| - u; \|S21\| + u in dB, 5 GHz | -1.017; -0.8319 |  | report |
| result | without return vias, 20 um, set F | \|S11\| in dB, 5 GHz | -18.4195 |  | report |
| result | without return vias, 20 um, set F | \|S11\| - u; \|S11\| + u in dB, 5 GHz | -19.14; -17.75 |  | report |
| result | without return vias, 20 um, set F | \|S22\| in dB, 5 GHz | -18.1789 |  | report |
| result | without return vias, 20 um, set F | \|S22\| - u; \|S22\| + u in dB, 5 GHz | -18.88; -17.53 |  | report |
| result | without return vias, 20 um, set F | power into the plane pairs / incident, 5 GHz | 0.177 +- 0.019 |  | report |
| result | without return vias, 20 um, set F | excess delay -angle(S21) / omega, ps, 5 GHz | 14.80 +- 0.34 |  | report |
| result | without return vias, 20 um, set F | uncertainty u of S, 10 GHz | 0.013929 |  | report |
| result | without return vias, 20 um, set F | \|S21\| in dB, 10 GHz | -1.65106 |  | report |
| result | without return vias, 20 um, set F | \|S21\| - u; \|S21\| + u in dB, 10 GHz | -1.799; -1.506 |  | report |
| result | without return vias, 20 um, set F | \|S11\| in dB, 10 GHz | -15.8292 |  | report |
| result | without return vias, 20 um, set F | \|S11\| - u; \|S11\| + u in dB, 10 GHz | -16.61; -15.11 |  | report |
| result | without return vias, 20 um, set F | \|S22\| in dB, 10 GHz | -15.076 |  | report |
| result | without return vias, 20 um, set F | \|S22\| - u; \|S22\| + u in dB, 10 GHz | -15.79; -14.42 |  | report |
| result | without return vias, 20 um, set F | power into the plane pairs / incident, 10 GHz | 0.29 +- 0.028 |  | report |
| result | without return vias, 20 um, set F | excess delay -angle(S21) / omega, ps, 10 GHz | 13.36 +- 0.27 |  | report |
| result | without return vias, 20 um, set F | uncertainty u of S, 20 GHz | 0.020455 |  | report |
| result | without return vias, 20 um, set F | \|S21\| in dB, 20 GHz | -3.02183 |  | report |
| result | without return vias, 20 um, set F | \|S21\| - u; \|S21\| + u in dB, 20 GHz | -3.277; -2.774 |  | report |
| result | without return vias, 20 um, set F | \|S11\| in dB, 20 GHz | -13.7463 |  | report |
| result | without return vias, 20 um, set F | \|S11\| - u; \|S11\| + u in dB, 20 GHz | -14.66; -12.92 |  | report |
| result | without return vias, 20 um, set F | \|S22\| in dB, 20 GHz | -11.9051 |  | report |
| result | without return vias, 20 um, set F | \|S22\| - u; \|S22\| + u in dB, 20 GHz | -12.63; -11.23 |  | report |
| result | without return vias, 20 um, set F | power into the plane pairs / incident, 20 GHz | 0.459 +- 0.037 |  | report |
| result | without return vias, 20 um, set F | excess delay -angle(S21) / omega, ps, 20 GHz | 12.31 +- 0.23 |  | report |
| result | without return vias, 20 um, set F | highest frequency with \|S11\| <= u, GHz | none |  | report |
| result | without return vias, 20 um, set F | highest frequency with \|S22\| <= u, GHz | none |  | report |
| result | without return vias, 20 um, set F | highest frequency with the power <= its uncertainty, GHz | none |  | report |
| TDR | without return vias | highest Z(t), 40 um, ohm | 56.8601 |  | report |
| TDR | without return vias | highest Z(t) - Z0, 40 um, ohm | 6.92303 |  | report |
| TDR | without return vias | highest Z(t), 20 um, published, ohm | 56.6076 |  | report |
| TDR | without return vias | highest Z(t) - Z0, 20 um, published, ohm | 6.67061 |  | report |
| TDR | without return vias | uncertainty of Z(t) at the published peak, ohm | 0.504832 |  | report |
| TDR | without return vias | largest uncertainty of Z(t), ohm | 0.532361 |  | report |
