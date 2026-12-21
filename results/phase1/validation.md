Written by `analysis/phase1_validation.py`. Lengths are relative to the dielectric height
(microstrip) or the distance between the planes (stripline).

| Line | Geometry | Quantity | Reference | Quoted error | Solver | Reference | Diff. |
|---|---|---|---|---|---|---|---|
| Square coax | sides 1:2 | C/eps | conformal mapping | exact | 10.2341 | 10.2341 | -0.0000 % |
| Stripline | w=0.1 t=0 er=1 | Z0 | Cohn 1954 | exact | 194.2258 | 194.2263 | -0.0002 % |
| Stripline | w=0.5 t=0 er=1 | Z0 | Cohn 1954 | exact | 100.4313 | 100.4325 | -0.0012 % |
| Stripline | w=1 t=0 er=1 | Z0 | Cohn 1954 | exact | 65.3535 | 65.3536 | -0.0002 % |
| Stripline | w=2 t=0 er=4.2 | Z0 | Cohn 1954 | exact | 18.8247 | 18.8248 | -0.0003 % |
| Stripline pair | w=0.5 s=0.1 t=0 er=1 | Z_even | Cohn 1955 | exact | 122.8859 | 122.8857 | +0.0002 % |
| Stripline pair | w=0.5 s=0.1 t=0 er=1 | Z_odd | Cohn 1955 | exact | 69.8656 | 69.8661 | -0.0007 % |
| Stripline pair | w=0.5 s=0.5 t=0 er=1 | Z_even | Cohn 1955 | exact | 107.1546 | 107.1544 | +0.0002 % |
| Stripline pair | w=0.5 s=0.5 t=0 er=1 | Z_odd | Cohn 1955 | exact | 93.2146 | 93.2172 | -0.0028 % |
| Stripline pair | w=0.35 s=0.2 t=0 er=4.2 | Z_even | Cohn 1955 | exact | 70.3837 | 70.3834 | +0.0003 % |
| Stripline pair | w=0.35 s=0.2 t=0 er=4.2 | Z_odd | Cohn 1955 | exact | 45.3942 | 45.3950 | -0.0019 % |
| Thick stripline | w=0.5 t=0.05 er=1 | Z0 | Wheeler 1978 | 0.5 % | 90.2757 | 90.1811 | +0.1049 % |
| Thick stripline | w=0.5 t=0.1 er=4.2 | Z0 | Wheeler 1978 | 0.5 % | 40.5324 | 40.4792 | +0.1312 % |
| Thick stripline | w=1 t=0.2 er=4.2 | Z0 | Wheeler 1978 | 0.5 % | 23.6756 | 23.5382 | +0.5840 % |
| Thick stripline | w=1 t=0.2 er=4.2 | Z0 | Cohn 1955, wide strip | exact | 23.6756 | 23.6754 | +0.0010 % |
| Thick stripline | w=2 t=0.05 er=1 | Z0 | Wheeler 1978 | 0.5 % | 35.8867 | 35.7115 | +0.4905 % |
| Thick stripline | w=2 t=0.05 er=1 | Z0 | Cohn 1955, wide strip | exact | 35.8867 | 35.8866 | +0.0001 % |
| Thick stripline | w=2 t=0.2 er=1 | Z0 | Wheeler 1978 | 0.5 % | 29.5141 | 29.3492 | +0.5620 % |
| Thick stripline | w=2 t=0.2 er=1 | Z0 | Cohn 1955, wide strip | exact | 29.5141 | 29.5141 | +0.0001 % |
| Microstrip | w=0.1 t=0 er=1 | Z0 | Hammerstad-Jensen 1980 | 0.03 % | 262.7576 | 262.7584 | -0.0003 % |
| Microstrip | w=1 t=0 er=1 | Z0 | Hammerstad-Jensen 1980 | 0.03 % | 126.4216 | 126.4239 | -0.0018 % |
| Microstrip | w=4 t=0 er=1 | Z0 | Hammerstad-Jensen 1980 | 0.03 % | 57.7181 | 57.7212 | -0.0054 % |
| Microstrip | w=0.5 t=0 er=4.2 | Z0 | Hammerstad-Jensen 1980 | 0.13 % | 97.3398 | 97.3838 | -0.0452 % |
| Microstrip | w=0.5 t=0 er=4.2 | eps_eff | Hammerstad-Jensen 1980 | 0.2 % | 2.9328 | 2.9302 | +0.0883 % |
| Microstrip | w=1 t=0 er=4.2 | Z0 | Hammerstad-Jensen 1980 | 0.13 % | 72.4736 | 72.4941 | -0.0284 % |
| Microstrip | w=1 t=0 er=4.2 | eps_eff | Hammerstad-Jensen 1980 | 0.2 % | 3.0429 | 3.0413 | +0.0532 % |
| Microstrip | w=2 t=0 er=4.2 | Z0 | Hammerstad-Jensen 1980 | 0.13 % | 49.7061 | 49.7140 | -0.0160 % |
| Microstrip | w=2 t=0 er=4.2 | eps_eff | Hammerstad-Jensen 1980 | 0.2 % | 3.2080 | 3.2070 | +0.0288 % |
| Microstrip | w=4 t=0 er=10.2 | Z0 | Hammerstad-Jensen 1980 | 0.13 % | 20.5194 | 20.5387 | -0.0940 % |
| Microstrip | w=4 t=0 er=10.2 | eps_eff | Hammerstad-Jensen 1980 | 0.2 % | 7.9122 | 7.8982 | +0.1773 % |
| Thick microstrip | w=1 t=0.1 er=4.2 | Z0 | Hammerstad-Jensen 1980 | not known | 69.1944 | 69.2310 | -0.0528 % |
| Thick microstrip | w=1 t=0.1 er=4.2 | eps_eff | Hammerstad-Jensen 1980 | not known | 2.9418 | 2.9356 | +0.2111 % |
| Thick microstrip | w=2 t=0.1 er=4.2 | Z0 | Hammerstad-Jensen 1980 | not known | 48.2685 | 48.2642 | +0.0088 % |
| Thick microstrip | w=2 t=0.1 er=4.2 | eps_eff | Hammerstad-Jensen 1980 | not known | 3.1380 | 3.1334 | +0.1451 % |
| Thick microstrip | w=1.5 t=0.75 er=4.2 | Z0 | Hammerstad-Jensen 1980 | not known | 51.0069 | 50.7587 | +0.4889 % |
| Thick microstrip | w=1.5 t=0.75 er=4.2 | eps_eff | Hammerstad-Jensen 1980 | not known | 2.8209 | 2.8282 | -0.2590 % |
| Microstrip pair | w=1 s=0.2 t=0 er=4.2 | Z_even | Kirschning-Jansen 1984 | 0.6 % | 94.1188 | 94.1494 | -0.0324 % |
| Microstrip pair | w=1 s=0.2 t=0 er=4.2 | Z_odd | Kirschning-Jansen 1984 | 0.6 % | 44.6736 | 44.6111 | +0.1401 % |
| Microstrip pair | w=1 s=0.2 t=0 er=4.2 | eps_even | Kirschning-Jansen 1984 | 0.7 % | 3.2311 | 3.2282 | +0.0890 % |
| Microstrip pair | w=1 s=0.2 t=0 er=4.2 | eps_odd | Kirschning-Jansen 1984 | 0.5 % | 2.6767 | 2.6817 | -0.1865 % |
| Microstrip pair | w=1 s=1 t=0 er=4.2 | Z_even | Kirschning-Jansen 1984 | 0.6 % | 82.4086 | 82.6242 | -0.2609 % |
| Microstrip pair | w=1 s=1 t=0 er=4.2 | Z_odd | Kirschning-Jansen 1984 | 0.6 % | 61.8249 | 61.7393 | +0.1387 % |
| Microstrip pair | w=1 s=1 t=0 er=4.2 | eps_even | Kirschning-Jansen 1984 | 0.7 % | 3.2523 | 3.2430 | +0.2850 % |
| Microstrip pair | w=1 s=1 t=0 er=4.2 | eps_odd | Kirschning-Jansen 1984 | 0.5 % | 2.7732 | 2.7759 | -0.0982 % |
| Microstrip pair | w=2 s=0.5 t=0 er=4.2 | Z_even | Kirschning-Jansen 1984 | 0.6 % | 57.9662 | 58.1210 | -0.2663 % |
| Microstrip pair | w=2 s=0.5 t=0 er=4.2 | Z_odd | Kirschning-Jansen 1984 | 0.6 % | 39.3112 | 39.2634 | +0.1218 % |
| Microstrip pair | w=2 s=0.5 t=0 er=4.2 | eps_even | Kirschning-Jansen 1984 | 0.7 % | 3.4388 | 3.4313 | +0.2167 % |
| Microstrip pair | w=2 s=0.5 t=0 er=4.2 | eps_odd | Kirschning-Jansen 1984 | 0.5 % | 2.8490 | 2.8494 | -0.0154 % |
| Microstrip pair | w=0.5 s=3 t=0 er=10.2 | Z_even | Kirschning-Jansen 1984 | 0.6 % | 67.2590 | 67.2288 | +0.0450 % |
| Microstrip pair | w=0.5 s=3 t=0 er=10.2 | Z_odd | Kirschning-Jansen 1984 | 0.6 % | 63.3396 | 63.3136 | +0.0410 % |
| Microstrip pair | w=0.5 s=3 t=0 er=10.2 | eps_even | Kirschning-Jansen 1984 | 0.7 % | 6.7895 | 6.7803 | +0.1345 % |
| Microstrip pair | w=0.5 s=3 t=0 er=10.2 | eps_odd | Kirschning-Jansen 1984 | 0.5 % | 6.2321 | 6.2132 | +0.3054 % |

| Line | Quantity | Reference | Quoted error | Comparisons | Largest difference |
|---|---|---|---|---|---|
| Square coax | C/eps | conformal mapping | exact | 1 | < 0.0001 % |
| Stripline | Z | Cohn 1954 | exact | 4 | 0.0012 % |
| Stripline pair | Z | Cohn 1955 | exact | 6 | 0.0028 % |
| Thick stripline | Z | Wheeler 1978 | 0.5 % | 5 | 0.5840 % |
| Thick stripline | Z | Cohn 1955, wide strip | exact | 3 | 0.0010 % |
| Microstrip | Z | Hammerstad-Jensen 1980 | 0.03 % / 0.13 % | 7 | 0.0940 % |
| Microstrip | eps | Hammerstad-Jensen 1980 | 0.2 % | 4 | 0.1773 % |
| Thick microstrip | Z | Hammerstad-Jensen 1980 | not known | 3 | 0.4889 % |
| Thick microstrip | eps | Hammerstad-Jensen 1980 | not known | 3 | 0.2590 % |
| Microstrip pair | Z | Kirschning-Jansen 1984 | 0.6 % | 8 | 0.2663 % |
| Microstrip pair | eps | Kirschning-Jansen 1984 | 0.7 % / 0.5 % | 8 | 0.3054 % |
