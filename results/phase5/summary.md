# Phase 5: summary of the results

Written by `analysis/phase5_report.py` from the files in this folder. Nothing here is edited by hand. Ratios are formed within one session only.

![phase5_speed.png](../../figures/phase5_speed.png)

Boxes with absorbing layers in `colab_s3`, the last session that timed them. GPU: Tesla T4. CPU: Intel Xeon CPU @ 2.00GHz, 2 vCPUs. A point is the median of five runs, its bar goes from the slowest to the fastest of them. On the GPU the bars are too short to see. The points of the CPU are moved a little to the side so that their bars do not cover each other. The limits are those of the table of speeds.

![phase5_changes.png](../../figures/phase5_changes.png)

The gain of each change on the three cases of the rule of D-036. The table Changes says in which session each was measured. Shared memory is compared with the plain solver on its own blocks of 32 x 8, every other change with the plain solver. A bar goes from the smallest to the largest of five ratios; most are shorter than the marker. The black mark is the gain that fewer bytes could give, and is at 1 for a change that moves the same bytes by the count of the table Changes. Slabs, which update H and then E on a few planes at a time, have no mark, because that count does not see what they save. A point that is missing was not measured.

## Sessions

| Folder | Commit | GPU | CPU | Stages |
|---|---|---|---|---|
| colab_s1 | 7844b40 | Tesla T4 | Intel Xeon CPU @ 2.00GHz, 2 vCPUs | 27 of 27 passed |
| colab_s2 | c9840e4 | Tesla T4 | Intel Xeon CPU @ 2.00GHz, 2 vCPUs | 15 of 15 passed |
| colab_s3 | d118d57 | Tesla T4 | Intel Xeon CPU @ 2.00GHz, 2 vCPUs | 22 of 22 passed |

## Failures

No stage and no check failed in the files that are there.

## Checks

Every row of correctness.csv, counted by test and result.

| Folder | Test | Result | Rows |
|---|---|---|---|
| colab_s1 | T33 | pass | 44 |
| colab_s1 | T34 2N over N | pass | 4 |
| colab_s1 | T34 end over start | pass | 2 |
| colab_s1 | T35 | pass | 10 |
| colab_s1 | counted over known bytes | pass | 1 |
| colab_s1 | first case again | steady | 6 |
| colab_s1 | fmad normal again | pass | 4 |
| colab_s1 | profile | pass | 28 |
| colab_s1 | read over written | pass | 1 |
| colab_s1 | triad values | pass | 1 |
| colab_s2 | T33 | pass | 77 |
| colab_s2 | T34 2N over N | pass | 4 |
| colab_s2 | T34 end over start | pass | 2 |
| colab_s2 | T35 | pass | 12 |
| colab_s2 | profile | pass | 15 |
| colab_s3 | T33 | pass | 27 |
| colab_s3 | T34 2N over N | pass | 4 |
| colab_s3 | T34 end over start | pass | 2 |
| colab_s3 | T35 | pass | 6 |
| colab_s3 | counted over known bytes | pass | 1 |
| colab_s3 | first case again | steady | 6 |
| colab_s3 | profile | pass | 21 |
| colab_s3 | read over written | pass | 1 |
| colab_s3 | triad values | pass | 1 |

## Identical to NumPy

T31: in the build without fused multiply-adds every number has to be that of the NumPy solver. A variant counts if it is identical in all its cases: four sets of boundaries in two precisions.

| Folder | Variants identical | Cases identical | Result |
|---|---|---|---|
| colab_s1 | 12 of 12 | 96 of 96 | pass |
| colab_s2 | 25 of 25 | 200 of 200 | pass |
| colab_s3 | 9 of 9 | 72 of 72 | pass |

## Difference from NumPy

The normal build with the defaults of the solver, in session 3 the final kernels, on four sets of boundaries (`analysis/phase2_cuda_vs_numpy.py`). The largest difference of a field value from the NumPy solver, relative to the largest value of all fields.

| Folder | Precision | Largest | At | Limit | Result |
|---|---|---|---|---|---|
| colab_s3 | single | 2.13e-05 | cpml, 1000 steps | 0.0001 | pass |
| colab_s3 | double | 3.69e-14 | cpml, 1000 steps | 1e-12 | pass |

## The via, from the model to S

The via of Phase 4 on the GPU against the published S, which the C++ solver gave in double (`analysis/phase5_via.py`). Change is the largest one of an entry of S. The steps are those of the runs with the source on L1 and on L6; in double they have to be the published ones. Quiet says whether the probes were quiet at the end of both. A row without a limit is a report, not a test. The seconds are from one run each, so they are no benchmark. Materials is the size of the material table, 0 without it, and probe launches are per step. Session 1 did not write these two: it ran the plain kernels.

| Folder | Via | Precision | Materials | Probe launches | Steps | Published | Quiet | Change | At | Limit | Test | Result | Model to S, s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| colab_s1 | via80 | double |  |  | 14000, 14000 | 14000, 14000 | yes | 6.845e-10 | S21 at 2.6 GHz | 1e-08 | T32 | pass | 45.6 |
| colab_s1 | via80 | single |  |  | 14000, 14000 | 14000, 14000 | yes | 9.67e-05 | S11 at 0.25 GHz | 0.0003 | T32 | pass | 34.3 |
| colab_s3 | via80 | double | 11 | 1 | 14000, 14000 | 14000, 14000 | yes | 6.845e-10 | S21 at 2.6 GHz | 1e-08 | T32 | pass | 42.5 |
| colab_s3 | via80 | single | 4 | 1 | 14000, 14000 | 14000, 14000 | yes | 0.0001457 | S22 at 0.25 GHz | 0.0003 | T32 | pass | 33.9 |
| colab_s3 | via20 | double | 11 | 1 | 32000, 32000 | 32000, 32000 | yes | 6.944e-10 | S21 at 9.9 GHz | 1e-08 | T32b | pass | 235.2 |
| colab_s3 | via20 | single | 4 | 1 | 32000, 34000 | 32000, 32000 | yes | 0.0001374 | S22 at 0.25 GHz |  |  | report | 157.6 |

## Speed

Million grid points per second, median of five runs. The range goes from the slowest to the fastest of the five; it is not an error of the median. The limit is the triad's bandwidth of the same session over the bytes of one step per point of that solver, counted from memory.csv.

- `colab_s1`, triad: 257.4 GB/s (257.3 to 257.4).
- `colab_s1`, GPU: the slowest of five runs took up to 1.004 times as long as their median (Tesla T4, plain, rows-257, single).
- `colab_s1`, CPU: the slowest of five runs took up to 1.905 times as long as their median (C++, 2 threads, box-cpml-128, single).
- `colab_s3`, triad: 260.4 GB/s (260.3 to 260.5).
- `colab_s3`, GPU: the slowest of five runs took up to 1.018 times as long as their median (Tesla T4, final, box-cpml-320, single).
- `colab_s3`, CPU: the slowest of five runs took up to 1.965 times as long as their median (C++, 2 threads, box-cpml-128, single).
- `colab_s2` has no curves.

| Folder | Solver | Case | Precision | Mpt/s | Range | Limit | Of limit |
|---|---|---|---|---|---|---|---|
| colab_s1 | Tesla T4, plain | box-cpml-64 | single | 1718 | 1717 to 1718 | 2042 | 0.84 |
| colab_s1 | Tesla T4, plain | box-cpml-64 | double | 925 | 925 to 925 | 1021 | 0.91 |
| colab_s1 | Tesla T4, plain | box-cpml-128 | single | 2039 | 2039 to 2039 | 2319 | 0.88 |
| colab_s1 | Tesla T4, plain | box-cpml-128 | double | 1068 | 1068 to 1068 | 1159 | 0.92 |
| colab_s1 | Tesla T4, plain | box-cpml-192 | single | 2092 | 2089 to 2094 | 2428 | 0.86 |
| colab_s1 | Tesla T4, plain | box-cpml-192 | double | 1076 | 1076 to 1076 | 1214 | 0.89 |
| colab_s1 | Tesla T4, plain | box-cpml-256 | single | 2062 | 2062 to 2065 | 2487 | 0.83 |
| colab_s1 | Tesla T4, plain | box-cpml-256 | double | 1078 | 1078 to 1078 | 1243 | 0.87 |
| colab_s1 | Tesla T4, plain | box-cpml-320 | single | 2073 | 2070 to 2075 | 2523 | 0.82 |
| colab_s1 | Tesla T4, plain | box-cpml-320 | double | 1047 | 1047 to 1048 | 1262 | 0.83 |
| colab_s1 | Tesla T4, plain | via80 | single | 1300 | 1298 to 1302 | 2264 | 0.57 |
| colab_s1 | Tesla T4, plain | via80 | double | 814 | 813 to 816 | 1132 | 0.72 |
| colab_s1 | Tesla T4, plain | via80-no-probes | single | 1661 | 1657 to 1663 | 2264 | 0.73 |
| colab_s1 | Tesla T4, plain | via80-no-probes | double | 971 | 971 to 971 | 1132 | 0.86 |
| colab_s1 | Tesla T4, plain | via20 | single | 1668 | 1665 to 1670 | 2444 | 0.68 |
| colab_s1 | Tesla T4, plain | via20 | double | 961 | 961 to 961 | 1222 | 0.79 |
| colab_s1 | Tesla T4, plain | via20-no-probes | single | 1785 | 1780 to 1789 | 2444 | 0.73 |
| colab_s1 | Tesla T4, plain | via20-no-probes | double | 1009 | 1009 to 1010 | 1222 | 0.83 |
| colab_s1 | Tesla T4, plain | box-pec-64 | single | 2263 | 2262 to 2269 | 2681 | 0.84 |
| colab_s1 | Tesla T4, plain | box-pec-64 | double | 1211 | 1211 to 1211 | 1340 | 0.90 |
| colab_s1 | Tesla T4, plain | box-pec-128 | single | 2404 | 2399 to 2406 | 2681 | 0.90 |
| colab_s1 | Tesla T4, plain | box-pec-128 | double | 1267 | 1266 to 1267 | 1340 | 0.94 |
| colab_s1 | Tesla T4, plain | box-pec-256 | single | 2291 | 2286 to 2296 | 2681 | 0.85 |
| colab_s1 | Tesla T4, plain | box-pec-256 | double | 1191 | 1190 to 1191 | 1341 | 0.89 |
| colab_s1 | Tesla T4, plain | rows-255 | single | 2060 | 2054 to 2068 | 2681 | 0.77 |
| colab_s1 | Tesla T4, plain | rows-256 | single | 2385 | 2382 to 2393 | 2681 | 0.89 |
| colab_s1 | Tesla T4, plain | rows-257 | single | 1938 | 1931 to 1942 | 2681 | 0.72 |
| colab_s1 | NumPy | box-cpml-64 | single | 21.3 | 19.8 to 21.5 |  |  |
| colab_s1 | NumPy | box-cpml-64 | double | 10.7 | 9.4 to 10.8 |  |  |
| colab_s1 | NumPy | box-cpml-128 | single | 18.4 | 17.4 to 19.2 |  |  |
| colab_s1 | NumPy | box-cpml-128 | double | 8.3 | 8.0 to 8.3 |  |  |
| colab_s1 | C++, 1 thread | box-cpml-64 | single | 15.8 | 8.7 to 15.9 |  |  |
| colab_s1 | C++, 1 thread | box-cpml-64 | double | 15.1 | 9.0 to 15.3 |  |  |
| colab_s1 | C++, 2 threads | box-cpml-64 | single | 16.5 | 10.1 to 16.8 |  |  |
| colab_s1 | C++, 2 threads | box-cpml-64 | double | 15.9 | 10.7 to 16.0 |  |  |
| colab_s1 | C++, 1 thread | box-cpml-128 | single | 16.8 | 10.0 to 17.3 |  |  |
| colab_s1 | C++, 1 thread | box-cpml-128 | double | 16.4 | 11.1 to 16.6 |  |  |
| colab_s1 | C++, 2 threads | box-cpml-128 | single | 17.6 | 9.2 to 17.8 |  |  |
| colab_s1 | C++, 2 threads | box-cpml-128 | double | 16.5 | 10.6 to 16.8 |  |  |
| colab_s1 | C++, 1 thread | via80 | single | 17.7 | 11.3 to 17.7 |  |  |
| colab_s1 | C++, 1 thread | via80 | double | 17.0 | 9.8 to 17.0 |  |  |
| colab_s1 | C++, 2 threads | via80 | single | 17.6 | 9.7 to 17.9 |  |  |
| colab_s1 | C++, 2 threads | via80 | double | 14.8 | 9.6 to 15.6 |  |  |
| colab_s3 | Tesla T4, plain | box-cpml-64 | single | 1627 | 1627 to 1628 | 2066 | 0.79 |
| colab_s3 | Tesla T4, final | box-cpml-64 | single | 1832 | 1822 to 1838 | 2480 | 0.74 |
| colab_s3 | Tesla T4, plain | box-cpml-64 | double | 885 | 885 to 889 | 1033 | 0.86 |
| colab_s3 | Tesla T4, final | box-cpml-64 | double | 959 | 950 to 964 | 1258 | 0.76 |
| colab_s3 | Tesla T4, plain | box-cpml-128 | single | 1970 | 1966 to 1970 | 2346 | 0.84 |
| colab_s3 | Tesla T4, final | box-cpml-128 | single | 2268 | 2266 to 2270 | 2893 | 0.78 |
| colab_s3 | Tesla T4, plain | box-cpml-128 | double | 1049 | 1049 to 1049 | 1173 | 0.89 |
| colab_s3 | Tesla T4, final | box-cpml-128 | double | 1120 | 1114 to 1120 | 1471 | 0.76 |
| colab_s3 | Tesla T4, plain | box-cpml-192 | single | 2025 | 2025 to 2037 | 2456 | 0.82 |
| colab_s3 | Tesla T4, final | box-cpml-192 | single | 2352 | 2350 to 2353 | 3063 | 0.77 |
| colab_s3 | Tesla T4, plain | box-cpml-192 | double | 1046 | 1036 to 1052 | 1228 | 0.85 |
| colab_s3 | Tesla T4, final | box-cpml-192 | double | 1098 | 1096 to 1101 | 1559 | 0.70 |
| colab_s3 | Tesla T4, plain | box-cpml-256 | single | 1997 | 1984 to 2001 | 2516 | 0.79 |
| colab_s3 | Tesla T4, final | box-cpml-256 | single | 2363 | 2341 to 2376 | 3156 | 0.75 |
| colab_s3 | Tesla T4, plain | box-cpml-256 | double | 1067 | 1064 to 1070 | 1258 | 0.85 |
| colab_s3 | Tesla T4, final | box-cpml-256 | double | 1102 | 1088 to 1108 | 1607 | 0.69 |
| colab_s3 | Tesla T4, plain | box-cpml-320 | single | 1990 | 1982 to 1996 | 2553 | 0.78 |
| colab_s3 | Tesla T4, final | box-cpml-320 | single | 2242 | 2204 to 2251 | 3215 | 0.70 |
| colab_s3 | Tesla T4, plain | box-cpml-320 | double | 1043 | 1038 to 1044 | 1276 | 0.82 |
| colab_s3 | Tesla T4, final | box-cpml-320 | double | 1051 | 1041 to 1056 | 1638 | 0.64 |
| colab_s3 | Tesla T4, plain | via80 | single | 1234 | 1233 to 1236 | 2291 | 0.54 |
| colab_s3 | Tesla T4, final | via80 | single | 1716 | 1694 to 1722 | 2810 | 0.61 |
| colab_s3 | Tesla T4, plain | via80 | double | 796 | 793 to 796 | 1145 | 0.69 |
| colab_s3 | Tesla T4, final | via80 | double | 991 | 990 to 997 | 1428 | 0.69 |
| colab_s3 | Tesla T4, plain | via80-no-probes | single | 1608 | 1608 to 1609 | 2291 | 0.70 |
| colab_s3 | Tesla T4, final | via80-no-probes | single | 1780 | 1778 to 1781 | 2810 | 0.63 |
| colab_s3 | Tesla T4, plain | via80-no-probes | double | 953 | 952 to 953 | 1145 | 0.83 |
| colab_s3 | Tesla T4, final | via80-no-probes | double | 1020 | 1018 to 1024 | 1428 | 0.71 |
| colab_s3 | Tesla T4, plain | via20 | single | 1628 | 1628 to 1630 | 2472 | 0.66 |
| colab_s3 | Tesla T4, final | via20 | single | 1935 | 1927 to 1936 | 3088 | 0.63 |
| colab_s3 | Tesla T4, plain | via20 | double | 941 | 939 to 944 | 1236 | 0.76 |
| colab_s3 | Tesla T4, final | via20 | double | 1036 | 1034 to 1043 | 1572 | 0.66 |
| colab_s3 | Tesla T4, plain | via20-no-probes | single | 1726 | 1711 to 1726 | 2472 | 0.70 |
| colab_s3 | Tesla T4, final | via20-no-probes | single | 1914 | 1914 to 1917 | 3088 | 0.62 |
| colab_s3 | Tesla T4, plain | via20-no-probes | double | 989 | 989 to 989 | 1236 | 0.80 |
| colab_s3 | Tesla T4, final | via20-no-probes | double | 1062 | 1058 to 1065 | 1572 | 0.68 |
| colab_s3 | Tesla T4, plain | box-pec-64 | single | 2246 | 2245 to 2248 | 2712 | 0.83 |
| colab_s3 | Tesla T4, final | box-pec-64 | single | 2597 | 2595 to 2597 | 3471 | 0.75 |
| colab_s3 | Tesla T4, plain | box-pec-64 | double | 1200 | 1199 to 1200 | 1356 | 0.88 |
| colab_s3 | Tesla T4, final | box-pec-64 | double | 1244 | 1243 to 1244 | 1771 | 0.70 |
| colab_s3 | Tesla T4, plain | box-pec-128 | single | 2373 | 2361 to 2374 | 2712 | 0.87 |
| colab_s3 | Tesla T4, final | box-pec-128 | single | 2713 | 2712 to 2717 | 3472 | 0.78 |
| colab_s3 | Tesla T4, plain | box-pec-128 | double | 1232 | 1231 to 1232 | 1356 | 0.91 |
| colab_s3 | Tesla T4, final | box-pec-128 | double | 1267 | 1264 to 1270 | 1771 | 0.72 |
| colab_s3 | Tesla T4, plain | box-pec-256 | single | 2233 | 2225 to 2244 | 2712 | 0.82 |
| colab_s3 | Tesla T4, final | box-pec-256 | single | 2638 | 2613 to 2654 | 3472 | 0.76 |
| colab_s3 | Tesla T4, plain | box-pec-256 | double | 1179 | 1177 to 1181 | 1356 | 0.87 |
| colab_s3 | Tesla T4, final | box-pec-256 | double | 1193 | 1191 to 1197 | 1771 | 0.67 |
| colab_s3 | Tesla T4, plain | rows-255 | single | 1995 | 1994 to 1996 | 2712 | 0.74 |
| colab_s3 | Tesla T4, final | rows-255 | single | 2204 | 2204 to 2225 | 3472 | 0.63 |
| colab_s3 | Tesla T4, plain | rows-256 | single | 2346 | 2345 to 2354 | 2712 | 0.87 |
| colab_s3 | Tesla T4, final | rows-256 | single | 2685 | 2681 to 2687 | 3472 | 0.77 |
| colab_s3 | Tesla T4, plain | rows-257 | single | 1918 | 1909 to 1920 | 2712 | 0.71 |
| colab_s3 | Tesla T4, final | rows-257 | single | 2080 | 2072 to 2089 | 3472 | 0.60 |
| colab_s3 | NumPy | box-cpml-64 | single | 18.5 | 16.0 to 18.9 |  |  |
| colab_s3 | NumPy | box-cpml-64 | double | 9.5 | 8.4 to 9.6 |  |  |
| colab_s3 | NumPy | box-cpml-128 | single | 16.1 | 15.7 to 17.0 |  |  |
| colab_s3 | NumPy | box-cpml-128 | double | 7.5 | 7.1 to 7.6 |  |  |
| colab_s3 | C++, 1 thread | box-cpml-64 | single | 14.5 | 9.2 to 14.7 |  |  |
| colab_s3 | C++, 1 thread | box-cpml-64 | double | 13.9 | 7.7 to 14.4 |  |  |
| colab_s3 | C++, 2 threads | box-cpml-64 | single | 14.9 | 9.1 to 15.3 |  |  |
| colab_s3 | C++, 2 threads | box-cpml-64 | double | 14.0 | 9.1 to 14.1 |  |  |
| colab_s3 | C++, 1 thread | box-cpml-128 | single | 15.3 | 8.1 to 15.5 |  |  |
| colab_s3 | C++, 1 thread | box-cpml-128 | double | 14.9 | 10.1 to 15.1 |  |  |
| colab_s3 | C++, 2 threads | box-cpml-128 | single | 15.9 | 8.1 to 16.3 |  |  |
| colab_s3 | C++, 2 threads | box-cpml-128 | double | 15.1 | 8.4 to 15.3 |  |  |
| colab_s3 | C++, 1 thread | via80 | single | 15.7 | 9.7 to 16.2 |  |  |
| colab_s3 | C++, 1 thread | via80 | double | 15.6 | 10.2 to 15.9 |  |  |
| colab_s3 | C++, 2 threads | via80 | single | 15.7 | 13.4 to 15.8 |  |  |
| colab_s3 | C++, 2 threads | via80 | double | 13.1 | 7.7 to 13.3 |  |  |

## Final over plain

Same session, not paired, no noise band: `curve()` in `scripts/bench_fdtd.py` times five runs of the plain solver and then five of the final one, with the same number of steps. The final solver has one launch for all probes and the material table (D-048). Times are milliseconds per step, median with the smallest and largest. The gain is the ratio of the two medians, t(plain) / t(final).

- `colab_s3`: from 1.008 (box-cpml-320 in double) to 1.391 (via80 in single). The ranges of plain and final overlap on box-cpml-320 in double.

| Folder | GPU | Case | Precision | Plain ms | Range | Final ms | Range | Gain |
|---|---|---|---|---|---|---|---|---|
| colab_s3 | Tesla T4 | box-cpml-64 | single | 0.1611 | 0.1611 to 0.1612 | 0.1431 | 0.1426 to 0.1439 | 1.126 |
| colab_s3 | Tesla T4 | box-cpml-64 | double | 0.2961 | 0.295 to 0.2961 | 0.2734 | 0.2719 to 0.276 | 1.083 |
| colab_s3 | Tesla T4 | box-cpml-128 | single | 1.065 | 1.065 to 1.067 | 0.9246 | 0.9237 to 0.9255 | 1.152 |
| colab_s3 | Tesla T4 | box-cpml-128 | double | 1.999 | 1.999 to 1.999 | 1.872 | 1.872 to 1.883 | 1.068 |
| colab_s3 | Tesla T4 | box-cpml-192 | single | 3.496 | 3.474 to 3.496 | 3.009 | 3.008 to 3.012 | 1.162 |
| colab_s3 | Tesla T4 | box-cpml-192 | double | 6.769 | 6.728 to 6.835 | 6.444 | 6.431 to 6.459 | 1.050 |
| colab_s3 | Tesla T4 | box-cpml-256 | single | 8.402 | 8.383 to 8.458 | 7.099 | 7.062 to 7.166 | 1.184 |
| colab_s3 | Tesla T4 | box-cpml-256 | double | 15.72 | 15.69 to 15.77 | 15.22 | 15.15 to 15.42 | 1.033 |
| colab_s3 | Tesla T4 | box-cpml-320 | single | 16.47 | 16.42 to 16.53 | 14.61 | 14.56 to 14.87 | 1.127 |
| colab_s3 | Tesla T4 | box-cpml-320 | double | 31.43 | 31.38 to 31.56 | 31.19 | 31.02 to 31.47 | 1.008 |
| colab_s3 | Tesla T4 | via80 | single | 0.5928 | 0.5919 to 0.593 | 0.4262 | 0.4248 to 0.4317 | 1.391 |
| colab_s3 | Tesla T4 | via80 | double | 0.9192 | 0.9188 to 0.9217 | 0.7383 | 0.7333 to 0.7388 | 1.245 |
| colab_s3 | Tesla T4 | via80-no-probes | single | 0.4547 | 0.4546 to 0.4548 | 0.4107 | 0.4107 to 0.4112 | 1.107 |
| colab_s3 | Tesla T4 | via80-no-probes | double | 0.7676 | 0.7674 to 0.768 | 0.7167 | 0.7143 to 0.7183 | 1.071 |
| colab_s3 | Tesla T4 | via20 | single | 1.862 | 1.86 to 1.862 | 1.567 | 1.566 to 1.573 | 1.188 |
| colab_s3 | Tesla T4 | via20 | double | 3.221 | 3.211 to 3.229 | 2.926 | 2.906 to 2.931 | 1.101 |
| colab_s3 | Tesla T4 | via20-no-probes | single | 1.757 | 1.757 to 1.772 | 1.584 | 1.582 to 1.584 | 1.109 |
| colab_s3 | Tesla T4 | via20-no-probes | double | 3.066 | 3.064 to 3.067 | 2.854 | 2.848 to 2.865 | 1.074 |
| colab_s3 | Tesla T4 | box-pec-64 | single | 0.1167 | 0.1166 to 0.1168 | 0.101 | 0.1009 to 0.101 | 1.156 |
| colab_s3 | Tesla T4 | box-pec-64 | double | 0.2185 | 0.2184 to 0.2186 | 0.2108 | 0.2107 to 0.2109 | 1.036 |
| colab_s3 | Tesla T4 | box-pec-128 | single | 0.8839 | 0.8835 to 0.8881 | 0.773 | 0.7719 to 0.7732 | 1.143 |
| colab_s3 | Tesla T4 | box-pec-128 | double | 1.702 | 1.702 to 1.703 | 1.656 | 1.651 to 1.659 | 1.028 |
| colab_s3 | Tesla T4 | box-pec-256 | single | 7.513 | 7.476 to 7.541 | 6.361 | 6.322 to 6.422 | 1.181 |
| colab_s3 | Tesla T4 | box-pec-256 | double | 14.23 | 14.2 to 14.25 | 14.07 | 14.01 to 14.09 | 1.011 |
| colab_s3 | Tesla T4 | rows-255 | single | 2.094 | 2.093 to 2.096 | 1.896 | 1.878 to 1.896 | 1.105 |
| colab_s3 | Tesla T4 | rows-256 | single | 1.788 | 1.782 to 1.788 | 1.562 | 1.561 to 1.564 | 1.144 |
| colab_s3 | Tesla T4 | rows-257 | single | 2.195 | 2.194 to 2.206 | 2.024 | 2.016 to 2.032 | 1.084 |

## GPU against CPU

Equal precision, case and starting fields. The C++ solver is plain multithreaded C++, one point at a time, not hand-vectorized. A vectorized code or a larger CPU would narrow the gap. Of the numbers of threads measured on a CPU, the one at which it was fastest is taken, not all threads (D-036, D-050). NumPy is a row of its own. The last column is the ratio of the two medians. The CPU's range goes from the slowest to the fastest of five runs. That of the C++ solver is wide.

- The CPU of `colab_s1`: Intel Xeon CPU @ 2.00GHz, 2 vCPUs. Not timed on it, so without a ratio: box-cpml-192, box-cpml-256, box-cpml-320, via80-no-probes, via20, via20-no-probes, box-pec-64, box-pec-128, box-pec-256, rows-255, rows-256, rows-257.
- The CPU of `colab_s3`: Intel Xeon CPU @ 2.00GHz, 2 vCPUs. Not timed on it, so without a ratio: box-cpml-192, box-cpml-256, box-cpml-320, via80-no-probes, via20, via20-no-probes, box-pec-64, box-pec-128, box-pec-256, rows-255, rows-256, rows-257.

| Folder | GPU | CPU from | CPU | Case | Precision | GPU Mpt/s | CPU Mpt/s | CPU range | GPU over CPU |
|---|---|---|---|---|---|---|---|---|---|
| colab_s1 | Tesla T4, plain | colab_s1 | C++, 2 threads | box-cpml-64 | single | 1718 | 16.5 | 10.1 to 16.8 | 104 |
| colab_s1 | Tesla T4, plain | colab_s1 | NumPy | box-cpml-64 | single | 1718 | 21.3 | 19.8 to 21.5 | 81 |
| colab_s1 | Tesla T4, plain | colab_s1 | C++, 2 threads | box-cpml-64 | double | 925 | 15.9 | 10.7 to 16.0 | 58 |
| colab_s1 | Tesla T4, plain | colab_s1 | NumPy | box-cpml-64 | double | 925 | 10.7 | 9.4 to 10.8 | 87 |
| colab_s1 | Tesla T4, plain | colab_s1 | C++, 2 threads | box-cpml-128 | single | 2039 | 17.6 | 9.2 to 17.8 | 116 |
| colab_s1 | Tesla T4, plain | colab_s1 | NumPy | box-cpml-128 | single | 2039 | 18.4 | 17.4 to 19.2 | 111 |
| colab_s1 | Tesla T4, plain | colab_s1 | C++, 2 threads | box-cpml-128 | double | 1068 | 16.5 | 10.6 to 16.8 | 65 |
| colab_s1 | Tesla T4, plain | colab_s1 | NumPy | box-cpml-128 | double | 1068 | 8.3 | 8.0 to 8.3 | 129 |
| colab_s1 | Tesla T4, plain | colab_s1 | C++, 1 thread | via80 | single | 1300 | 17.7 | 11.3 to 17.7 | 73 |
| colab_s1 | Tesla T4, plain | colab_s1 | C++, 1 thread | via80 | double | 814 | 17.0 | 9.8 to 17.0 | 48 |
| colab_s3 | Tesla T4, plain | colab_s3 | C++, 2 threads | box-cpml-64 | single | 1627 | 14.9 | 9.1 to 15.3 | 109 |
| colab_s3 | Tesla T4, plain | colab_s3 | NumPy | box-cpml-64 | single | 1627 | 18.5 | 16.0 to 18.9 | 88 |
| colab_s3 | Tesla T4, final | colab_s3 | C++, 2 threads | box-cpml-64 | single | 1832 | 14.9 | 9.1 to 15.3 | 123 |
| colab_s3 | Tesla T4, final | colab_s3 | NumPy | box-cpml-64 | single | 1832 | 18.5 | 16.0 to 18.9 | 99 |
| colab_s3 | Tesla T4, plain | colab_s3 | C++, 2 threads | box-cpml-64 | double | 885 | 14.0 | 9.1 to 14.1 | 63 |
| colab_s3 | Tesla T4, plain | colab_s3 | NumPy | box-cpml-64 | double | 885 | 9.5 | 8.4 to 9.6 | 93 |
| colab_s3 | Tesla T4, final | colab_s3 | C++, 2 threads | box-cpml-64 | double | 959 | 14.0 | 9.1 to 14.1 | 68 |
| colab_s3 | Tesla T4, final | colab_s3 | NumPy | box-cpml-64 | double | 959 | 9.5 | 8.4 to 9.6 | 101 |
| colab_s3 | Tesla T4, plain | colab_s3 | C++, 2 threads | box-cpml-128 | single | 1970 | 15.9 | 8.1 to 16.3 | 124 |
| colab_s3 | Tesla T4, plain | colab_s3 | NumPy | box-cpml-128 | single | 1970 | 16.1 | 15.7 to 17.0 | 122 |
| colab_s3 | Tesla T4, final | colab_s3 | C++, 2 threads | box-cpml-128 | single | 2268 | 15.9 | 8.1 to 16.3 | 143 |
| colab_s3 | Tesla T4, final | colab_s3 | NumPy | box-cpml-128 | single | 2268 | 16.1 | 15.7 to 17.0 | 141 |
| colab_s3 | Tesla T4, plain | colab_s3 | C++, 2 threads | box-cpml-128 | double | 1049 | 15.1 | 8.4 to 15.3 | 69 |
| colab_s3 | Tesla T4, plain | colab_s3 | NumPy | box-cpml-128 | double | 1049 | 7.5 | 7.1 to 7.6 | 139 |
| colab_s3 | Tesla T4, final | colab_s3 | C++, 2 threads | box-cpml-128 | double | 1120 | 15.1 | 8.4 to 15.3 | 74 |
| colab_s3 | Tesla T4, final | colab_s3 | NumPy | box-cpml-128 | double | 1120 | 7.5 | 7.1 to 7.6 | 149 |
| colab_s3 | Tesla T4, plain | colab_s3 | C++, 1 thread | via80 | single | 1234 | 15.7 | 9.7 to 16.2 | 78 |
| colab_s3 | Tesla T4, final | colab_s3 | C++, 1 thread | via80 | single | 1716 | 15.7 | 9.7 to 16.2 | 109 |
| colab_s3 | Tesla T4, plain | colab_s3 | C++, 1 thread | via80 | double | 796 | 15.6 | 10.2 to 15.9 | 51 |
| colab_s3 | Tesla T4, final | colab_s3 | C++, 1 thread | via80 | double | 991 | 15.6 | 10.2 to 15.9 | 64 |

## Memory

Bytes per point of the solvers of the curves: counted from the arrays of the solver, and measured as the last column says: on the GPU with cudaMemGetInfo, on a CPU as the peak resident memory of the process (D-036). NumPy's arrays are not counted. On the GPU every measured value is a whole number of 2 MiB, so for a small grid it can be far from the counted one, also below it.

| Folder | Solver | Case | Precision | Counted B | Measured B | Measured of |
|---|---|---|---|---|---|---|
| colab_s1 | Tesla T4, plain | box-cpml-64 | single | 63.0 | 64.0 | solver |
| colab_s1 | Tesla T4, plain | box-cpml-64 | double | 126.0 | 128.0 | solver |
| colab_s1 | Tesla T4, plain | box-cpml-128 | single | 55.5 | 60.0 | solver |
| colab_s1 | Tesla T4, plain | box-cpml-128 | double | 111.0 | 121.0 | solver |
| colab_s1 | Tesla T4, plain | box-cpml-192 | single | 53.0 | 57.2 | solver |
| colab_s1 | Tesla T4, plain | box-cpml-192 | double | 106.0 | 107.0 | solver |
| colab_s1 | Tesla T4, plain | box-cpml-256 | single | 51.8 | 52.6 | solver |
| colab_s1 | Tesla T4, plain | box-cpml-256 | double | 103.5 | 103.6 | solver |
| colab_s1 | Tesla T4, plain | box-cpml-320 | single | 51.0 | 51.5 | solver |
| colab_s1 | Tesla T4, plain | box-cpml-320 | double | 102.0 | 102.2 | solver |
| colab_s1 | Tesla T4, plain | via80 | single | 56.8 | 80.3 | solver |
| colab_s1 | Tesla T4, plain | via80 | double | 113.7 | 129.0 | solver |
| colab_s1 | Tesla T4, plain | via80-no-probes | single | 56.8 | 80.3 | solver |
| colab_s1 | Tesla T4, plain | via80-no-probes | double | 113.7 | 129.0 | solver |
| colab_s1 | Tesla T4, plain | via20 | single | 52.7 | 56.7 | solver |
| colab_s1 | Tesla T4, plain | via20 | double | 105.3 | 110.7 | solver |
| colab_s1 | Tesla T4, plain | via20-no-probes | single | 52.7 | 56.7 | solver |
| colab_s1 | Tesla T4, plain | via20-no-probes | double | 105.3 | 110.7 | solver |
| colab_s1 | Tesla T4, plain | box-pec-64 | single | 48.0 | 56.0 | solver |
| colab_s1 | Tesla T4, plain | box-pec-64 | double | 96.0 | 104.0 | solver |
| colab_s1 | Tesla T4, plain | box-pec-128 | single | 48.0 | 49.0 | solver |
| colab_s1 | Tesla T4, plain | box-pec-128 | double | 96.0 | 97.0 | solver |
| colab_s1 | Tesla T4, plain | box-pec-256 | single | 48.0 | 48.1 | solver |
| colab_s1 | Tesla T4, plain | box-pec-256 | double | 96.0 | 96.1 | solver |
| colab_s1 | Tesla T4, plain | rows-255 | single | 48.0 | 48.7 | solver |
| colab_s1 | Tesla T4, plain | rows-256 | single | 48.0 | 48.5 | solver |
| colab_s1 | Tesla T4, plain | rows-257 | single | 48.0 | 54.3 | solver |
| colab_s1 | NumPy | box-cpml-64 | single |  | 134.9 | model and solver |
| colab_s1 | NumPy | box-cpml-64 | double |  | 177.5 | model and solver |
| colab_s1 | NumPy | box-cpml-128 | single |  | 135.2 | model and solver |
| colab_s1 | NumPy | box-cpml-128 | double |  | 159.1 | model and solver |
| colab_s1 | C++, 1 thread | box-cpml-64 | single | 63.0 | 135.0 | model and solver |
| colab_s1 | C++, 1 thread | box-cpml-64 | double | 126.0 | 194.3 | model and solver |
| colab_s1 | C++, 2 threads | box-cpml-64 | single | 63.0 | 135.0 | model and solver |
| colab_s1 | C++, 2 threads | box-cpml-64 | double | 126.0 | 194.3 | model and solver |
| colab_s1 | C++, 1 thread | box-cpml-128 | single | 55.5 | 127.0 | model and solver |
| colab_s1 | C++, 1 thread | box-cpml-128 | double | 111.0 | 176.3 | model and solver |
| colab_s1 | C++, 2 threads | box-cpml-128 | single | 55.5 | 134.7 | model and solver |
| colab_s1 | C++, 2 threads | box-cpml-128 | double | 111.0 | 176.9 | model and solver |
| colab_s1 | C++, 1 thread | via80 | single | 56.8 | 138.2 | model and solver |
| colab_s1 | C++, 1 thread | via80 | double | 113.7 | 196.9 | model and solver |
| colab_s1 | C++, 2 threads | via80 | single | 56.8 | 139.6 | model and solver |
| colab_s1 | C++, 2 threads | via80 | double | 113.7 | 197.2 | model and solver |
| colab_s3 | Tesla T4, plain | box-cpml-64 | single | 63.0 | 64.0 | solver |
| colab_s3 | Tesla T4, final | box-cpml-64 | single | 42.0 | 48.0 | solver |
| colab_s3 | Tesla T4, plain | box-cpml-64 | double | 126.0 | 128.0 | solver |
| colab_s3 | Tesla T4, final | box-cpml-64 | double | 81.0 | 88.0 | solver |
| colab_s3 | Tesla T4, plain | box-cpml-128 | single | 55.5 | 60.0 | solver |
| colab_s3 | Tesla T4, final | box-cpml-128 | single | 34.5 | 39.0 | solver |
| colab_s3 | Tesla T4, plain | box-cpml-128 | double | 111.0 | 121.0 | solver |
| colab_s3 | Tesla T4, final | box-cpml-128 | double | 66.0 | 75.0 | solver |
| colab_s3 | Tesla T4, plain | box-cpml-192 | single | 53.0 | 57.2 | solver |
| colab_s3 | Tesla T4, final | box-cpml-192 | single | 32.0 | 35.6 | solver |
| colab_s3 | Tesla T4, plain | box-cpml-192 | double | 106.0 | 107.0 | solver |
| colab_s3 | Tesla T4, final | box-cpml-192 | double | 61.0 | 62.2 | solver |
| colab_s3 | Tesla T4, plain | box-cpml-256 | single | 51.8 | 52.6 | solver |
| colab_s3 | Tesla T4, final | box-cpml-256 | single | 30.8 | 31.5 | solver |
| colab_s3 | Tesla T4, plain | box-cpml-256 | double | 103.5 | 103.6 | solver |
| colab_s3 | Tesla T4, final | box-cpml-256 | double | 58.5 | 58.5 | solver |
| colab_s3 | Tesla T4, plain | box-cpml-320 | single | 51.0 | 51.5 | solver |
| colab_s3 | Tesla T4, final | box-cpml-320 | single | 30.0 | 30.3 | solver |
| colab_s3 | Tesla T4, plain | box-cpml-320 | double | 102.0 | 102.2 | solver |
| colab_s3 | Tesla T4, final | box-cpml-320 | double | 57.0 | 57.2 | solver |
| colab_s3 | Tesla T4, plain | via80 | single | 56.8 | 80.3 | solver |
| colab_s3 | Tesla T4, final | via80 | single | 35.9 | 51.6 | solver |
| colab_s3 | Tesla T4, plain | via80 | double | 113.7 | 129.0 | solver |
| colab_s3 | Tesla T4, final | via80 | double | 68.7 | 80.3 | solver |
| colab_s3 | Tesla T4, plain | via80-no-probes | single | 56.8 | 80.3 | solver |
| colab_s3 | Tesla T4, final | via80-no-probes | single | 35.8 | 51.6 | solver |
| colab_s3 | Tesla T4, plain | via80-no-probes | double | 113.7 | 129.0 | solver |
| colab_s3 | Tesla T4, final | via80-no-probes | double | 68.7 | 80.3 | solver |
| colab_s3 | Tesla T4, plain | via20 | single | 52.7 | 56.7 | solver |
| colab_s3 | Tesla T4, final | via20 | single | 31.7 | 35.3 | solver |
| colab_s3 | Tesla T4, plain | via20 | double | 105.3 | 110.7 | solver |
| colab_s3 | Tesla T4, final | via20 | double | 60.3 | 65.0 | solver |
| colab_s3 | Tesla T4, plain | via20-no-probes | single | 52.7 | 56.7 | solver |
| colab_s3 | Tesla T4, final | via20-no-probes | single | 31.7 | 35.3 | solver |
| colab_s3 | Tesla T4, plain | via20-no-probes | double | 105.3 | 110.7 | solver |
| colab_s3 | Tesla T4, final | via20-no-probes | double | 60.3 | 65.0 | solver |
| colab_s3 | Tesla T4, plain | box-pec-64 | single | 48.0 | 56.0 | solver |
| colab_s3 | Tesla T4, final | box-pec-64 | single | 27.0 | 24.0 | solver |
| colab_s3 | Tesla T4, plain | box-pec-64 | double | 96.0 | 104.0 | solver |
| colab_s3 | Tesla T4, final | box-pec-64 | double | 51.0 | 48.0 | solver |
| colab_s3 | Tesla T4, plain | box-pec-128 | single | 48.0 | 49.0 | solver |
| colab_s3 | Tesla T4, final | box-pec-128 | single | 27.0 | 27.0 | solver |
| colab_s3 | Tesla T4, plain | box-pec-128 | double | 96.0 | 97.0 | solver |
| colab_s3 | Tesla T4, final | box-pec-128 | double | 51.0 | 51.0 | solver |
| colab_s3 | Tesla T4, plain | box-pec-256 | single | 48.0 | 48.1 | solver |
| colab_s3 | Tesla T4, final | box-pec-256 | single | 27.0 | 27.0 | solver |
| colab_s3 | Tesla T4, plain | box-pec-256 | double | 96.0 | 96.1 | solver |
| colab_s3 | Tesla T4, final | box-pec-256 | double | 51.0 | 51.0 | solver |
| colab_s3 | Tesla T4, plain | rows-255 | single | 48.0 | 48.7 | solver |
| colab_s3 | Tesla T4, final | rows-255 | single | 27.0 | 27.1 | solver |
| colab_s3 | Tesla T4, plain | rows-256 | single | 48.0 | 48.5 | solver |
| colab_s3 | Tesla T4, final | rows-256 | single | 27.0 | 27.0 | solver |
| colab_s3 | Tesla T4, plain | rows-257 | single | 48.0 | 54.3 | solver |
| colab_s3 | Tesla T4, final | rows-257 | single | 27.0 | 31.4 | solver |
| colab_s3 | NumPy | box-cpml-64 | single |  | 134.7 | model and solver |
| colab_s3 | NumPy | box-cpml-64 | double |  | 177.2 | model and solver |
| colab_s3 | NumPy | box-cpml-128 | single |  | 135.1 | model and solver |
| colab_s3 | NumPy | box-cpml-128 | double |  | 159.6 | model and solver |
| colab_s3 | C++, 1 thread | box-cpml-64 | single | 63.0 | 134.7 | model and solver |
| colab_s3 | C++, 1 thread | box-cpml-64 | double | 126.0 | 195.0 | model and solver |
| colab_s3 | C++, 2 threads | box-cpml-64 | single | 63.0 | 134.3 | model and solver |
| colab_s3 | C++, 2 threads | box-cpml-64 | double | 126.0 | 194.5 | model and solver |
| colab_s3 | C++, 1 thread | box-cpml-128 | single | 55.5 | 135.0 | model and solver |
| colab_s3 | C++, 1 thread | box-cpml-128 | double | 111.0 | 176.4 | model and solver |
| colab_s3 | C++, 2 threads | box-cpml-128 | single | 55.5 | 127.2 | model and solver |
| colab_s3 | C++, 2 threads | box-cpml-128 | double | 111.0 | 176.8 | model and solver |
| colab_s3 | C++, 1 thread | via80 | single | 56.8 | 139.2 | model and solver |
| colab_s3 | C++, 1 thread | via80 | double | 113.7 | 188.4 | model and solver |
| colab_s3 | C++, 2 threads | via80 | single | 56.8 | 140.5 | model and solver |
| colab_s3 | C++, 2 threads | via80 | double | 113.7 | 196.6 | model and solver |

- `colab_s1`, Tesla T4, plain, single: largest grid 32,768,000 points.
- `colab_s1`, Tesla T4, plain, double: largest grid 32,768,000 points.
- `colab_s1`, NumPy, single: largest grid 2,097,152 points.
- `colab_s1`, NumPy, double: largest grid 2,097,152 points.
- `colab_s1`, C++, 1 thread, single: largest grid 2,097,152 points.
- `colab_s1`, C++, 1 thread, double: largest grid 2,097,152 points.
- `colab_s1`, C++, 2 threads, single: largest grid 2,097,152 points.
- `colab_s1`, C++, 2 threads, double: largest grid 2,097,152 points.
- `colab_s3`, Tesla T4, plain, single: largest grid 32,768,000 points.
- `colab_s3`, Tesla T4, final, single: largest grid 32,768,000 points.
- `colab_s3`, Tesla T4, plain, double: largest grid 32,768,000 points.
- `colab_s3`, Tesla T4, final, double: largest grid 32,768,000 points.
- `colab_s3`, NumPy, single: largest grid 2,097,152 points.
- `colab_s3`, NumPy, double: largest grid 2,097,152 points.
- `colab_s3`, C++, 1 thread, single: largest grid 2,097,152 points.
- `colab_s3`, C++, 1 thread, double: largest grid 2,097,152 points.
- `colab_s3`, C++, 2 threads, single: largest grid 2,097,152 points.
- `colab_s3`, C++, 2 threads, double: largest grid 2,097,152 points.

## Bytes from memory

Bytes per point of one step that the kernels for h and E read from the GPU's memory and wrote to it, measured by Nsight Compute (profile.csv). Counted are the bytes that the limit in the table of speeds is computed from. The caches were emptied before each kernel, or kept from one to the next.

| Folder | Stage | Case | Precision | Solver | Caches | Read B | Written B | Both B | Counted B |
|---|---|---|---|---|---|---|---|---|---|
| colab_s1 | bytes | box-cpml-192 | single | plain | emptied | 98.3 | 33.9 | 132.2 | 106.0 |
| colab_s1 | bytes | box-cpml-192 | double | plain | emptied | 201.4 | 66.6 | 268.1 | 212.0 |
| colab_s1 | bytes | box-cpml-256 | single | plain | emptied | 102.9 | 32.6 | 135.5 | 103.5 |
| colab_s1 | bytes | box-cpml-256 | double | plain | emptied | 203.5 | 63.9 | 267.4 | 207.0 |
| colab_s1 | bytes | box-cpml-320 | single | plain | emptied | 103.0 | 31.7 | 134.7 | 102.0 |
| colab_s1 | bytes | box-cpml-320 | double | plain | emptied | 213.1 | 62.2 | 275.3 | 204.0 |
| colab_s1 | reuse | box-cpml-192 | single | plain | kept | 98.7 | 34.0 | 132.8 | 106.0 |
| colab_s1 | reuse | box-cpml-192 | double | plain | kept | 201.4 | 66.7 | 268.0 | 212.0 |
| colab_s1 | changes | via20 | single | plain | emptied | 106.0 | 32.5 | 138.4 | 105.3 |
| colab_s1 | changes | via20 | double | plain | emptied | 211.7 | 66.5 | 278.2 | 210.6 |
| colab_s2 | changes | via20 | single | plain | emptied | 105.2 | 32.4 | 137.6 | 105.3 |
| colab_s2 | changes | via20 | double | plain | emptied | 209.7 | 66.2 | 275.9 | 210.6 |
| colab_s3 | bytes | box-cpml-192 | single | plain | emptied | 98.1 | 34.0 | 132.0 | 106.0 |
| colab_s3 | bytes | box-cpml-192 | single | final | emptied | 72.1 | 33.5 | 105.5 | 85.0 |
| colab_s3 | bytes | box-cpml-192 | double | plain | emptied | 201.2 | 66.6 | 267.8 | 212.0 |
| colab_s3 | bytes | box-cpml-192 | double | final | emptied | 142.1 | 66.3 | 208.5 | 167.0 |
| colab_s3 | bytes | box-cpml-256 | single | plain | emptied | 102.6 | 32.6 | 135.2 | 103.5 |
| colab_s3 | bytes | box-cpml-256 | single | final | emptied | 71.2 | 32.2 | 103.4 | 82.5 |
| colab_s3 | bytes | box-cpml-256 | double | plain | emptied | 203.5 | 64.0 | 267.5 | 207.0 |
| colab_s3 | bytes | box-cpml-256 | double | final | emptied | 149.5 | 63.7 | 213.2 | 162.0 |
| colab_s3 | bytes | box-cpml-320 | single | plain | emptied | 102.9 | 31.8 | 134.6 | 102.0 |
| colab_s3 | bytes | box-cpml-320 | single | final | emptied | 76.0 | 31.3 | 107.3 | 81.0 |
| colab_s3 | bytes | box-cpml-320 | double | plain | emptied | 213.6 | 62.2 | 275.8 | 204.0 |
| colab_s3 | bytes | box-cpml-320 | double | final | emptied | 161.0 | 61.9 | 222.9 | 159.0 |

## What the kernels are busy with

Percent of the time that the GPU's memory and its 64-bit units were busy in the kernels for h and E, which shows what limits them (stage limits of profile.csv). Both are shares of all cycles. V-015 and findings.txt of session 1 give the 64-bit units as a share of the cycles in which a multiprocessor was active. That share can be higher and is not steady (V-017). The profile runs single launches, and its kernels for E at a higher clock than was read next to the timed runs, so these shares need not hold there (V-017).

| Folder | Case | Precision | Solver | Memory, h | Memory, E | 64-bit units, h | 64-bit units, E |
|---|---|---|---|---|---|---|---|
| colab_s1 | box-cpml-256 | single | plain | 86 % | 90 % | 0 % | 0 % |
| colab_s1 | box-cpml-256 | double | plain | 89 % | 90 % | 46 % | 42 % |
| colab_s1 | via20 | single | plain | 76 % | 88 % | 0 % | 0 % |
| colab_s1 | via20 | double | plain | 88 % | 90 % | 47 % | 43 % |
| colab_s3 | box-cpml-256 | single | plain | 84 % | 90 % | 0 % | 0 % |
| colab_s3 | box-cpml-256 | single | final | 84 % | 87 % | 0 % | 0 % |
| colab_s3 | box-cpml-256 | double | plain | 88 % | 90 % | 46 % | 43 % |
| colab_s3 | box-cpml-256 | double | final | 88 % | 89 % | 46 % | 66 % |
| colab_s3 | via20 | single | plain | 76 % | 88 % | 0 % | 0 % |
| colab_s3 | via20 | single | final | 64 % | 81 % | 0 % | 0 % |
| colab_s3 | via20 | double | plain | 87 % | 89 % | 47 % | 43 % |
| colab_s3 | via20 | double | final | 84 % | 86 % | 47 % | 71 % |

## Changes

Each change against what it was compared with, in pairs of five rounds (D-036). Gain is the median of t(against) / t(change), range its smallest and largest ratio, band the ratios of the reference against itself. Bound is the gain that fewer bytes could give, counted as in the script's docstring. A bound of 1.000 means that the change moves the same bytes by this count: what it gains has another cause, such as fewer launches or aligned rows. Slabs have no bound: they save bytes by reuse in the cache, which the count does not see. The profiler measured up to 25 % less (box-cpml-192 in single, slabs of one plane, V-015).

In the figure `join_probes` is one launch for all probes, `material_table` is material table in place of coefficients, `mixed_precision` is coefficients in single with fields in double, `shared_memory` is shared memory in the kernel for H, `pad_rows` is padded rows (a multiple of 32 points), `one_kernel` is one kernel for H and E, `slab` is slabs of n planes.

| Folder | Stage | Case | Precision | Change | Against | Gain | Range | Band | Verdict | Bound |
|---|---|---|---|---|---|---|---|---|---|---|
| colab_s1 | changes | via80 | single | join_probes=True | plain | 1.251 | 1.247 to 1.252 | 0.996 to 0.997 | helped | 1.000 |
| colab_s1 | changes | via80 | double | join_probes=True | plain | 1.182 | 1.179 to 1.184 | 1.001 to 1.003 | helped | 1.000 |
| colab_s1 | changes | via20 | single | join_probes=True | plain | 1.072 | 1.071 to 1.073 | 1.000 to 1.002 | helped | 1.000 |
| colab_s1 | changes | via20 | single | block_z=64 block_y=4 | plain | 1.024 | 1.023 to 1.026 | 1.000 to 1.002 | no measurable effect | 1.000 |
| colab_s1 | changes | via20 | single | block_z=128 block_y=1 | plain | 1.032 | 1.031 to 1.033 | 1.000 to 1.002 | helped | 1.000 |
| colab_s1 | changes | via20 | single | block_z=1 block_y=128 | plain | 0.268 | 0.268 to 0.268 | 1.000 to 1.002 | hurt | 1.000 |
| colab_s1 | changes | via20 | single | slab=1 | plain | 0.930 | 0.929 to 0.931 | 1.000 to 1.002 | hurt |  |
| colab_s1 | changes | via20 | single | slab=2 | plain | 0.992 | 0.990 to 0.993 | 1.000 to 1.002 | no measurable effect |  |
| colab_s1 | changes | via20 | single | slab=4 | plain | 0.941 | 0.941 to 0.944 | 1.000 to 1.002 | hurt |  |
| colab_s1 | changes | via20 | single | slab=16 | plain | 0.981 | 0.979 to 0.982 | 1.000 to 1.002 | no measurable effect |  |
| colab_s1 | changes | via20 | double | join_probes=True | plain | 1.055 | 1.054 to 1.055 | 1.002 to 1.004 | helped | 1.000 |
| colab_s1 | changes | via20 | double | slab=1 | plain | 0.900 | 0.899 to 0.902 | 1.002 to 1.004 | hurt |  |
| colab_s1 | changes | via20 | double | slab=2 | plain | 0.907 | 0.906 to 0.907 | 1.002 to 1.004 | hurt |  |
| colab_s1 | changes | via20 | double | slab=4 | plain | 0.921 | 0.920 to 0.922 | 1.002 to 1.004 | hurt |  |
| colab_s1 | changes | via20 | double | slab=16 | plain | 0.978 | 0.978 to 0.980 | 1.002 to 1.004 | no measurable effect |  |
| colab_s1 | changes | box-cpml-256 | single | join_probes=True | plain | 1.001 | 1.001 to 1.002 | 1.000 to 1.002 | no measurable effect | 1.000 |
| colab_s1 | changes | box-cpml-256 | single | block_z=64 block_y=4 | plain | 0.997 | 0.996 to 0.998 | 1.000 to 1.002 | no measurable effect | 1.000 |
| colab_s1 | changes | box-cpml-256 | single | block_z=128 block_y=1 | plain | 0.994 | 0.994 to 0.998 | 1.000 to 1.002 | no measurable effect | 1.000 |
| colab_s1 | changes | box-cpml-256 | single | block_z=1 block_y=128 | plain | 0.216 | 0.215 to 0.216 | 1.000 to 1.002 | hurt | 1.000 |
| colab_s1 | changes | box-cpml-256 | single | slab=1 | plain | 0.871 | 0.871 to 0.872 | 1.000 to 1.002 | hurt |  |
| colab_s1 | changes | box-cpml-256 | single | slab=2 | plain | 0.875 | 0.875 to 0.875 | 1.000 to 1.002 | hurt |  |
| colab_s1 | changes | box-cpml-256 | single | slab=4 | plain | 0.917 | 0.917 to 0.918 | 1.000 to 1.002 | hurt |  |
| colab_s1 | changes | box-cpml-256 | single | slab=16 | plain | 0.979 | 0.979 to 0.982 | 1.000 to 1.002 | no measurable effect |  |
| colab_s1 | changes | box-cpml-256 | double | join_probes=True | plain | 1.003 | 1.002 to 1.003 | 1.002 to 1.003 | no measurable effect | 1.000 |
| colab_s1 | changes | box-cpml-256 | double | slab=1 | plain | 0.859 | 0.859 to 0.859 | 1.002 to 1.003 | hurt |  |
| colab_s1 | changes | box-cpml-256 | double | slab=2 | plain | 0.881 | 0.880 to 0.882 | 1.002 to 1.003 | hurt |  |
| colab_s1 | changes | box-cpml-256 | double | slab=4 | plain | 0.938 | 0.937 to 0.939 | 1.002 to 1.003 | hurt |  |
| colab_s1 | changes | box-cpml-256 | double | slab=16 | plain | 0.986 | 0.986 to 0.986 | 1.002 to 1.003 | no measurable effect |  |
| colab_s1 | changes | box-cpml-192 | single | slab=1 | plain | 0.839 | 0.838 to 0.841 | 1.009 to 1.011 | hurt |  |
| colab_s1 | changes | box-cpml-192 | single | slab=2 | plain | 0.907 | 0.905 to 0.908 | 1.009 to 1.011 | hurt |  |
| colab_s1 | changes | box-cpml-192 | single | slab=4 | plain | 0.886 | 0.884 to 0.886 | 1.009 to 1.011 | hurt |  |
| colab_s1 | changes | box-cpml-192 | single | slab=16 | plain | 0.966 | 0.966 to 0.968 | 1.009 to 1.011 | hurt |  |
| colab_s1 | changes | box-cpml-192 | double | slab=1 | plain | 0.851 | 0.850 to 0.853 | 1.000 to 1.001 | hurt |  |
| colab_s1 | changes | box-cpml-192 | double | slab=2 | plain | 0.882 | 0.880 to 0.883 | 1.000 to 1.001 | hurt |  |
| colab_s1 | changes | box-cpml-192 | double | slab=4 | plain | 0.902 | 0.902 to 0.903 | 1.000 to 1.001 | hurt |  |
| colab_s1 | changes | box-cpml-192 | double | slab=16 | plain | 0.973 | 0.972 to 0.973 | 1.000 to 1.001 | no measurable effect |  |
| colab_s1 | fmad | box-cpml-192 | single | PCBFIELD_FMAD=OFF | plain | 1.001 | 0.995 to 1.006 |  | loses less than 3 % | 1.000 |
| colab_s1 | fmad | box-cpml-192 | double | PCBFIELD_FMAD=OFF | plain | 0.966 | 0.965 to 0.966 |  | loses 3 % or more | 1.000 |
| colab_s1 | fmad | via20 | single | PCBFIELD_FMAD=OFF | plain | 1.004 | 1.001 to 1.007 |  | loses less than 3 % | 1.000 |
| colab_s1 | fmad | via20 | double | PCBFIELD_FMAD=OFF | plain | 0.978 | 0.973 to 0.983 |  | loses less than 3 % | 1.000 |
| colab_s2 | changes | via80 | single | material_table=True | plain | 1.111 | 1.109 to 1.111 | 0.993 to 0.999 | helped | 1.227 |
| colab_s2 | changes | via80 | single | pad_rows=True | plain | 1.059 | 1.056 to 1.061 | 0.993 to 0.999 | helped | 1.000 |
| colab_s2 | changes | via80 | single | one_kernel=True | plain | 0.912 | 0.907 to 0.916 | 0.993 to 0.999 | hurt | 1.268 |
| colab_s2 | changes | via80 | single | block_z=32 block_y=8 shared_memory=True | block_z=32 block_y=8 | 1.010 | 1.008 to 1.012 | 0.992 to 0.998 | no measurable effect | 1.000 |
| colab_s2 | changes | via80 | double | material_table=True | plain | 1.111 | 1.102 to 1.113 | 0.999 to 1.004 | helped | 1.247 |
| colab_s2 | changes | via80 | double | mixed_precision=True | plain | 1.053 | 1.049 to 1.055 | 0.999 to 1.004 | helped | 1.118 |
| colab_s2 | changes | via80 | double | pad_rows=True | plain | 1.029 | 1.025 to 1.030 | 0.999 to 1.004 | no measurable effect | 1.000 |
| colab_s2 | changes | via80 | double | one_kernel=True | plain | 0.713 | 0.710 to 0.715 | 0.999 to 1.004 | hurt | 1.268 |
| colab_s2 | changes | via80 | double | block_z=32 block_y=8 shared_memory=True | block_z=32 block_y=8 | 1.001 | 1.000 to 1.002 | 1.001 to 1.002 | no measurable effect | 1.000 |
| colab_s2 | changes | via20 | single | material_table=True | plain | 1.110 | 1.104 to 1.114 | 1.000 to 1.001 | helped | 1.249 |
| colab_s2 | changes | via20 | single | pad_rows=True | plain | 1.105 | 1.104 to 1.106 | 1.000 to 1.001 | helped | 1.000 |
| colab_s2 | changes | via20 | single | one_kernel=True | plain | 0.831 | 0.830 to 0.832 | 1.000 to 1.001 | hurt | 1.295 |
| colab_s2 | changes | via20 | single | block_z=32 block_y=8 shared_memory=True | block_z=32 block_y=8 | 1.014 | 1.013 to 1.017 | 1.000 to 1.003 | no measurable effect | 1.000 |
| colab_s2 | changes | via20 | double | material_table=True | plain | 1.104 | 1.101 to 1.104 | 1.001 to 1.003 | helped | 1.272 |
| colab_s2 | changes | via20 | double | mixed_precision=True | plain | 1.022 | 1.018 to 1.023 | 1.001 to 1.003 | no measurable effect | 1.129 |
| colab_s2 | changes | via20 | double | pad_rows=True | plain | 1.039 | 1.038 to 1.042 | 1.001 to 1.003 | helped | 1.000 |
| colab_s2 | changes | via20 | double | one_kernel=True | plain | 0.645 | 0.644 to 0.646 | 1.001 to 1.003 | hurt | 1.295 |
| colab_s2 | changes | via20 | double | block_z=32 block_y=8 shared_memory=True | block_z=32 block_y=8 | 1.004 | 1.002 to 1.007 | 1.003 to 1.007 | no measurable effect | 1.000 |
| colab_s2 | changes | box-cpml-256 | single | material_table=True | plain | 1.163 | 1.149 to 1.177 | 1.002 to 1.003 | helped | 1.255 |
| colab_s2 | changes | box-cpml-256 | single | one_kernel=True | plain | 0.736 | 0.735 to 0.742 | 1.002 to 1.003 | hurt | 1.302 |
| colab_s2 | changes | box-cpml-256 | single | block_z=32 block_y=8 shared_memory=True | block_z=32 block_y=8 | 1.017 | 1.017 to 1.017 | 1.003 to 1.004 | no measurable effect | 1.000 |
| colab_s2 | changes | box-cpml-256 | double | material_table=True | plain | 1.058 | 1.052 to 1.067 | 0.995 to 1.005 | helped | 1.278 |
| colab_s2 | changes | box-cpml-256 | double | mixed_precision=True | plain | 0.989 | 0.978 to 0.994 | 0.995 to 1.005 | no measurable effect | 1.131 |
| colab_s2 | changes | box-cpml-256 | double | one_kernel=True | plain | 0.630 | 0.629 to 0.633 | 0.995 to 1.005 | hurt | 1.302 |
| colab_s2 | changes | box-cpml-256 | double | block_z=32 block_y=8 shared_memory=True | block_z=32 block_y=8 | 0.999 | 0.996 to 1.003 | 1.002 to 1.003 | no measurable effect | 1.000 |
| colab_s2 | changes | rows-255 | single | pad_rows=True | plain | 1.163 | 1.160 to 1.166 | 1.001 to 1.009 | helped | 1.000 |
| colab_s2 | changes | rows-257 | single | pad_rows=True | plain | 1.122 | 1.120 to 1.122 | 1.000 to 1.000 | helped | 1.000 |
| colab_s2 | combination | via80 | single | join_probes=True material_table=True pad_rows=True | plain | 1.557 | 1.551 to 1.563 | 0.994 to 1.000 | helped | 1.227 |
| colab_s2 | combination | via80 | single | material_table=True pad_rows=True | join_probes=True material_table=True pad_rows=True | 0.767 | 0.759 to 0.771 | 0.988 to 1.003 | hurt | 1.000 |
| colab_s2 | combination | via80 | single | join_probes=True pad_rows=True | join_probes=True material_table=True pad_rows=True | 0.883 | 0.882 to 0.886 | 0.988 to 1.003 | hurt | 0.815 |
| colab_s2 | combination | via80 | single | join_probes=True material_table=True | join_probes=True material_table=True pad_rows=True | 0.887 | 0.883 to 0.890 | 0.988 to 1.003 | hurt | 1.000 |
| colab_s2 | combination | via80 | double | join_probes=True material_table=True pad_rows=True | plain | 1.311 | 1.306 to 1.312 | 1.000 to 1.001 | helped | 1.247 |
| colab_s2 | combination | via80 | double | material_table=True pad_rows=True | join_probes=True material_table=True pad_rows=True | 0.886 | 0.880 to 0.893 | 0.997 to 1.004 | hurt | 1.000 |
| colab_s2 | combination | via80 | double | join_probes=True pad_rows=True | join_probes=True material_table=True pad_rows=True | 0.930 | 0.928 to 0.932 | 0.997 to 1.004 | hurt | 0.802 |
| colab_s2 | combination | via80 | double | join_probes=True material_table=True | join_probes=True material_table=True pad_rows=True | 0.966 | 0.961 to 0.971 | 0.997 to 1.004 | hurt | 1.000 |
| colab_s2 | combination | via20 | single | join_probes=True material_table=True pad_rows=True | plain | 1.367 | 1.361 to 1.371 | 0.996 to 1.005 | helped | 1.249 |
| colab_s2 | combination | via20 | single | material_table=True pad_rows=True | join_probes=True material_table=True pad_rows=True | 0.921 | 0.919 to 0.922 | 0.996 to 0.999 | hurt | 1.000 |
| colab_s2 | combination | via20 | single | join_probes=True pad_rows=True | join_probes=True material_table=True pad_rows=True | 0.874 | 0.874 to 0.876 | 0.996 to 0.999 | hurt | 0.801 |
| colab_s2 | combination | via20 | single | join_probes=True material_table=True | join_probes=True material_table=True pad_rows=True | 0.873 | 0.871 to 0.875 | 0.996 to 0.999 | hurt | 1.000 |
| colab_s2 | combination | via20 | double | join_probes=True material_table=True pad_rows=True | plain | 1.182 | 1.181 to 1.182 | 1.002 to 1.003 | helped | 1.272 |
| colab_s2 | combination | via20 | double | material_table=True pad_rows=True | join_probes=True material_table=True pad_rows=True | 0.963 | 0.957 to 0.970 | 0.998 to 1.002 | hurt | 1.000 |
| colab_s2 | combination | via20 | double | join_probes=True pad_rows=True | join_probes=True material_table=True pad_rows=True | 0.923 | 0.919 to 0.929 | 0.998 to 1.002 | hurt | 0.786 |
| colab_s2 | combination | via20 | double | join_probes=True material_table=True | join_probes=True material_table=True pad_rows=True | 0.953 | 0.948 to 0.958 | 0.998 to 1.002 | hurt | 1.000 |
| colab_s2 | combination | box-cpml-256 | single | join_probes=True material_table=True pad_rows=True | plain | 1.167 | 1.154 to 1.180 | 0.996 to 1.003 | helped | 1.255 |
| colab_s2 | combination | box-cpml-256 | single | material_table=True pad_rows=True | join_probes=True material_table=True pad_rows=True | 0.998 | 0.996 to 0.999 | 0.995 to 1.000 | no measurable effect | 1.000 |
| colab_s2 | combination | box-cpml-256 | single | join_probes=True pad_rows=True | join_probes=True material_table=True pad_rows=True | 0.836 | 0.833 to 0.836 | 0.995 to 1.000 | hurt | 0.797 |
| colab_s2 | combination | box-cpml-256 | single | join_probes=True material_table=True | join_probes=True material_table=True pad_rows=True | 0.998 | 0.996 to 1.002 | 0.995 to 1.000 | no measurable effect | 1.000 |
| colab_s2 | combination | box-cpml-256 | double | join_probes=True material_table=True pad_rows=True | plain | 1.063 | 1.057 to 1.071 | 0.994 to 1.007 | helped | 1.278 |
| colab_s2 | combination | box-cpml-256 | double | material_table=True pad_rows=True | join_probes=True material_table=True pad_rows=True | 0.999 | 0.995 to 1.001 | 0.996 to 1.001 | no measurable effect | 1.000 |
| colab_s2 | combination | box-cpml-256 | double | join_probes=True pad_rows=True | join_probes=True material_table=True pad_rows=True | 0.937 | 0.931 to 0.942 | 0.996 to 1.001 | hurt | 0.783 |
| colab_s2 | combination | box-cpml-256 | double | join_probes=True material_table=True | join_probes=True material_table=True pad_rows=True | 0.999 | 0.997 to 1.002 | 0.996 to 1.001 | no measurable effect | 1.000 |

## What was kept

| Folder | Change | Lines | Gain needed | Best alone | Together | Kept | Reason |
|---|---|---|---|---|---|---|---|
| colab_s2 | join_probes | 95 | 1.15 |  | 1.001 to 1.304 | yes | gains 1.304 together |
| colab_s2 | material_table | 117 | 1.15 | 1.163 | 1.067 to 1.197 | yes | gains 1.197 together |
| colab_s2 | mixed_precision | 69 | 1.15 | 1.053 |  | no | not combined; float64: cannot be combined with material_table, which gained more alone |
| colab_s2 | shared_memory | 74 | 1.15 | 1.017 |  | no | did not help alone on any case of the rule |
| colab_s2 | pad_rows | 68 | 1.15 | 1.105 | 1.001 to 1.145 | no | gains less than 15 % together |
| colab_s2 | one_kernel | 205 | 1.15 | 0.912 |  | no | loses more than 3 % alone: 0.630 on box-cpml-256 float64 |
