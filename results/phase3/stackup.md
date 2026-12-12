Written by `analysis/phase3_stackup.py` from `examples/stackups/six_layer.yaml` (six-layer example).
Impedances from Phase 1's extrapolated Laplace solve, in the default box of
`stackup.line_section`, at the width rounded to 1 µm.

| Line | Layer | Quantity | Target (ohm) | Width before rounding (mm) | Width (mm) | Impedance (ohm) | Impedance - target (ohm) | eps_eff |
|---|---|---|---|---|---|---|---|---|
| se50_L1 | L1 | Z0 | 50 | 0.14361 | 0.144 | 49.9358 | -0.0642 | 2.8346 |
| diff100_L3 | L3 | Z_diff (odd mode) | 100 | 0.14886 | 0.149 | 99.9738 | -0.0262 | 4.2000 |

Assumptions of the stackup:

- eps_r 4.2 for all dielectrics, lossless, frequency independent (typical FR-4)
- inner copper 1 oz = 0.035 mm; L6 mirrors L1 (2 oz); PP3 mirrors PP1
- cores 0.360 mm; PP2 0.376 mm set by the total; symmetric build
- thicknesses measured between copper surfaces; prepreg fills the L3 copper layer
- rectangular traces, no etch factor, no plating, no solder mask
- L4 (power) is an AC ground; pair spacing 0.200 mm
