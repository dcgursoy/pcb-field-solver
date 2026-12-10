Written by `analysis/phase2_validation.py`.

| Test | Reference | Limit | Largest error |
|---|---|---|---|
| Plane wave, speed, 40 to 100 cells per wavelength | speed of light | 0.1 % | 0.069 % |
| Plane wave, speed, 10 to 100 cells per wavelength | Yee dispersion relation | 0.1 % | 0.0006 % |
| Standing waves of 7 modes, 4 to 17 cells per wavelength | Yee dispersion relation | 1e-9 % | 2.2e-13 % |
| Cavity 30 x 24 x 18 mm, 8 lowest modes, 3 mm cells | analytical frequencies | 2 % | 1.3 % |
| Cavity 30 x 24 x 18 mm, 8 lowest modes, 1.5 mm cells | analytical frequencies | 0.5 % | 0.33 % |
| Cavity 30 x 24 x 18 mm, 8 lowest modes, 0.75 mm cells | analytical frequencies | 0.2 % | 0.081 % |
| The same on all three grids | Yee dispersion relation | 0.001 % | 0.00014 % |
| Cavity with a dielectric, E parallel to its surface, 0.25 mm cells | analytical (transcendental equation) | 0.1 % | 0.021 % |
| Cavity with a dielectric, E crossing its surface, 0.25 mm cells | analytical (transcendental equation) | 0.1 % | 0.012 % |
| CPML of 10 cells of 1 mm, 35 GHz pulse from a point source 10 mm away | grid without reflections | -40 dB | -78 dB |
| CPML of 10 cells of 1 mm, 8.75 GHz pulse from a point source 10 mm away | grid without reflections | -40 dB | -41 dB |
| CPML of 10 cells of 1 mm, plane wave, 50 MHz to 30 GHz | computed from the update equations | -40 dB | -53 dB |
