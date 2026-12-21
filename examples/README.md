`impedance.py` computes the impedance of a microstrip and of a stripline pair with the 2D solver. Run it with
`uv run --no-sync python examples/impedance.py`.

`line_3d.py` runs the board's microstrip in the 2D and in the 3D solver. It needs the compiled module, but no GPU
([README](../README.md#building-and-testing)).

`stackups/six_layer.yaml` is the six-layer example board: its layers, materials and lines. The scripts in `analysis/` read
it for the results of the board.
