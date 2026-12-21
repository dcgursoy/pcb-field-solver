Scripts that produce the numbers and figures quoted in the README and the design log. The name of a script
starts with the phase that it belongs to; `example_board.py` and `output.py` are shared by several scripts.

Run one with `uv run --no-sync python analysis/NAME.py`. Those that run the 3D solver need the compiled module, which is
built with `PCBFIELD_CUDA=ON uv sync` ([README](../README.md#building-and-testing)).
