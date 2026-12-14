"""The example board of Phase 3, and the 50 ohm trace on L3 that the analysis scripts add to it.

The file (examples/stackups/six_layer.yaml) has a single trace on L1 and a pair on L3. The
cross-check with openEMS (phase3_openems.py) and the crosstalk of Phase 4 also need a single 50 ohm
trace on L3. It is added here rather than written into the file, whose lines are the board's results
of Phase 3 (phase3_board.py): a new line there would change them.
"""

import yaml
from output import ROOT

from pcbfield import stackup

BOARD = ROOT / "examples" / "stackups" / "six_layer.yaml"
SE50_L3 = "se50_L3"


def board_stackup():
    """The example board with a 50 ohm line on L3, se50_L3, whose width is still to be designed."""
    data = yaml.safe_load(BOARD.read_text())
    data["lines"].append({"name": SE50_L3, "layer": "L3", "width": None, "target_z0": 50})
    return stackup.parse_stackup(data)


def se50_l3_width(stack):
    """The width of se50_L3, designed as the lines of the file are (design log, D-022).

    Phase 1's width for 50 ohm (stackup.design_width), rounded to 1 um.
    """
    return stackup.round_width(stackup.design_width(stack, SE50_L3))
