"""Layout and physics constants for the sprung house (no pxr imports, so scripts can use them before Kit starts).

The USD itself is written by ``make_house.py``.
"""

import math
from pathlib import Path

OUT_DEFAULT = Path(__file__).resolve().parent / "house.usda"

BUCKET = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/NVIDIA"
MDL = f"{BUCKET}/Materials/2023_1/Base"
ARCHVIS = f"{BUCKET}/Assets/ArchVis/Residential"

# ---- house geometry (metres, world frame; the house is built around the origin) ----
FLOOR_TOP = 0.30  # floor surface height (the house stands on a plinth)
IN_X, IN_Y = 3.0, 2.25  # interior half-extents
WALL_T = 0.15
WALL_TOP = FLOOR_TOP + 2.5
PITCH = math.radians(30.0)
EAVE = 0.35  # roof overhang beyond the walls
ROOF_T = 0.06  # roof boards
OUT_X, OUT_Y = IN_X + WALL_T, IN_Y + WALL_T
RIDGE_Z = WALL_TOP + OUT_Y * math.tan(PITCH)  # underside of the boards at the ridge
HOUSE_MASS = 900.0  # a light timber cabin (exaggerated on purpose so the stomping shows)

# shingles (front slope only, that's the one the cameras see)
SHINGLE = (0.40, 0.30, 0.02)  # along x, down-slope, thickness
SHINGLE_GAP = (0.025, 0.035)
SHINGLE_MASS = 1.0
# (static, dynamic) friction grades, combined with "min" so these are the actual values on the boards.
# tan(30 deg) = 0.577. PhysX drops to dynamic friction at the slightest slip, so a tile only stays put if
# its *dynamic* friction beats the slope too. The loose grades are barely above it: still in a calm house,
# but every jolt slides them a little further and they hardly decelerate, so a shaking roof sheds them.
SHINGLE_GRIP = ((0.60, 0.581), (0.62, 0.585), (0.68, 0.60))
BOARD_FRICTION = (1.0, 1.0)

# where the fridge starts (it is spawned by the script; the food is placed in its frame)
FRIDGE_SPAWN = (-1.8, -1.0, math.pi)  # x, y, yaw: door facing the open (camera) side


def _spring(freq_hz: float, zeta: float, mass: float) -> tuple[float, float]:
    w = 2 * math.pi * freq_hz
    return mass * w * w, 2 * zeta * mass * w


# springs that hold the house: (stiffness, damping) per axis. Angular values are per *radian* here
# (inertia about the base ~3000 kg m^2) and converted to USD's per-degree units when written.
SPRINGS = {
    "transX": _spring(1.8, 0.08, HOUSE_MASS),
    "transY": _spring(1.8, 0.08, HOUSE_MASS),
    "transZ": _spring(5.0, 0.15, HOUSE_MASS),
    # stiff in rocking: a soft one lets the fridge's and shingles' weight lean the house and steepen the roof
    "rotX": _spring(4.0, 0.08, 3000.0),
    "rotY": _spring(4.0, 0.08, 3000.0),
    "rotZ": _spring(4.0, 0.10, 3000.0),
}
