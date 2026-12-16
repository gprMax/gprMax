"""Spatial matching for a cubic Yee host at full Courant in vacuum."""

import numpy as np

# Rows run from the interface outwards. Columns are tangential electric
# and magnetic masses C, M and normal magnetic and electric stiffnesses R, B.
# Fit to oblique TE and TM waves at 10 and 6 host cells per wavelength.
SPATIAL = np.array(
    [
        [0.46391795713409417, 1.0074711594489516, 0.38622464618764013, 1.0119026237969169],
        [1.157248097689884, 1.022403134721254, 1.1963088579975614, 1.0071809955170015],
        [0.9317785733165814, 0.9701257058297943, 0.9174664958147986, 0.9809163806860816],
    ]
)
SPATIAL.setflags(write=False)


def automatic_profile(integrator, cubic, courant, medium):
    """Select a calibrated profile before checking the three-row footprint."""
    if integrator != "verlet":
        return "none", "matching requires uniform Verlet"
    if not cubic:
        return "none", "matching requires cubic Yee cells"
    if not np.isclose(courant, 1.0, rtol=1e-12, atol=0):
        return "none", "host step differs from full Courant"
    if medium.er != 1 or medium.mr != 1:
        return "none", "no calibration for this exterior material"
    return "spatial-only", "full Courant with a vacuum exterior"
