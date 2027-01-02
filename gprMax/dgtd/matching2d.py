"""Matching profiles for the four sides of an in-plane Yee rectangle."""

from dataclasses import dataclass

import numpy as np
from scipy.constants import c

from .matching import WHITNEY, MatchingProfile


@dataclass(frozen=True, eq=False)
class MatchingProfile2D(MatchingProfile):
    """Planar storage and the strength of the reciprocal trace correction."""

    weight: float = 0.0


def _profile(rows, weight=0.0):
    table = np.array(rows, dtype=float)
    table.setflags(write=False)
    name = "compact" if len(rows) == 3 else "broadband"
    return MatchingProfile2D(name, table, weight=weight)


# C M R B from testing.dgtd.subgrid_interface_matching.fit_matching2d.
# TM uses C, M and R. TE uses C, M and B. Order widest first.
_PROFILES = {
    ("TM", 1): (
        _profile(
            [
                [0.451559, 0.9785451, 0.42, 1.0],
                [1.08, 0.9594259, 0.9836821, 1.0],
                [0.9613982, 1.034392, 1.0244714, 1.0],
                [1.0070428, 1.0276371, 1.0718465, 1.0],
            ],
            weight=-0.006972,
        ),
        _profile(
            [
                [0.4522056, 1.0055085, 0.4207916, 1.0],
                [1.08, 0.92, 0.9992084, 1.0],
                [0.9677944, 1.0744915, 1.08, 1.0],
            ]
        ),
    ),
    ("TM", 4): (
        _profile(
            [
                [0.4209134, 0.9488367, 0.4366167, 1.0],
                [1.08, 1.0150092, 1.0079255, 1.0],
                [0.9641217, 1.006042, 1.0218214, 1.0],
                [1.0349649, 1.0301121, 1.0336363, 1.0],
            ],
            weight=0.05,
        ),
        _profile(
            [
                [0.4238664, 0.9565398, 0.42, 1.0],
                [1.08, 1.0269435, 1.0244701, 1.0],
                [0.9961336, 1.0165167, 1.0555299, 1.0],
            ]
        ),
    ),
    ("TE", 1): (
        _profile(
            [
                [0.4721746, 1.0353794, 0.5, 1.0150726],
                [1.08, 0.92, 1.0, 0.9840332],
                [0.9654772, 1.0362306, 1.0, 0.9858301],
                [0.9823482, 1.00839, 1.0, 1.0150641],
            ],
            weight=-0.0427955,
        ),
        _profile(
            [
                [0.4579308, 1.0268892, 0.5, 0.9679517],
                [1.08, 0.92, 1.0, 1.0096842],
                [0.9620692, 1.0531108, 1.0, 1.0223641],
            ]
        ),
    ),
    ("TE", 4): (
        _profile(
            [
                [0.4423299, 0.9987571, 0.5, 1.0120466],
                [1.08, 0.9794824, 1.0, 0.9724734],
                [0.9655078, 1.0119505, 1.0, 0.9963937],
                [1.0121623, 1.00981, 1.0, 1.0190863],
            ],
            weight=-0.0054359,
        ),
        _profile(
            [
                [0.4358098, 0.9902607, 0.5, 1.0006073],
                [1.08, 0.991872, 1.0, 0.9786596],
                [0.9841902, 1.0178673, 1.0, 1.0207331],
            ]
        ),
    ),
}


def matching_candidates(spec, dl, dt, medium):
    """Use only the physical plane to identify a calibrated Courant number."""
    requested = spec.interface_matching
    if requested == "auto-scan":
        requested = "auto"
    if requested == "none":
        return (WHITNEY,), "explicit selection"
    reason = None
    if requested not in ("compact", "broadband", "auto"):
        raise ValueError(f"Unsupported 2D interface_matching={requested!r}")
    if not np.isclose(dl[0], dl[1], rtol=1e-12, atol=0):
        reason = "square in-plane Yee cells"
    elif not np.isclose(dt * c * np.sqrt(2) / dl[0], 1, rtol=1e-12, atol=0):
        reason = "the full 2D Yee Courant step"
    elif spec.time_integrator not in ("verlet", "lts-verlet") or spec.order != 2:
        reason = "a P2 Verlet subgrid"
    elif getattr(medium, "poles", 0) or medium.sm or medium.mr != 1:
        reason = "a nondispersive nonmagnetic exterior"
    elif not (
        (medium.er == 1 and not medium.se)
        or (medium.er == 4 and medium.se * dl[0] <= 5e-5 * (1 + 1e-12))
    ):
        reason = "vacuum or er=4 with sigma * dx <= 5e-5 S"
    if reason:
        if requested != "auto":
            raise ValueError(f"2D DGTD interface_matching={requested!r} requires {reason}")
        return (WHITNEY,), f"2D matching requires {reason}"
    mode = spec.mode.polarisation
    profiles = _PROFILES[mode, medium.er]
    if requested == "auto":
        return (*profiles, WHITNEY), f"2D {mode} calibration er={medium.er:g}"
    selected = next(profile for profile in profiles if profile.name == requested)
    return (selected,), "explicit selection"
