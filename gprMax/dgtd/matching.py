"""Spatial matching for a cubic Yee host at full Courant."""

from dataclasses import dataclass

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

# Four normal sections and a reciprocal transverse transformer. Like SPATIAL,
# these weights apply to the entire pulse, independent of frequency and angle.
BROADBAND = np.array(
    [
        [0.40326002071924516, 0.9227820134877933, 0.3743065710140425, 0.928959166445935],
        [1.171216769088193, 1.092822978091223, 1.1386399160203526, 1.0680809512502585],
        [0.9713680701199631, 0.9615395434331563, 0.9804485447769522, 0.9808773067049288],
        [1.0091959263115196, 1.0228554649878272, 1.0066049681886526, 1.0220825755988776],
    ]
)
BROADBAND.setflags(write=False)

# Isotropic TM and TE terms and the Cartesian anisotropy, in that order.
TRANSVERSE = (0.002854785342717127, 0.04607867189843488, -0.03391039882109011)


@dataclass(frozen=True, eq=False)
class MatchingProfile:
    """A calibrated interface. A missing mass table denotes geometric Whitney."""

    name: str
    rows: np.ndarray | None = None
    transverse: tuple[float, float, float] | None = None
    edge_matching: bool = False
    phase_correction: str = "none"
    version: int = 1

    @property
    def halo(self):
        return 1 if self.rows is None else len(self.rows)


WHITNEY = MatchingProfile("none")
COMPACT = MatchingProfile("compact", SPATIAL)
WIDEBAND = MatchingProfile("broadband", BROADBAND, transverse=TRANSVERSE, edge_matching=True)
WIDEBAND_PHASE = MatchingProfile(
    "broadband-phase", BROADBAND, transverse=TRANSVERSE, edge_matching=True, phase_correction="aperture"
)
PROFILES = {p.name: p for p in (WHITNEY, COMPACT, WIDEBAND, WIDEBAND_PHASE)}


# Direct mass additions on three successive slow Yee samples. The columns
# multiply squared differences 1:2, 2:3 and the squared 1:3 half-difference.
# Row order is E_t, H_t, H_n, E_n. The full mass is positive definite even
# though some individual difference weights are negative.
PHASE = np.array(
    [
        [0.04453282495987138, 0.03960746609630424, -0.030988200206689465],
        [0.05707644973300255, 0.03001884128732144, -0.04221092689379502],
        [-0.05154568978728919, -0.04938905827888704, -0.012443589077094063],
        [-0.07743557842505985, -0.049175423432360796, -0.0015529386253561022],
    ]
)
PHASE.setflags(write=False)

# Positive semidefinite tangential blocks, refitted at N=6,8,10 for
# the transversely averaged field. No normal-component correction.
APERTURE_PHASE = np.array(
    [
        [0.05754639091340581, 0.055734754692620986, 0.015120865567825237],
        [0.08341285880470155, 0.004699176082639769, -0.012713826149266484],
    ]
)
APERTURE_PHASE.setflags(write=False)
APERTURE_SLOPES = (0.55, 0.18)


def phase_blocks(weights=PHASE):
    """Form the three-sample mass additions that annihilate constants."""
    d = np.array([[1.0, -1, 0], [0, 1, -1], [0.5, 0, -0.5]])
    return np.einsum("ai,ij,ik->ajk", weights, d, d)


def aperture_groups(coordinates, width):
    """Limit the averaging span to 16 cells and preserve mirror symmetry."""
    # An odd patch count avoids putting a shared node on a central cut.
    count = (int(width) + 15) // 16
    count += 1 - count % 2
    # Assign ties symmetrically around the face midpoint.
    size = int(coordinates.max()) + 1
    left = np.minimum(coordinates, size - 1 - coordinates)
    group = (2 * left + 1) * count // (2 * size)
    return np.where(coordinates == left, group, count - 1 - group)


def aperture_modes(x, y, dimensions, weights, along_x, magnetic):
    """Mean and two linear moments on each transverse patch.

    Return the projection coefficients including the incident-cell shares.
    Weighted centering makes both slopes orthogonal to the mean. With one
    sample along an axis the corresponding slope is identically zero.
    """
    u = aperture_groups(x, dimensions[0])
    v = aperture_groups(y, dimensions[1])
    group = u * (v.max() + 1) + v
    area = np.bincount(group, weights=weights)
    mean = weights / np.sqrt(area[group])
    modes = [mean]
    for coord, parallel in ((x, along_x), (y, not along_x)):
        center = np.bincount(group, weights=weights * coord) / area
        delta = coord - center[group]
        variance = np.bincount(group, weights=weights * delta**2) / area
        factor = APERTURE_SLOPES[int(parallel == magnetic)]
        scale = np.sqrt(np.divide(factor, variance, out=np.zeros_like(area), where=variance > 0))
        modes.append(mean * delta * scale[group])
    return group, np.column_stack(modes)


# The translationally invariant load no longer applies at a crease. Use a
# local three-section termination there (unit fourth row), calibrated on
# an axial pulse through a two-cell cube. Blend in mass, before inversion.
PERIMETER = np.array(
    [
        [0.4695879148250745, 1.0100833204355673, 0.3650647347960962, 1.0228198072907635],
        [1.1903831446919741, 0.9985989072676238, 1.2110362134194077, 1.0061561655935973],
        [0.9292822902112144, 0.991317772296809, 0.923899051784496, 0.9710240271156391],
        [1.0, 1.0, 1.0, 1.0],
    ]
)
PERIMETER.setflags(write=False)
# A straight crease has a different load from a vertex or a face interior.
# Calibrated on the complex far field of an empty ten-cell cube.
EDGE = np.array(
    [
        [0.4594994521027285, 1.0021398715146255, 0.3654802265522577, 1.0048336683622492],
        [1.165607065197146, 0.9964157725078642, 1.1647953876466823, 0.9743868978167641],
        [0.9598739658122247, 1.0014443559775104, 0.9697243858010598, 1.0207794338209866],
        [1.0, 1.0, 1.0, 1.0],
    ]
)
EDGE.setflags(write=False)
# Direct coefficients of collinear differences, opposite-edge differences
# and tile circulations, respectively, on the straight part of a crease.
EDGE_TRANSVERSE = (-0.04121064090758279, 0.026199593939658105, 0.03259250040466816)
APERTURE = (0.0, 0.25, 0.75, 1.0)


def aperture(width):
    """Raised cosine from the perimeter tile to the fourth tile."""
    distance = np.minimum(np.arange(width), np.arange(width)[::-1])
    return np.asarray(APERTURE)[np.minimum(distance, len(APERTURE) - 1)]


def transverse_transform(edges, tiles, lo, hi, *, edge_matching=False, weights=TRANSVERSE):
    """Map shared E edges to Whitney inputs, with open stencils at box creases.

    Each complete tile gives two transverse differences and one circulation.
    Count pairs of consecutive collinear edges once, even along a box crease.
    Every difference annihilates a uniform Cartesian field.
    """
    from scipy.sparse import coo_matrix, eye

    windows = [aperture(n) for n in np.subtract(hi, lo)]
    along, across, loops = [], [], []
    tile_weights, along_weights = [], []
    interior = np.zeros(len(edges))
    crease = np.zeros(len(edges))
    tm, te, anisotropy = weights
    parallel, opposite, circulation = EDGE_TRANSVERSE
    for axis, side, i, j in tiles:
        a, b = [d for d in range(3) if d != axis]
        cell = [0, 0, 0]
        cell[axis], cell[a], cell[b] = side, i, j
        bottom, left = edges[a, *cell], edges[b, *cell]
        cell[b] += 1
        top = edges[a, *cell]
        cell[b], cell[a] = j, i + 1
        right = edges[b, *cell]
        u, v = windows[a][i - lo[a]], windows[b][j - lo[b]]
        weight = u * v
        border = u + v - 2 * weight if edge_matching else 0.0
        tile_weights.append((weight, border))
        indices = [bottom, top, right, left]
        interior[indices] += 0.5 * weight
        if edge_matching:
            crease[indices] += 0.5 * border
        across.extend(((bottom, top), (left, right)))
        loops.append((bottom, top, right, left))
    for (component, *cell), index in edges.items():
        cell[component] += 1
        other = edges.get((component, *cell))
        if other is not None:
            along.append((index, other))
            if edge_matching:
                # The collinear difference lives midway between E samples.
                main = (interior[index] + interior[other]) * 0.5
                rim = (crease[index] + crease[other]) * 0.5
                along_weights.append((tm + anisotropy) * main + parallel * rim)
            else:
                along_weights.append((tm + anisotropy) * min(interior[index], interior[other]))

    def gram(indices, signs, weights):
        row = np.repeat(np.arange(len(indices)), len(signs))
        col = np.asarray(indices, dtype=int).ravel()
        values = np.tile(signs, len(indices))
        d = coo_matrix((values, (row, col)), shape=(len(indices), len(edges))).tocsr()
        return d.T @ d.multiply(np.asarray(weights)[:, None])

    main, rim = np.asarray(tile_weights).T
    across_weights = (tm - anisotropy) * main + opposite * rim
    loop_weights = (te - tm) * main + circulation * rim
    return (
        eye(len(edges), format="csr")
        + gram(along, [1, -1], along_weights)
        + gram(across, [1, -1], np.repeat(across_weights, 2))
        + gram(loops, [1, -1, 1, -1], loop_weights)
    ).tocsr()


# FDTDGrid.calculate_dt() rounds the time step down to 27 decimal places.
DT_QUANTUM = 1e-27


def is_full_courant(dt, limit):
    """Allow the absolute rounding of dt, which dominates for submicron cells."""
    return bool(np.isclose(dt, limit, rtol=1e-12, atol=DT_QUANTUM))


def matching_candidates(
    requested, integrator, cubic, full_courant, medium, *, dx, widths, order
):
    """Return the eligible profiles in priority order, before clearance checks."""
    if requested == "none":
        return (WHITNEY,), "explicit selection"
    reason = None
    # Both Verlet schedules advance the shared Yee E columns and the
    # adjacent H samples on every fine tick. Local tiers split DG E only.
    if integrator not in ("verlet", "lts-verlet"):
        reason = "a Verlet subgrid"
    elif not cubic:
        reason = "cubic Yee cells"
    elif not full_courant:
        reason = "the full Courant step"
    elif getattr(medium, "poles", 0):
        reason = "a nondispersive exterior Yee medium"
    elif medium.se or medium.sm:
        if requested == "auto":
            from .material_matching import profiles

            candidates = profiles(medium, dx, widths, order)
            if candidates:
                return (*candidates, WHITNEY), (
                    f"conductive calibration er={medium.er:g}, sigma*dx={medium.se * dx:g} S"
                )
            return (WHITNEY,), "No validated conductive profile for this material and box"
        reason = "a lossless exterior Yee medium (se = sm = 0)"
    elif medium.er != 1 or medium.mr != 1:
        reason = "vacuum properties (er = mr = 1) in the exterior Yee layers"
    if reason:
        if requested != "auto":
            raise ValueError(f"DGTD interface_matching={requested!r} requires {reason}")
        return (WHITNEY,), f"Matching requires {reason}"
    if requested == "auto":
        return (WIDEBAND, COMPACT, WHITNEY), "full Courant with a vacuum exterior"
    return (PROFILES[requested],), "explicit selection"
