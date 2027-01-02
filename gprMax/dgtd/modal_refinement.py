"""Adaptive DG aperture solves on a fixed measurement band."""

import logging
from copy import deepcopy

import numpy as np
from scipy.constants import c, epsilon_0, mu_0
from scipy.optimize import linear_sum_assignment

from gprMax.eigenmode_config import EigenmodeTrackingConfig, midpoint_limits, subdivide_passband
from gprMax.eigenmode_ritz import UnresolvedSubspace
from gprMax.eigenmode_tracking import _persistent_groups, assign_individual_modes, write_anchor_diagnostics

logger = logging.getLogger(__name__)


def tracking_vectors(electric, magnetic):
    """Unit columns of spatially weighted (E, Z0 H), as in Yee tracking."""
    n = len(electric)
    values = np.hstack((electric.reshape(n, -1), np.sqrt(mu_0 / epsilon_0) * magnetic.reshape(n, -1)))
    norms = np.linalg.norm(values, axis=1)
    if not np.isfinite(norms).all() or np.any(norms <= np.finfo(float).tiny):
        raise ValueError("Invalid DGTD tracking fields")
    return (values / norms[:, None]).T


def _eigenvalues(frame):
    # The Yee operator's eigenvalues are the negative squared effective indices.
    return -(frame.beta * c / (2 * np.pi * frame.frequency)) ** 2


def spectral_groups(frame, gap):
    """Yield candidate groups and their relative spread in squared effective index."""
    roots = _eigenvalues(frame)
    for group in _persistent_groups(roots, gap):
        if len(group) < 2:
            continue
        ids = list(group)
        # Squaring removes the sign. Never combine opposite propagation branches.
        beta = frame.beta[ids]
        if np.any(abs(beta[:, None] - beta) > abs(beta[:, None] + beta)):
            continue
        values = roots[ids]
        spread = np.max(abs(values[:, None] - values)) / max(1.0, max(abs(values)))
        yield group, spread


def assign_profiles(score, config, previous, current, ids=None, available=None):
    """Use Yee assignment for isolated roots. Keep all columns for FEM algebra."""
    score = np.clip(score, 0.0, 1.0)
    if config is None:
        rows, cols = linear_sum_assignment(-score)
        return cols, score[rows, cols]
    if ids is None:
        ids = available = np.arange(len(score))
    old = _eigenvalues(previous)[ids]
    prediction = old.copy()
    if hasattr(previous, "eigenvalue_slope"):
        prediction += (current.frequency - previous.frequency) * previous.eigenvalue_slope[ids]
    cols, overlap = assign_individual_modes(
        score, old, _eigenvalues(current)[available], prediction, config
    )
    # Rejected rows retain zero confidence. Complete the native permutation
    # for diagnostics and unrequested candidates without claiming a match.
    missing = np.flatnonzero(cols < 0)
    if len(missing):
        unused = np.setdiff1d(np.arange(score.shape[1]), cols)
        _, order = linear_sum_assignment(-score[np.ix_(missing, unused)])
        cols[missing] = unused[order]
    return cols, overlap


def initial_frequencies(band, anchors, config):
    """Preserve measurement bins exactly when optional anchors differ by roundoff."""
    f = np.asarray(band.dft_frequencies)
    automatic = isinstance(anchors, str)
    low, high = band.significant_range or (band.fmin, band.fmax)
    if automatic:
        if anchors != "auto":
            raise ValueError("DGTD port anchors must be auto or positive frequencies")
        if config.midpoint_refinement:
            f = subdivide_passband(f, band.fmin, band.fmax)
        extra = [min(low, band.fmin), max(high, band.fmax)]
    else:
        extra = np.atleast_1d(np.asarray(anchors, dtype=float))
        if extra.ndim != 1 or not len(extra) or not np.isfinite(extra).all() or np.any(extra <= 0):
            raise ValueError("DGTD port anchors must be finite positive frequencies")
        # Measurement frequencies are always part of the DGTD source bank.
        if len(extra) > 1 and (min(extra.min(), f[0]) > low or max(extra.max(), f[-1]) < high):
            raise ValueError(
                f"Explicit DGTD anchors must cover the significant drive from {low:g} to {high:g} Hz"
            )
    for hz in np.unique(extra):
        if np.isclose(f, hz, rtol=8 * np.finfo(float).eps, atol=0).any():
            continue
        f = np.insert(f, np.searchsorted(f, hz), hz)
    return f


def pencil_error(left, mass, values, k2):
    """Full-space relative residual, with a finite reference at zero beta."""
    from gprMax.fdfd_eigenmode_solver.residuals import normalized_defect

    # Match the Yee residual in units of squared effective index. Both
    # pencil actions vanish at cutoff, but the transverse mass stays finite.
    return normalized_defect(left, mass * values, k2 * np.linalg.norm(mass, axis=0))


def reciprocal_inverse(gram, cutoff):
    """At beta=0 the forward and backward waves coincide. Exclude that row."""
    indices = np.ix_(~cutoff, ~cutoff)
    block = gram[indices]
    inverse = np.zeros_like(gram)
    if block.size:
        if np.linalg.cond(block) > 1e10:
            raise ValueError("Ill-conditioned reciprocal port basis. Refine the aperture or move the frequency")
        inverse[indices] = np.linalg.inv(block)
    return inverse


def interval_error(fem, low, high, modes):
    """Probe the midpoint and any interior minimum of the predicted |beta²|."""
    a, b = low.frequency, high.frequency
    if a == b:
        return float(max(low.residual[modes].max(), high.residual[modes].max()))
    points = {(a + b) / 2}
    for q, end in zip(low.beta[modes]**2, high.beta[modes]**2):
        d = end - q
        if d != 0:
            s = -np.real(q.conjugate() * d) / abs(d)**2
            if 0 < s < 1:
                points.add(np.sqrt((1 - s) * a**2 + s * b**2))
    try:
        return max(fem.ritz(low, high, modes, f, offset=None)[0] for f in points)
    except UnresolvedSubspace:
        return np.inf


class ModalBank:
    """Track each upper endpoint relative to its final lower neighbour.

    Only the unresolved upper endpoints need unmodified native eigensolutions.
    Successful midpoint tests assemble an operator without factoring it.
    """

    def __init__(self, fem, options, band, selection, count, align, checks=0):
        config = self.config = EigenmodeTrackingConfig.from_value(options.get("tracking_config"))
        anchors = options.get("anchors", "auto")
        automatic = isinstance(anchors, str)
        requested = self.requested = initial_frequencies(band, anchors, config)
        self.frames = {}
        self.verification = options.get("verification", "fast")
        self.mode_count = len(selection)
        self.inserted = []
        self.errors = []
        self.tested = []
        self.reasons = []
        self.verifications = checks * len(requested)
        self.native_count = 0
        number = options.get("port", "?")
        if self.verifications > config.max_solves:
            raise ValueError(f"Full port {number} verification exceeds tracking_config.max_solves")

        def solve(hz):
            self.native_count += 1
            return fem.solve(
                hz, count, config.residual_tolerance, mode_solver=options.get("mode_solver", "cpu")
            )

        def interval(lower, native, depth):
            # Assignment, phase alignment and normalization mutate the frame.
            upper = align(deepcopy(native), lower)
            hi = upper.frequency
            if lower is not None:
                lo = lower.frequency
                mid = (lo + hi) / 2
                lost = np.any(upper.overlap[selection] < config.tracking_overlap)
                tested = np.full(len(selection), not lost, dtype=bool)
                error = np.nan
                if not lost and tested.any():
                    error = fem.midpoint_residual(lower, upper, selection[tested])
                    if np.isnan(error):
                        raise ValueError(f"Invalid midpoint fields at port {number}, {mid:g} Hz")
                limit = midpoint_limits([lo, hi], config.midpoint_tolerance, band.fmin, band.fmax)[0]
                if lost or error > limit:
                    room = len(self.inserted) + self.verifications + 1 + checks <= config.max_solves
                    wide = (hi - lo) / max(mid, 1.0) > config.min_relative_step
                    if (lost or config.midpoint_refinement) and depth < config.max_depth and wide and room:
                        self.inserted.append(mid)
                        self.reasons.append("overlap" if lost else "residual")
                        self.verifications += checks
                        left = interval(lower, solve(mid), depth + 1)
                        return interval(left, native, depth + 1)
                    detail = "lost overlap" if lost else f"midpoint Maxwell residual {error:g} exceeds {limit:g}"
                    modes = tuple(int(m + 1) for m in selection)
                    message = f"DGTD port {number} modes {modes} {detail} between {lo:g} and {hi:g} Hz"
                    if not room:
                        message += " (tracking_config.max_solves exhausted)"
                    if lost or np.isinf(error) or (config.midpoint_refinement and not automatic):
                        raise ValueError(message)
                    logger.warning(message)
                upper.eigenvalue_slope = (_eigenvalues(upper) - _eigenvalues(lower)) / (hi - lo)
                self.errors.append(error)
                self.tested.append(tested)
            # Native operator actions only serve the just-completed rotation.
            # Do not retain them for every frequency in a wide measurement band.
            if hasattr(upper, "actions"):
                upper.actions = None
            self.frames[hi] = upper
            return upper

        previous = None
        for hz in requested:
            previous = interval(previous, solve(hz), 0)
        self.frequencies = np.array(list(self.frames))
        self.drive_checked = False
        self.constant = not automatic and np.size(anchors) == 1
        # A singleton is an intentional constant launch profile as on Yee.
        # Native measurement and output bases still use every requested bin.
        if self.constant:
            index = np.argmin(abs(self.frequencies - np.ravel(anchors)[0]))
            self.launch_frequencies = self.frequencies[index:index + 1]
        else:
            self.launch_frequencies = self.frequencies
        self.limits = midpoint_limits(
            self.frequencies, config.midpoint_tolerance, band.fmin, band.fmax
        )

    def launch(self, fem, samples, dt, drives, offset=0.):
        """Use the same projected pencil at each actual excitation FFT bin."""
        from .modal_drives import drive_bins

        if self.constant:
            self.drive_frequencies = self.launch_frequencies
        else:
            bins = drive_bins(samples, dt)
            lo, hi = self.frequencies[[0, -1]]
            self.drive_frequencies = np.unique(np.r_[lo, bins[(lo < bins) & (bins < hi)], hi])
        modes = [d.mode - 1 for d in drives]
        for hz in self.drive_frequencies:
            if hz in self.frames:
                yield self.frames[hz], None
                continue
            i = np.searchsorted(self.frequencies, hz)
            low, high = (self.frames[f] for f in self.frequencies[i-1:i+1])
            _, profiles = fem.ritz(low, high, modes, hz, offset)
            yield None, profiles

    def check_drives(self, drives, band):
        self.drive_checked = bool(drives)
        for drive in drives:
            if self.constant and not self.frames[self.launch_frequencies[0]].propagating[drive.mode - 1]:
                raise ValueError(f"Driven DGTD mode {drive.mode} carries no power at its single anchor")
            if not any(self.frames[f].propagating[drive.mode - 1] for f in band.dft_frequencies):
                raise ValueError(f"Driven DGTD mode {drive.mode} carries no forward power in the band")

    def write(self, group):
        tracking = group.create_group("mode_tracking")
        tracking.attrs.update(
            Tracking="auto",
            DriveSpectrumChecked=self.drive_checked,
            ConstantLaunchProfile=self.constant,
            ClusterGap=self.config.cluster_gap,
            Verification=self.verification,
            ReferenceAnchorIndex=0,
            TrackingOverlapThreshold=self.config.tracking_overlap,
            NativeSolveCount=self.native_count,
            VerificationSolveCount=self.verifications,
        )
        write_anchor_diagnostics(
            tracking, self.config, self.requested, self.inserted, self.frequencies,
            np.asarray(self.errors), self.limits,
        )
        tracking["launch_frequencies"] = self.launch_frequencies
        tracking["insertion_reasons"] = np.asarray(self.reasons, dtype="S8")
        tracking["midpoint_tested"] = np.asarray(self.tested, dtype=bool).reshape(
            len(self.errors), self.mode_count
        )
