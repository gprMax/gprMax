"""Scalar Maxwell line modes for a guide invariant along the omitted axis."""

from dataclasses import dataclass

import numpy as np
from scipy import linalg, sparse
from scipy.constants import c

from gprMax.eigenmode_ritz import orientation, project
from gprMax.eigenmode_tracking import field_products
from gprMax.impedance_surfaces import SurfaceImpedanceModel

from .modal_refinement import assign_profiles, tracking_vectors
from .reference import Simplex
from .traces2d import line_derivative, line_rule


@dataclass
class LineModeFrame:
    """Fields at FEM nodes per edge, oriented along w (scalar) and w cross n."""

    frequency: float
    beta: np.ndarray
    electric: np.ndarray
    magnetic: np.ndarray
    residual: np.ndarray
    impedance: np.ndarray
    power_valid: np.ndarray
    overlap: np.ndarray
    symmetry: str
    mesh_symmetry: str
    mirror_parity: np.ndarray
    propagating: np.ndarray
    normal: np.ndarray
    tm: bool

    def physical_fields(self):
        """Complete line profiles before the common global-axis orientation."""
        if self.tm:
            return self.electric[..., None], np.stack((self.magnetic, self.normal), axis=-1)
        return np.stack((self.electric, -self.normal), axis=-1), self.magnetic[..., None]

    def propagation(self, distance):
        return np.diag(np.exp(-1j * self.beta * distance))


def _rim_condition(law):
    if isinstance(law, SurfaceImpedanceModel) and not law.allow_active:
        if law.is_pmc:
            return "pmc"
        if not law.order and law.D == 0:
            return "pec"
    elif law not in ("pec", "pmc"):
        raise ValueError("Line mode rims need PEC, PMC or passive scalar impedance")
    return law


def rim_keys(walls):
    """Compare constitutive laws without comparing state-space arrays elementwise."""
    return tuple(getattr(w, "model_hash", w) for w in map(_rim_condition, walls))


class LineApertureFEM:
    """Continuous P1–P4 FEM with isoparametric line geometry of independent order Q.

    Edges have shape (n, Q+1) and contain the actual coordinates in metres,
    ordered along the transverse axis. Materials are (epsilon, mu) in SI,
    supplied directly or by frequency. Either array may be isotropic per edge
    or diagonal in the (normal, transverse, invariant) frame. The lower and upper rims
    accept PEC, PMC or a passive scalar surface impedance.
    """

    def __init__(
        self, edges, materials, mode, element_order, *, walls=("pec", "pec"), symmetry="auto"
    ):
        self.edges = x = np.asarray(edges, float)
        if x.ndim != 2 or len(x) == 0 or not np.isfinite(x).all() or not 2 <= x.shape[1] <= 4:
            raise ValueError("The line aperture needs finite, nonempty Q1–Q3 edges")
        if isinstance(element_order, bool) or element_order not in (1, 2, 3, 4):
            raise ValueError("Line FEM order must be an integer from 1 through 4")
        if symmetry not in ("C1", "Cs", "auto", None):
            raise ValueError("2D line aperture symmetry must be 'C1', 'Cs', 'auto' or None")
        if len(walls) != 2:
            raise ValueError("A line mode requires two rim conditions")
        self.materials, self.walls, self.symmetry = (
            materials,
            tuple(map(_rim_condition, walls)),
            symmetry,
        )
        self.tm = mode.polarisation == "TM"
        self.order = p = int(element_order)
        self.geometry_order = q = x.shape[1] - 1
        self.ref, self.geometry = Simplex(p, 1), Simplex(q, 1)
        self.nodes = np.arange(len(x))[:, None] * p + np.arange(p + 1)
        self.length = x[-1, -1] - x[0, 0]
        if not np.allclose(x[1:, 0], x[:-1, -1], rtol=0, atol=1e-10 * self.length):
            raise ValueError("Line FEM edges must be contiguous")
        basis, derivative, mapping, jac, weights = line_rule(p, q)
        metric = (x - x[:, :1]) @ jac.T
        if np.any(metric <= 0):
            raise ValueError("Line aperture geometry must have a positive Jacobian")
        self.mass = basis.T @ ((metric * weights)[..., None] * basis)
        self.stiffness = derivative.T @ ((weights / metric)[..., None] * derivative)
        self.positions = x @ mapping.T
        self.basis, self.weights = basis, metric * weights
        self.ndof = p * len(x) + 1
        constrained = "pec" if self.tm else "pmc"
        self.free = np.arange(
            int(self.walls[0] == constrained), self.ndof - int(self.walls[1] == constrained)
        )
        self.mirror = self.interpolation(x[-1, -1] + x[0, 0] - self.positions)

    def interpolation(self, positions, owners=None):
        """Invert each mapped line to interpolate fields at physical coordinates.

        Explicit owners preserve the two one-sided limits of discontinuous
        tangential fields at material interfaces.
        """
        x = np.asarray(positions)
        if owners is None:
            owners = np.minimum(np.searchsorted(self.edges[:, -1], x), len(self.edges) - 1)
        points = self.edges[owners]
        xi = (x - points[..., 0]) / (points[..., -1] - points[..., 0])
        nodes = points - points[..., :1]
        for _ in range(20):
            bary = np.stack([1 - xi, xi], axis=-1)
            error = (nodes * self.geometry.basis(bary)).sum(-1) - (x - points[..., 0])
            if np.max(abs(error)) < 1e-12 * self.length:
                break
            derivative = line_derivative(self.geometry, bary)
            xi -= error / (nodes * derivative).sum(-1)
        else:
            raise ValueError("Failed to invert the line aperture geometry")
        if np.any((xi < -1e-8) | (xi > 1 + 1e-8)):
            raise ValueError("A line interpolation point lies outside its aperture edge")
        return owners, self.ref.basis(bary)

    def _coefficients(self, frequency):
        tensors = self.materials(frequency) if callable(self.materials) else self.materials

        def tensor(values):
            values = np.asarray(values, complex)
            if values.ndim == 1:
                values = values[:, None]
            return np.broadcast_to(values, (len(self.edges), 3))

        eps, mu = map(tensor, tensors)
        main, dual = (eps, mu) if self.tm else (mu, eps)
        return np.column_stack((main[:, 2], 1 / dual[:, 0], 1 / dual[:, 1]))

    def _symmetries(self, coefficients):
        if self.symmetry in ("C1", None):
            return ("C1", "C1") if self.symmetry else ("none", "none")
        # Test physical material intervals independently of how they are meshed.
        x = np.r_[self.edges[:, 0], self.edges[-1, -1]]
        reflected = x[0] + x[-1] - x
        cuts = np.unique(np.r_[x, reflected])
        mid = (cuts[:-1] + cuts[1:]) / 2
        law = coefficients[np.searchsorted(x[1:], mid[np.diff(cuts) > 1e-10 * self.length])]
        lo, hi = rim_keys(self.walls)
        symmetric = lo == hi and np.allclose(law, law[::-1], atol=0, rtol=1e-10)
        if not symmetric:
            if self.symmetry == "Cs":
                raise ValueError("Required Cs mirror is absent from the aperture materials or rims")
            return "C1", "C1"
        mirrored = x[0] + x[-1] - self.edges[::-1, ::-1]
        discrete = np.allclose(self.edges, mirrored, rtol=0, atol=1e-10 * self.length)
        return "Cs", "Cs" if discrete else "C1"

    def _gpu_shift(self, omega, coefficients, loads):
        """Locate the rightmost beta² branches scaled by the aperture width squared."""
        from .port_modes import DIRECT_LIMIT

        density, normal, transverse = coefficients.T
        bulk = (omega * self.length) ** 2 * density / transverse
        target = bulk.real.max()
        loss = bulk.imag
        # Small direct solves retain all roots, whatever the shift.
        if loads and len(self.free) > DIRECT_LIMIT:
            # A reactive rim can bind a mode far above the bulk spectrum.
            # Bound its real Rayleigh quotient on each half of the line:
            # |u(end)|² <= 2 ||u||² / L + 2 ||u|| ||u'||. Complete the
            # square against the negative transverse stiffness.
            rim = max(0, max(load.real for load in loads.values()))
            if rim > 0 and normal.real.min() > 0 and transverse.real.min() > 0:
                bound = 2 * rim / self.length + rim**2 / normal.real.min()
                target = self.length**2 * (
                    omega**2 * (density.real / transverse.real).max()
                    + bound / transverse.real.min()
                )
            # A bound mode decays as exp(-load*x/normal) into a homogeneous
            # half-space. Include its estimated loss in the search interval.
            surface = [
                bulk[i] + (self.length * load) ** 2 / (normal[i] * transverse[i])
                for i, load in loads.items()
                if (load / normal[i]).real > 0
            ]
            loss = np.r_[bulk, surface].imag
        center = 1.03 * target + 0.01 + 0.5j * (loss.min() + loss.max())
        return center, 0.5 * np.ptp(loss)

    def _pencil(self, frequency, mode_solver):
        omega = 2 * np.pi * frequency
        coefficients = self._coefficients(frequency)
        group, mesh_group = self._symmetries(coefficients)
        density, normal, transverse = coefficients.T

        def assemble(local):
            if mode_solver in ("cuda", "metal"):
                rows = np.broadcast_to(self.nodes[:, :, None], local.shape).ravel()
                columns = np.broadcast_to(self.nodes[:, None, :], local.shape).ravel()
                matrix = sparse.csr_matrix(
                    (local.ravel(), (rows, columns)), shape=(self.ndof, self.ndof)
                )
                return matrix[self.free][:, self.free]
            matrix = np.zeros((self.ndof, self.ndof), complex)
            np.add.at(matrix, (self.nodes[:, :, None], self.nodes[:, None, :]), local)
            return matrix[np.ix_(self.free, self.free)]

        a = assemble(
            (omega**2 * density)[:, None, None] * self.mass - normal[:, None, None] * self.stiffness
        )
        b = assemble(transverse[:, None, None] * self.mass)
        # For exp(+i omega t), the outward Robin flux is -i omega E/Z
        # (TM) or -i omega Z H (TE). Each line endpoint has unit measure.
        loads = {}
        for index, wall in zip((0, -1), self.walls):
            if isinstance(wall, SurfaceImpedanceModel):
                wall.require_fit_frequency(frequency, purpose="DGTD line port")
                z = complex(wall.impedance(frequency))
                if not np.isfinite(z) or (self.tm and z == 0):
                    raise ValueError("Singular impedance at a DGTD line port rim")
                load = -1j * omega * (1 / z if self.tm else z)
                a[index, index] += load
                loads[index] = load
        return a, b, coefficients, loads, group, mesh_group

    def longitudinal(self, scalar, frequency):
        """Normal field from the mapped line derivative, before face orientation."""
        dx = (self.edges - self.edges[:, :1]) @ line_derivative(self.geometry, self.ref.nodes).T
        grad = (scalar @ line_derivative(self.ref, self.ref.nodes).T) / dx
        inverse = self._coefficients(frequency)[:, 1]
        return 1j * grad * inverse[None, :, None] / (2 * np.pi * frequency)

    def midpoint_residual(self, low, high, modes):
        from .modal_refinement import interval_error

        return interval_error(self, low, high, modes)

    def ritz(self, low, high, modes, frequency, offset=0.0):
        """The continuous scalar field spans each line mode on both sides of cutoff."""
        from .modal_refinement import pencil_error

        def column(frame, i):
            u = np.empty(self.ndof, complex)
            u[self.nodes] = (frame.electric if self.tm else frame.magnetic)[i]
            return u[self.free, None]

        a, b, coefficients, *_ = self._pencil(frequency, "cpu")
        omega = 2 * np.pi * frequency
        t = (frequency - low.frequency) / (high.frequency - low.frequency)
        s = t * (frequency + low.frequency) / (high.frequency + low.frequency)
        worst, profiles = 0., {}
        for i in modes:
            left, right = column(low, i), column(high, i)
            predicted = (1 - s) * low.beta[i]**2 + s * high.beta[i]**2
            values, u = project(a, b, left, right, np.array([predicted]))
            residual = pencil_error(a @ u, b @ u, values, (omega / c)**2)
            worst = max(worst, residual[0])
            if offset is None:
                continue
            # A real pencil may have complex snapshot phases.
            if not a.imag.any() and not b.imag.any() and np.all(coefficients.real > 0):
                values = values.real
            beta = np.sqrt(complex(values[0]))
            if beta.imag > 0:
                beta = -beta
            dofs = np.zeros(self.ndof, complex)
            dofs[self.free] = (u @ orientation(u, left, right, t))[:, 0]
            scalar = dofs[self.nodes]
            companion = scalar * (beta / omega * coefficients[:, 2])[:, None]
            e, h = (scalar, -companion) if self.tm else (companion, scalar)
            flux = (-1 if self.tm else 1) * np.vdot(h, self.mass @ e[..., None])
            if abs(values[0]) > 64 * np.finfo(float).eps * (omega / c)**2:
                scale = flux.real if flux.real > 1e-7 * abs(flux) else abs(flux)
                gain = np.sqrt(2 / scale)
                profiles[i] = (e * gain, h * gain)
            else:
                profiles[i] = (np.zeros_like(e), np.zeros_like(h))
        return worst, profiles

    def solve(self, frequency, count, residual_tolerance=1e-7, *, mode_solver="cpu"):
        """Solve for beta at a fixed frequency, with exp(+i omega t - i beta n)."""
        if mode_solver not in ("cpu", "cuda", "metal"):
            raise ValueError("mode_solver must be 'cpu', 'cuda' or 'metal'")
        if count < 1 or count > len(self.free):
            raise ValueError("Refine the line aperture for the requested mode count")
        if not np.isfinite(frequency) or frequency <= 0:
            raise ValueError("The line FEM frequency must be finite and positive")
        omega = 2 * np.pi * frequency
        a, b, coefficients, loads, group, mesh_group = self._pencil(frequency, mode_solver)
        transverse = coefficients[:, 2]
        if mode_solver in ("cuda", "metal"):
            from .port_modes import port_solver

            center, half_loss = self._gpu_shift(omega, coefficients, loads)
            values, vectors = port_solver(mode_solver)(
                a * self.length**2, b, len(self.free), center,
                count, residual_tolerance, half_loss,
            )
            values /= self.length**2
            # On a real symmetric pencil the complex shift leaves roundoff
            # in beta^2. Its sign must never reverse a forward travelling wave.
            if not a.data.imag.any() and not b.data.imag.any() and np.all(coefficients.real > 0):
                values = values.real
        elif not a.imag.any() and not b.imag.any() and np.all(coefficients.real > 0):
            values, vectors = linalg.eigh(
                a.real, b.real, subset_by_index=(len(b) - count, len(b) - 1)
            )
        else:
            values, vectors = linalg.eig(a, b)
        order = np.argsort(values.real)[::-1][:count]
        values, vectors = values[order], vectors[:, order]
        beta = np.sqrt(values.astype(complex))
        beta[beta.imag > 0] *= -1
        from .modal_refinement import pencil_error

        residual = pencil_error(a @ vectors, b @ vectors, values, (omega / c)**2)
        beta[abs(values) <= 64 * np.finfo(float).eps * (omega / c)**2] = 0.
        if not np.isfinite(residual).all() or np.max(residual) > residual_tolerance:
            raise ValueError(
                "Line aperture FEM residual exceeds tolerance. Check cutoff and mesh quality"
            )
        dofs = np.zeros((count, self.ndof), complex)
        dofs[:, self.free] = vectors.T
        # Anchor polarity at the lower end. Picking the largest antinode
        # would flip signs across differently meshed copies of the same guide.
        reference = np.argmax(abs(dofs) >= 1e-8 * abs(dofs).max(axis=1, keepdims=True), axis=1)
        phase = dofs[np.arange(count), reference]
        dofs *= (phase.conj() / abs(phase))[:, None]
        scalar = dofs[:, self.nodes]
        parity = np.zeros(count, int)
        if group == "Cs":
            owners, weights = self.mirror
            reflected = (scalar[:, owners] * weights).sum(-1)
            dot = np.sum((scalar @ self.basis.T).conj() * reflected * self.weights, axis=(1, 2))
            # Magnetic fields are axial vectors. Reflection reverses Hw.
            parity = np.sign(dot.real).astype(int) * (1 if self.tm else -1)
        companion = (beta[:, None] / omega * transverse)[:, :, None] * scalar
        e, h = (scalar, -companion) if self.tm else (companion, scalar)
        sign = -1 if self.tm else 1
        flux = sign * np.sum(e * (self.mass @ h.conj()[..., None])[..., 0], axis=(1, 2))
        propagating = flux.real > 1e-7 * abs(flux)
        norm = np.sqrt(0.5 * np.where(propagating, flux.real, abs(flux)))
        norm[beta == 0] = np.linalg.norm(scalar[beta == 0], axis=(1, 2))
        if np.any(norm <= 0) or not np.isfinite(norm).all():
            raise ValueError("Singular modal flux near cutoff. Move the frequency")
        e, h = e / norm[:, None, None], h / norm[:, None, None]
        power = sign * np.einsum("meq,eqr,ner->mn", e, self.mass, h.conj())
        diagonal = np.diag(power)
        orthogonal = np.max(abs(power - np.diag(diagonal)), axis=1) < 1e-6 * abs(diagonal)
        valid = propagating & orthogonal & (abs(diagonal.imag) < 1e-6 * abs(diagonal))
        impedance = np.divide(
            np.einsum("meq,eqr,mer->m", e.conj(), self.mass, e), diagonal.conj(),
            out=np.full(count, np.nan, complex), where=beta != 0,
        )
        return LineModeFrame(
            frequency,
            beta,
            e,
            h,
            residual,
            impedance,
            valid,
            np.ones(count),
            group,
            mesh_group,
            parity,
            propagating,
            self.longitudinal(e if self.tm else h, frequency),
            self.tm,
        )

    def _tracking_vectors(self, frame):
        e, h = frame.physical_fields()
        weight = np.linalg.cholesky(self.mass).swapaxes(-1, -2)
        return tracking_vectors(weight @ e, weight @ h)

    def track(self, previous, current, *, mode_solver="cpu", config=None):
        """Associate line modes by full field overlap and align their complex phase."""
        dot = field_products(self._tracking_vectors(previous), self._tracking_vectors(current), mode_solver)
        overlap = abs(dot) ** 2
        if previous.symmetry == current.symmetry == "Cs":
            overlap[previous.mirror_parity[:, None] != current.mirror_parity] = 0
        order, score = assign_profiles(overlap, config, previous, current)
        rows = np.arange(len(order))
        phase = np.exp(-1j * np.angle(dot[rows, order]))
        for name in (
            "beta",
            "electric",
            "magnetic",
            "normal",
            "residual",
            "impedance",
            "power_valid",
            "propagating",
            "mirror_parity",
        ):
            setattr(current, name, getattr(current, name)[order])
        current.electric *= phase[:, None, None]
        current.magnetic *= phase[:, None, None]
        current.normal *= phase[:, None, None]
        current.overlap = score
        return current
