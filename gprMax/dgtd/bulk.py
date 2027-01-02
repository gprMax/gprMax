"""Diagonal constitutive mass and electric polarization at DG volume nodes."""

from copy import copy
from functools import partial

import numpy as np

from gprMax.dispersion import complex_relative_permeability, complex_relative_permittivity

from .geometry import geometry_basis


def _element_lengths(op):
    """Bound the physical length of a unit interval along any simplex edge direction."""
    corners = op.xyz.shape[1]
    pairs = [(i, j) for i in range(corners) for j in range(i)]
    lengths = np.maximum.reduce(
        [np.linalg.norm(op.xyz[:, i] - op.xyz[:, j], axis=1) for i, j in pairs]
    )
    if corners == 3:
        if op.geometry_order == 1:
            return lengths
        from .operator2d import ReferenceTri

        basis = ReferenceTri(op.geometry_order)
        ids = np.arange(op.k)
    else:
        if getattr(op, "curved", None) is None:
            return lengths
        basis = geometry_basis(op.geometry_order)
        ids = op.curved.ids

    # D_(i-j) X has Bernstein coefficients q*(C[a+e_i] - C[a+e_j]).
    # Their convex hull bounds the stretch throughout the tetrahedron,
    # including faces where a cubic map can bow between straight edges.
    # Removing one copy of i preserves the reference multi-index order.
    q = op.geometry_order
    indices = [np.flatnonzero(powers) for powers in basis.powers.T]
    for first in range(0, len(ids), 1024):
        cells = ids[first : first + 1024]
        control = basis.coeff @ (op.geometry_nodes[cells] - op.xyz[cells, :1])
        bound = lengths[cells]
        for i, j in pairs:
            delta = control[:, indices[i]] - control[:, indices[j]]
            bound = np.maximum(bound, q * np.linalg.norm(delta, axis=2).max(axis=1))
        lengths[cells] = bound
    return lengths


def axis_ids(ids):
    if (
        not isinstance(ids, (tuple, list))
        or len(ids) != 3
        or not all(isinstance(i, str) and i for i in ids)
    ):
        raise ValueError("DGTD material_ids requires three material names in x, y, z order")
    return "Anisotropic+" + "+".join(f"{len(i)}:{i}" for i in ids)


def mapped_materials(spec):
    return {
        name: ids if isinstance(ids, str) else axis_ids(ids) for name, ids in spec.materials.items()
    }


def register_axes(spec, materials):
    """Create the same directional material record used by Yee geometry objects."""
    from types import SimpleNamespace

    from gprMax.materials import create_directional_material

    combinations = [
        p["material_ids"]
        for _, p in (spec.solid_cad or {}).get("solids", ())
        if "material_ids" in p
    ]
    for placement in (spec.solid_cad or {}).get("step", {}).get("placements", ()):
        combinations.extend(p["material_ids"] for p in placement["records"] if "material_ids" in p)
    combinations.extend(ids for ids in spec.materials.values() if not isinstance(ids, str))
    grid = SimpleNamespace(materials=materials)
    table = {m.ID: m for m in materials}
    for ids in combinations:
        axis_ids(ids)
        if any(i not in table for i in ids):
            raise ValueError(f"Unknown directional material in {ids}")
        create_directional_material(grid, [table[i] for i in ids])


def pole_matrices(material):
    """Rows (P_E,P_P,P_U,U_E,U_P,U_U), with P normalized by epsilon_inf."""
    rows = []
    for pole in range(getattr(material, "poles", 0)):
        if "debye" in material.type:
            rate = 1 / material.tau[pole]
            rows.append((rate * material.deltaer[pole] / material.er, -rate, 0, 0, 0, 0))
        elif "lorentz" in material.type:
            w = 2 * np.pi * material.tau[pole]
            rows.append(
                (0, 0, w, w * material.deltaer[pole] / material.er, -w, -2 * material.alpha[pole])
            )
        elif "drude" in material.type:
            w = 2 * np.pi * material.tau[pole]
            rows.append((0, 0, w, w / material.er, 0, -material.alpha[pole]))
        else:
            raise ValueError(f"Unsupported DGTD susceptibility for material {material.ID!r}")
    coefficients = np.asarray(rows, dtype=float).reshape(-1, 6)
    if not np.isfinite(coefficients).all():
        raise ValueError(f"Nonfinite DGTD dispersion coefficients for material {material.ID!r}")
    return coefficients


def _midpoint_coefficients(ratio, correction, gamma, poles, dt):
    """Eliminate each local pole pair at the field midpoint.

    For y' = b E + A y, the mean rate over the step is
    (I - dt A/2)^-1 (b E_mid + A y_old). The first row contributes to
    the polarization current in Ampère's law, including every pole on this axis.
    """
    equations = poles.reshape(-1, 2, 3)
    maps = np.linalg.solve(np.eye(2) - 0.5 * dt * equations[:, :, 1:], equations)
    denominator = 1 + 0.5 * dt * (gamma + maps[:, 0, 0].sum())
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError("Invalid DGTD midpoint material response")
    return np.r_[ratio, correction, 1 / denominator, maps.ravel()]


def _bind_midpoint(backend, poles, indices, coeff, state, rhs, aux):
    from .backends import OpenMP

    args = (poles, indices, backend.buffer(coeff), state, rhs, aux)
    if not isinstance(backend, OpenMP):
        return backend.ab_kernel("bulk_verlet", indices.size, "iPPPPPd", *args)
    from gprMax.cython.dgtd_bulk import bulk_verlet

    return partial(bulk_verlet, backend.threads, *args)


def yee_material_blocks(start, stop, gamma, poles):
    """Group lossy rows once, including independent oscillator sets on layered cuts."""
    if hasattr(poles, "blocks"):
        yield from poles.blocks(start, gamma)
        return
    if np.ndim(gamma) == 0:
        if gamma or len(poles):
            yield np.arange(start, stop, dtype=np.int32), gamma, poles
        return
    if len(poles):
        raise ValueError("Layered DGTD coupling requires nondispersive exterior media")
    for value in np.unique(gamma):
        if value:
            rows = start + np.flatnonzero(gamma == value)
            yield rows.astype(np.int32), value, poles


def bind_yee_material(backend, evaluate, field, rhs, gamma, step, *, poles=None, impulse=False):
    """Bind a fine Yee shear and return its persistent polarization history.

    Ampere supplies a rate including the DG current. Faraday supplies a
    time-integrated kick and supports Ohmic loss only. Electric poles use
    the same normalized P and U variables as the DG volume.
    """
    if poles is None:
        poles = np.empty((0, 6))
    if not np.any(gamma) and not len(poles):
        return evaluate, None
    if impulse and len(poles):
        raise ValueError("Electric polarization requires an Ampere rate")
    blocks = list(yee_material_blocks(0, field.size, gamma, poles))
    size = sum(2 * len(law) * len(rows) for rows, _, law in blocks)
    if size > np.iinfo(np.int32).max:
        raise ValueError("DGTD interface polarization history exceeds the kernel index range")
    aux = backend.zeros(max(1, size))
    solves = []
    offset = 0
    for rows, rate, law in blocks:
        correction = -rate * (step if impulse else 1.0)
        coeff = _midpoint_coefficients(1.0, correction, rate, law, step)
        end = offset + 2 * len(law) * len(rows)
        history = aux[offset:end] if offset and len(law) else aux
        solves.append(
            _bind_midpoint(backend, len(law), backend.buffer(rows), coeff, field, rhs, history)
        )
        offset = end

    if len(solves) > 1:

        def layered_update():
            evaluate()
            for action in solves:
                action(step)

        return layered_update, aux if size else None

    (solve,) = solves

    def update():
        evaluate()
        solve(step)

    return update, aux if size else None


class BulkMedia:
    """The face solver uses a positive scalar impedance penalty. The volume
    update applies the exact diagonal mass inverse to the curl and face lift.
    """

    def __init__(self, mesh, spec, materials, eps0, mu0):
        self.eps0, self.mu0 = eps0, mu0
        self.groups = np.asarray(mesh["tet_group"])
        mapping = mapped_materials(spec)
        unknown = mapping.keys() - set(mesh["tet_names"])
        if unknown:
            raise ValueError(f"Unknown DGTD volume names: {sorted(unknown)}")
        by_id = {m.ID: m for m in materials}
        self.materials_by_id = by_id
        self.materials = []
        self.axes = []
        inverse_mass = []
        rows, rates, special, self.blocks = [], [], [], []
        self.verlet_blocks = []
        for group, name in enumerate(mesh["tet_names"]):
            mat = by_id.get(mapping.get(name, name))
            if mat is None:
                raise ValueError(f"Unknown DGTD material for volume {name!r}")
            axes = tuple(mat.directional_materials or (mat,) * 3)
            self.materials.append(mat)
            self.axes.append(axes)
            er, mr, se, sm = np.array([(m.er, m.mr, m.se, m.sm) for m in axes], dtype=float).T
            if (
                any(m.is_pec or m.is_pmc for m in axes)
                or not np.isfinite([er, mr, se, sm]).all()
                or min(*er, *mr) <= 0
                or min(*se, *sm) < 0
            ):
                raise ValueError(
                    f"Invalid medium in {name!r}. Apply PEC, PMC and SIBC to physical surfaces"
                )
            ie, im = 1 / (eps0 * er), 1 / (mu0 * mr)
            inverse_mass.append(np.r_[ie, im])
            gamma = np.r_[se * ie, sm * im]
            # Fastest wave speed gives a conservative geometric CFL bound.
            rows.append(
                (ie.max(), im.max(), gamma[:3].max(), gamma[3:].max(), np.sqrt(ie.max() / im.max()))
            )
            ratios = np.r_[ie / ie.max(), im / im.max()]
            correction = np.repeat(rows[-1][2:4], 3) * ratios - gamma
            rate = 0.0
            active = False
            for c in range(6):
                poles = pole_matrices(axes[c]) if c < 3 else np.empty((0, 6))
                directional = ratios[c] != 1 or correction[c] != 0 or len(poles) > 0
                if directional or gamma[c]:
                    self.verlet_blocks.append((group, c, ratios[c], correction[c], gamma[c], poles))
                if not directional:
                    continue
                active = True
                self.blocks.append((group, c, float(ratios[c]), float(correction[c]), poles))
                if len(poles):
                    # Infinity norm of the local E,P,U generator bounds the pole spectrum.
                    rate = max(
                        rate, np.abs(poles[:, :3]).sum(), abs(poles[:, 3:]).sum(axis=1).max()
                    )
            rates.append(rate)
            special.append(active)
        self.inverse_by_group = np.asarray(inverse_mass)
        self.medium = np.asarray(rows)[self.groups]
        self.rate = np.asarray(rates)[self.groups]
        self.special = np.asarray(special)[self.groups]
        # Names may alias the same constitutive law. Include every axis and ADE pole.
        laws = {}
        ids = []
        for axes in self.axes:
            key = tuple((m.er, m.mr, m.se, m.sm, tuple(pole_matrices(m).ravel())) for m in axes)
            ids.append(laws.setdefault(key, len(laws)))
        self.law_ids = np.asarray(ids)[self.groups]

    def frequency_tensors(self, elements, frequency):
        """Absolute diagonal (epsilon,mu) with exp(+i omega t) convention."""
        f = np.array([frequency], dtype=float)
        groups, inverse = np.unique(self.groups[elements], return_inverse=True)
        tensors = []
        for group in groups:
            axes = self.axes[group]
            tensors.append(
                [
                    [self.eps0 * complex_relative_permittivity(m, f)[0] for m in axes],
                    [self.mu0 * complex_relative_permeability(m, f)[0] for m in axes],
                ]
            )
        values = np.asarray(tensors)[inverse.ravel()].reshape((*np.shape(elements), 2, 3))
        return values[..., 0, :], values[..., 1, :]

    def inverse_mass(self, elements):
        return self.inverse_by_group[self.groups[elements]]

    def _inverse_wavelength(self, group, f):
        axes = self.axes[group]
        er = np.maximum.reduce(
            [
                abs(complex_relative_permittivity(m, f))
                if m.se or getattr(m, "poles", 0)
                else np.full_like(f, m.er)
                for m in axes
            ]
        )
        mr = np.maximum.reduce(
            [
                abs(complex_relative_permeability(m, f)) if m.sm else np.full_like(f, m.mr)
                for m in axes
            ]
        )
        return f * np.sqrt(self.eps0 * self.mu0 * er * mr)

    def required_orders(self, op, frequency):
        """Minimum degree for ten polynomial intervals at one requested frequency."""
        lengths = _element_lengths(op)
        for group in np.unique(self.groups):
            lengths[self.groups == group] *= self._inverse_wavelength(
                group, np.array([frequency], dtype=float)
            )[0]
        return np.ceil(10 * lengths)

    def wavelength_resolution(self, op, frequencies, *, return_limiting=False):
        """Conservative polynomial intervals per shortest wavelength over the mesh."""
        frequencies = np.asarray(frequencies, dtype=float)
        result = np.full(frequencies.shape, np.inf)
        limiting = np.full(frequencies.shape, "", dtype=object) if return_limiting else None
        positive = frequencies > 0
        f = frequencies[positive]
        if not f.size:
            return (result, limiting.astype(str)) if return_limiting else result
        lengths = _element_lengths(op)
        order = int(op.ref.powers[0].sum())
        hp = getattr(op, "hp", None)
        if hp is not None and hp.active:
            # Maximise h / p over the actual elements, including stretched cells.
            lengths = lengths / hp.orders
            order = 1
        for group in np.unique(self.groups):
            h = lengths[self.groups == group].max()
            resolution = order / (h * self._inverse_wavelength(group, f))
            resolution = np.where(np.isfinite(resolution), resolution, 0)
            if return_limiting:
                limiting[positive] = np.where(
                    resolution < result[positive], self.materials[group].ID, limiting[positive]
                )
            result[positive] = np.minimum(result[positive], resolution)
        return (result, limiting.astype(str)) if return_limiting else result

    def material_metadata(self):
        def describe(m):
            record = dict(id=m.ID, er=m.er, mr=m.mr, se=m.se, sm=m.sm)
            if getattr(m, "poles", 0):
                record.update(
                    law=m.type, tau=list(m.tau), deltaer=list(m.deltaer), alpha=list(m.alpha)
                )
            return record

        return [[describe(m) for m in axes] for axes in self.axes]

    def bind_verlet(
        self, backend, op, state, rhs, dt, *, active=None, backing=None, terminals=None
    ):
        """Bind one electric solve and two half-step magnetic solves per fine tick."""
        if backing is None:
            return self._bind_shears(backend, op, state, rhs, dt, active, terminals=terminals)
        mask = backing.active
        regular = (~mask, ~mask) if active is None else tuple(group & ~mask for group in active)
        outside = self._bind_shears(backend, op, state, rhs, dt, regular, terminals=terminals)
        layer = self._bind_shears(backend, op, state, rhs, dt, (mask, mask), backing.trial)
        return tuple(a + b for a, b in zip(outside, layer))

    def _bind_shears(self, backend, op, state, rhs, dt, active, trial=None, terminals=None):
        electric, magnetic, histories = [], [], []
        for group, component, ratio, correction, gamma, poles in self.verlet_blocks:
            selected = self.groups == group
            if active is not None:
                selected &= active[component // 3]
            elements = np.flatnonzero(selected)
            if not elements.size:
                continue
            nodes = elements[:, None] * op.n + np.arange(op.n)
            ids = (6 * nodes.ravel() + component).astype(np.int32)
            step = dt if component < 3 else dt / 2
            params = _midpoint_coefficients(ratio, correction, gamma, poles, step)
            size = 2 * len(poles) * len(ids)
            if size > np.iinfo(np.int32).max:
                raise ValueError("DGTD polarization history exceeds the kernel index range")
            aux = backend.zeros(max(1, size))
            if size:
                histories.append(aux)
            bind = partial(
                _bind_midpoint, backend, len(poles), backend.buffer(ids), state=state, rhs=rhs, aux=aux
            )
            update = bind(params)
            actions = electric if component < 3 else magnetic
            actions.append(partial(update, step))
            if trial is not None:
                # A zero increment reads the same midpoint coefficients but
                # leaves every material history at the beginning of the step.
                trial[component // 3].append(partial(update, 0.0))
            if terminals is not None and component < 3:
                instant = _midpoint_coefficients(ratio, correction, gamma, poles, 0.0)
                terminals.material(ids, params, aux, partial(bind(instant), 0.0))
        return electric, magnetic, histories

    def bind(self, backend, op, state, rhs, plan=None, *, layout=None):
        """Bind each active material component, split by its local clock."""
        from .backends import OpenMP

        bound = copy(self)
        bound.stages, bound.histories, bound.polarizations = [], [], []
        strides = tuple(map(int, np.unique(plan.strides))) if plan else (1,)
        # Only combine independent components with identical constitutive
        # laws. The separate Verlet midpoint/terminal solves do not use this.
        blocks = {}
        for group, c, ratio, correction, poles in self.blocks:
            join = getattr(backend, "group_bulk_components", False)
            if join and 2 * len(poles) * len(self.groups) * op.n * 6 > np.iinfo(np.int32).max:
                join = False  # Retain separate 32-bit auxiliary index spaces.
            key = (group, ratio, correction, poles.tobytes(), None if join else c)
            blocks.setdefault(key, (poles, []))[1].append(c)
        for (group, ratio, correction, _, _), (poles, components) in blocks.items():
            for stride in strides:
                elements = self.groups == group
                if plan:
                    elements &= plan.strides == stride
                if layout is None:
                    nodes = np.flatnonzero(elements)[:, None] * op.n + np.arange(op.n)
                else:
                    nodes = layout.nodes(elements)
                ids = (6 * nodes.reshape(-1, 1) + components).astype(np.int32).ravel()
                if not len(ids):
                    continue
                count = len(poles)
                # Two real auxiliary fields per pole and field node.
                size = max(1, len(ids) * count * 2)
                if size > np.iinfo(np.int32).max:
                    raise ValueError("DGTD polarization history exceeds the kernel index range")
                aux, res = backend.zeros(size), backend.zeros(size)
                params = backend.buffer(np.r_[ratio, correction, poles.ravel()])
                indices = backend.buffer(ids)
                if not isinstance(backend, OpenMP):
                    stage = backend.ab_kernel(
                        "bulk_rk",
                        len(ids),
                        "i" + "P" * 6 + "ddd",
                        count,
                        indices,
                        params,
                        state,
                        rhs,
                        aux,
                        res,
                    )
                else:
                    from gprMax.cython.dgtd_bulk import bulk_rk

                    stage = partial(
                        bulk_rk, backend.threads, count, indices, params, state, rhs, aux, res
                    )
                bound.stages.append(stage)
                if count:
                    bound.polarizations.append(aux)
                if plan:
                    bound.histories.append((stride, ids, indices, poles, params, aux))
        return bound

    def stage(self, a, b, dt):
        for fn in self.stages:
            fn(a, b, dt)

    def bind_ab(self, backend, stepper, plan, rhs):
        from .backends import OpenMP

        for stride, ids, indices, poles, params, aux in self.histories:
            old, older = backend.zeros(aux.size), backend.zeros(aux.size)
            if not isinstance(backend, OpenMP):
                correct = backend.ab_kernel(
                    "bulk_ab",
                    len(ids),
                    "i" + "P" * 7 + "d",
                    len(poles),
                    indices,
                    params,
                    stepper.mean,
                    rhs,
                    aux,
                    old,
                    older,
                )
            else:
                from gprMax.cython.dgtd_bulk import bulk_ab

                correct = partial(
                    bulk_ab,
                    backend.threads,
                    len(poles),
                    indices,
                    params,
                    stepper.mean,
                    rhs,
                    aux,
                    old,
                    older,
                )
            if len(poles):
                hist_ids = backend.buffer(np.arange(aux.size, dtype=np.int32))
                save = backend.ab_kernel(
                    "ab_advance", aux.size, "PPPPPd", hist_ids, aux, old, older, aux
                )
                previous = stepper.save_history[stride]

                def snapshot(previous=previous, save=save):
                    previous()
                    save(0.0)

                stepper.save_history[stride] = snapshot
            stepper.groups[stride][1].append(partial(correct, stride * plan.dt))
