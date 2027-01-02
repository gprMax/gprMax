"""Physical mesh, oriented traces, local wave speeds and impedance histories."""

import hashlib
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.linalg import expm

import gprMax.config as config
from gprMax.dispersion import (
    complex_relative_permeability,
    complex_relative_permittivity,
    diagnostic_frequencies,
    material_propagation,
)
from gprMax.impedance_surfaces import SurfaceImpedanceModel
from gprMax.materials import DispersiveMaterial

from . import check_mesh_worker, require_gmsh
from .bulk import BulkMedia, mapped_materials, register_axes
from .geometry import CurvedElements, geometry_basis
from .reference import ReferenceTet


def _sizing_ids(spec, materials):
    """Restrict native sizing to actual material IDs, including tagged and mixed media."""
    cad = spec.solid_cad
    if cad is None or "step" in cad:
        return None  # The CAD worker resolves imported physical groups.
    mapped = mapped_materials(spec)
    names = {"free_space"}
    for kind, params in cad.get("solids", ()):
        if kind == "FractalBox":
            names.update(params["bins"])
        elif "material_id" in params:
            name = params["material_id"]
            names.add(mapped.get(name, name))
    names.difference_update(("pec", "pmc", *cad.get("impedance_walls", ())))
    unknown = names - {m.ID for m in materials}
    if unknown:
        raise ValueError(f"Unknown DGTD material IDs in native solids: {sorted(unknown)}")
    return names


def _attenuation_length(axes, frequency):
    """Shortest 1/e amplitude length for waves along the principal axes."""
    if len(axes) == 1:
        alpha = np.max(abs(material_propagation(axes[0], frequency).imag))
    else:
        eps = [np.sqrt(complex_relative_permittivity(m, frequency)) for m in axes]
        mu = [np.sqrt(complex_relative_permeability(m, frequency)) for m in axes]
        k = 2 * np.pi * frequency / config.sim_config.em_consts["c"]
        alpha = max(
            np.max(abs((k * e * m).imag))
            for i, e in enumerate(eps) for j, m in enumerate(mu) if i != j
        )
    return float(1 / alpha) if alpha > 0 else None


def _sizing_options(spec, materials):
    sizing = spec.mesh_sizing
    resolution = sizing.resolution(spec.order)
    used = _sizing_ids(spec, materials)
    media = {}
    errors = {}
    for material in materials:
        if material.is_pec or material.is_pmc or (used is not None and material.ID not in used):
            continue
        properties = [float(x) for x in (material.er, material.se, material.mr, material.sm)]
        if (
            not np.isfinite(properties).all()
            or min(material.er, material.mr) <= 0
            or min(material.se, material.sm) < 0
        ):
            continue
        axes = material.directional_materials or (material,)
        singular = next((
            f for m in axes if "lorentz" in m.type
            for f, damping in zip(m.tau, m.alpha) if damping == 0 and f <= sizing.max_frequency
        ), None)
        if singular is not None:
            errors[material.ID] = (
                f"Material {material.ID!r} has an undamped Lorentz resonance at {singular:g} Hz. "
                "The wavelength is undefined there. Supply a fixed .msh mesh or a .geo file "
                "with DGTDMesh(preset=None) to use geometric sizing."
            )
            if used is not None:
                raise ValueError(errors[material.ID])
            continue
        if len(axes) == 1 and not isinstance(material, DispersiveMaterial):
            beta = material_propagation(material, [sizing.max_frequency])[0].real
        else:
            frequency = diagnostic_frequencies(axes, sizing.max_frequency)
            eps = np.max([abs(complex_relative_permittivity(m, frequency)) for m in axes], axis=0)
            mu = np.max([abs(complex_relative_permeability(m, frequency)) for m in axes], axis=0)
            # Conservative bound over directions for a diagonal constitutive tensor.
            beta = (
                np.max(2 * np.pi * frequency * np.sqrt(eps * mu)) / config.sim_config.em_consts["c"]
            )
        if np.isfinite(beta) and beta > 0:
            wavelength = float(2 * np.pi / beta)
            media[material.ID] = dict(
                properties=properties,
                wavelength_m=wavelength,
                bulk_target_m=wavelength / resolution,
            )
            if material.directional_materials or isinstance(material, DispersiveMaterial):
                media[material.ID]["axis_material_ids"] = [m.ID for m in axes]
            if sizing.elements_per_attenuation_length is not None:
                record = media[material.ID]
                frequencies = diagnostic_frequencies(axes, sizing.max_frequency)
                length = _attenuation_length(axes, frequencies)
                record.update(
                    elements_per_attenuation_length=float(sizing.elements_per_attenuation_length),
                    attenuation_length_m=length,
                    limiting_scale="wavelength",
                )
                if length is not None:
                    target = length / sizing.elements_per_attenuation_length
                    if target < record["bulk_target_m"]:
                        record.update(bulk_target_m=target, limiting_scale="attenuation")
    for kind, params in (spec.solid_cad or {}).get("solids", ()):
        if kind == "FractalBox":
            bins = [media[name] for name in params["bins"]]
            media[params["material_id"]] = min(bins, key=lambda item: item["bulk_target_m"])
    return dict(
        max_frequency_hz=float(sizing.max_frequency),
        elements_per_wavelength=float(resolution),
        interface_factor=float(sizing.interface_factor),
        growth_rate=float(sizing.growth_rate),
        curvature_points=int(sizing.curvature_points),
        preset=sizing.preset,
        min_size=sizing.min_size,
        max_size=sizing.max_size,
        boundary_size=sizing.boundary_size,
        length_scale=float(spec.length_scale),
        media=media,
        sizing_errors=errors,
        materials=mapped_materials(spec),
        boundaries={k: str(getattr(v, "ID", v)) for k, v in spec.boundaries.items()},
    )


def read_mesh(spec, dl=None, *, materials=(), export=False, targets=None):
    if spec.mode is not None:
        from .mesh2d import read_mesh_2d

        return read_mesh_2d(spec, dl=dl, materials=materials, targets=targets)
    register_axes(spec, materials)
    require_gmsh()
    # Gmsh options, loaded CAD models and the current model are process-global.
    # An input .geo can also Include other files. Leave the caller's session alone.
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "mesh.npz"
        labels = [name for name, condition in spec.boundaries.items() if condition == "yee"]
        if spec.boundaries.get("yee", "yee") == "yee":
            labels.append("yee")
        options = {}
        if spec.geometry_order != "auto":
            options["geometry_order"] = int(spec.geometry_order)
        if spec.match_yee:
            if dl is None:
                raise ValueError("match_yee requires a Yee grid spacing")
            options.update(spacing=(np.asarray(dl) / spec.length_scale).tolist(), labels=labels)
        if spec.solid_cad is not None:
            options["solid_cad"] = spec.solid_cad
        if spec.mesh_sizing is not None and (
            spec.solid_cad is not None or spec.geometry.suffix.lower() == ".geo"
        ):
            from .feed import feed_targets

            options["sizing"] = _sizing_options(spec, materials)
            from .hp_mesh import BulkTargets

            if isinstance(targets, BulkTargets):
                targets = targets.write(options, output.with_name("bulk.npz"), spec)
            elif spec.hp_reference:
                options["hp_reference"] = True
            targets = feed_targets(spec, targets)
        if targets is not None:
            # Pass large mark lists outside argv. Coordinates and sizes are in
            # global metres until this conversion to the original CAD frame.
            local = targets.copy()
            local[:, :3] -= spec.origin
            local /= spec.length_scale
            path = output.with_name("targets.npy")
            np.save(path, local, allow_pickle=False)
            options["targets"] = str(path)
        if export:
            options["export"] = str(output.with_suffix(".msh"))
        if "step" in (spec.solid_cad or {}):
            from .step_mesh import generate

            data = generate(options, output, planar=False)
        else:
            result = subprocess.run(
                [
                    sys.executable,
                    "-P",
                    str(Path(__file__).with_name("gmsh_reader.py")),
                    str(spec.geometry),
                    str(output),
                    json.dumps(options),
                ],
                capture_output=True,
                text=True,
                cwd=spec.geometry.parent if spec.geometry else tmp,
            )
            check_mesh_worker(result, f"Gmsh failed for {spec.geometry or 'native solids'}")
            with np.load(output, allow_pickle=False) as archive:
                data = dict(archive)
            if export:
                data["msh_file"] = output.with_suffix(".msh").read_bytes()
        if export:
            # Virtual port guides may subsequently append nodes, cells and wall names.
            data["preview_counts"] = tuple(
                len(data[k]) for k in ("vertices", "tet", "tri", "tri_names")
            )
    data["vertices"] *= spec.length_scale
    if any(spec.origin):
        data["vertices"] += spec.origin
    if spec.bounds is not None:
        geometry = data.get("tet20", data.get("tet10", data["tet"]))
        used = data["vertices"][np.unique(geometry)]
        bounds = np.array([used.min(axis=0), used.max(axis=0)])
        tolerance = 1e-8 * np.ptp(bounds, axis=0)
        if not np.allclose(bounds, spec.bounds, rtol=0, atol=tolerance):
            raise ValueError(
                f"DGTD mesh bounds {bounds.tolist()} differ from declared bounds {spec.bounds}"
            )
    return data


class DGOperator:
    def __init__(self, mesh, spec, materials, wall_models, eps0, mu0):
        self.spec = spec
        self.ref = ref = ReferenceTet(spec.order)
        self.receiver_trace = getattr(spec, "receiver_trace", "lowest")
        self.vertices = mesh["vertices"]
        self.tets = mesh["tet"]
        self.physical_count = mesh.get("physical_count", len(self.tets))
        self.virtual_guides = mesh.get("virtual_guides", {})
        self.volume_names = np.asarray(mesh["tet_names"])[mesh["tet_group"]]
        self.frills = {}
        cad = getattr(spec, "solid_cad", None) or {}
        self.antenna_solids = [
            (kind, params) for kind, params in cad.get("solids", ())
            if kind in ("ThinWire", "Cylinder")
        ]
        self.xyz = self.vertices[self.tets]
        jacobian = (self.xyz[:, 1:] - self.xyz[:, :1]).transpose(0, 2, 1)
        det = np.abs(np.linalg.det(jacobian))
        if not np.all(np.isfinite(det) & (det > 0)):
            raise ValueError("Degenerate Gmsh tetrahedron")
        self.inverse = np.linalg.inv(jacobian)
        self.bulk = BulkMedia(mesh, spec, materials, eps0, mu0)
        self.medium = self.bulk.medium
        self.k = len(self.tets)
        self.n = ref.count
        self.nf = ref.triangle.count
        self.size = self.k * self.n * 6
        index_limit = np.iinfo(np.int32).max
        if max(self.size, 6 * 4 * self.nf * self.k) > index_limit:
            raise ValueError("DGTD field or face-flux array exceeds the kernel index range")
        self.history_size = 0
        self.yee = []
        self.faces = np.empty((self.k, 4, 4))
        self.plus = np.empty((self.k, 4, self.nf), dtype=np.int32)
        self.wall = np.zeros((self.k, 4, 3), dtype=np.int32)
        self.wall_coeff = [0.0]  # PEC has D=0 and no state.

        # An unoriented vertex triple identifies a face even at a material jump.
        tagged = {}
        for ids, label in zip(mesh["tri"], mesh["tri_group"]):
            key = tuple(sorted(ids))
            if key in tagged:
                raise ValueError(f"Duplicate physical triangle {key}")
            tagged[key] = str(mesh["tri_names"][label])
        unknown = spec.boundaries.keys() - set(tagged.values())
        if unknown:
            raise ValueError(f"Unknown DGTD surface names: {sorted(unknown)}")
        owners = defaultdict(list)
        for f in range(4):
            ids = np.delete(self.tets, f, axis=1)
            a, b, c = self.vertices[ids].transpose(1, 0, 2)
            normal = np.cross(b - a, c - a)
            area2 = np.linalg.norm(normal, axis=1)
            inward = np.einsum("ij,ij->i", normal, self.xyz[:, f] - a) > 0
            normal[inward] *= -1
            self.faces[:, f, :3] = normal / area2[:, None]
            self.faces[:, f, 3] = area2 / det
            for element, face in enumerate(ids):
                owners[tuple(sorted(face))].append((element, f))
        if tagged.keys() - owners.keys():
            raise ValueError("A physical triangle does not match any tetrahedron face")
        self.curved = CurvedElements.build(self, mesh)

        self.dynamic_laws = {}
        model_offsets = {}
        lookup = {tuple(p): i for i, p in enumerate(ref.powers)}
        face_permutations = {}
        physical = self.xyz if self.curved is None else self.geometry_nodes
        physical = physical[: self.physical_count]
        bounds = np.stack((physical.min(axis=(0, 1)), physical.max(axis=(0, 1))))
        on_plane = abs(self.vertices[:, None, :] - bounds) <= 1e-10 * np.ptp(bounds, axis=0)
        termination = (
            set(map(tuple, np.sort(mesh["termination_faces"], axis=1)))
            if "termination_faces" in mesh
            else None
        )
        wall_vertices = set()
        wall_faces = []
        for key, sides in owners.items():
            name = tagged.get(key)
            condition = spec.boundaries.get(name, name)
            seam = mesh.get("virtual_seams", {}).get(key)
            if seam is not None:
                if condition == "yee":
                    raise ValueError("An internal matched port cannot replace a Yee coupling face")
                if condition not in (None, "pec", "interface"):
                    cap = wall_models.get(condition) if isinstance(condition, str) else condition
                    # An exterior conducting cap is replaced by the port. A
                    # sheet between two physical tetrahedra retains its law.
                    if (
                        len(sides) != 2
                        or not isinstance(cap, SurfaceImpedanceModel)
                        or cap.allow_active
                        or cap.is_pmc
                    ):
                        raise ValueError(
                            "A matched port requires an open cut or an exterior conducting end face"
                        )
                for k, f in sides:
                    if k not in seam:
                        self.plus[k, f] = -1
                sides = [(k, f) for k, f in sides if k in seam]
                condition = "interface"
            if len(sides) > 2:
                raise ValueError(f"Non-manifold DGTD face {key}")
            if condition is None or condition == "interface":
                if len(sides) != 2:
                    raise ValueError(
                        f"Unlabelled exterior triangle {key}; assign yee, pec, pmc, or an impedance"
                    )
                for (k, f), (other, _) in zip(sides, reversed(sides)):
                    # Reorder the neighbor's barycentric indices into local face-node order.
                    left = {v: i for i, v in enumerate(self.tets[k])}
                    perm = tuple(left.get(v, 4) for v in self.tets[other])
                    if (f, perm) not in face_permutations:
                        powers = np.pad(ref.powers[ref.faces[f]], ((0, 0), (0, 1)))[:, perm]
                        face_permutations[f, perm] = np.array(
                            [lookup[tuple(p)] for p in powers], dtype=np.int32
                        )
                    self.plus[k, f] = other * self.n + face_permutations[f, perm]
                continue
            if condition == "yee" and len(sides) != 1:
                raise ValueError("A Yee interface must be an exterior DGTD face")
            if condition != "yee" and any(k < self.physical_count for k, _ in sides):
                # Exterior box caps terminate the computational domain. Interior
                # sheets and the walls of excluded solids are physical scatterers.
                if termination is not None:
                    cap = key in termination
                else:
                    # A bowed wall can have all three corners in a box plane.
                    # A polynomial face is planar there iff all its nodes are.
                    k, f = sides[0]
                    if self.curved is not None and self.curved.lookup[k] >= 0:
                        basis = geometry_basis(self.geometry_order)
                        ids = mesh[f"tet{basis.count}"][k, basis.faces[f]]
                    else:
                        ids = list(key)
                    cap = on_plane[ids].all(axis=0).any()
                if len(sides) != 1 or not cap:
                    wall_vertices.update(key)
                    wall_faces.append(sides[0])
            for k, f in sides:
                if condition == "yee":
                    if self.curved is not None and self.curved.lookup[k] >= 0:
                        basis = geometry_basis(self.geometry_order)

                        points = self.geometry_nodes[k, basis.faces[f]]
                        corners = self.vertices[np.delete(self.tets[k], f)]
                        if not np.allclose(
                            points,
                            basis.triangle.nodes @ corners,
                            rtol=0,
                            atol=1e-10 * np.ptp(corners, axis=0).max(),
                        ):
                            raise ValueError("A DGTD Yee coupling triangle must be affine")
                    start = len(self.yee) * self.nf
                    self.plus[k, f] = -3 - start - np.arange(self.nf)
                    self.yee.append((k, f))
                elif condition == "pmc":
                    self.plus[k, f] = -2
                elif condition == "pec":
                    self.plus[k, f] = -1
                else:
                    model = wall_models.get(condition) if isinstance(condition, str) else condition
                    if not isinstance(model, SurfaceImpedanceModel) or model.allow_active:
                        raise ValueError(
                            f"Unknown or active DGTD impedance on {name!r}: {condition!r}"
                        )
                    if model.is_pmc:
                        self.plus[k, f] = -2
                        continue
                    self.plus[k, f] = -1
                    key_model = (model.model_hash, self.medium[k, 4])
                    if key_model not in model_offsets:
                        model_offsets[key_model] = len(self.wall_coeff)
                        self.wall_coeff.append(model.D)
                        if model.order:
                            self.dynamic_laws[model_offsets[key_model]] = (model, self.medium[k, 4])
                            n = model.order
                            # Five stage maps for C*x, then an end-of-step map for x.
                            self.wall_coeff.extend(np.zeros(5 * (n + 2) + n * n + 2 * n))
                    if max(len(self.wall_coeff), self.history_size) > index_limit:
                        raise ValueError("DGTD wall storage exceeds the kernel index range")
                    self.wall[k, f] = model_offsets[key_model], model.order, self.history_size
                    if model.order:
                        samples = (
                            self.curved.nq
                            if self.curved is not None and self.curved.lookup[k] >= 0
                            else self.nf
                        )
                        self.history_size += 3 * samples * (1 + model.order)
        self.scatterer_vertices = self.vertices[np.array(sorted(wall_vertices), dtype=int)]
        if wall_faces and self.curved is not None:
            basis = geometry_basis(self.geometry_order)

            cells, faces = np.array(wall_faces).T
            control = basis.triangle.coeff @ self.geometry_nodes[cells[:, None], basis.faces[faces]]
            self.scatterer_vertices = control.reshape(-1, 3)
        self.wall_coeff = np.array(self.wall_coeff)
        self.dt_limits = self.element_step_limits()
        self.dt_limit = self.dt_limits.min()
        if not np.isfinite(self.dt_limit) or self.dt_limit <= 0 or self.history_size > index_limit:
            raise ValueError("DGTD mesh exceeds numeric or device index limits")
        digest = hashlib.sha256()
        for name in ("vertices", "tet", "tet_group", "tet_names", "tri", "tri_group", "tri_names"):
            digest.update(np.ascontiguousarray(mesh[name]).tobytes())
        for name in ("tet10", "tri6", "tet20", "tri10"):
            if name in mesh:
                digest.update(np.ascontiguousarray(mesh[name]).tobytes())
        self.mesh_hash = digest.hexdigest()

    def element_step_limits(self):
        """Wave and material limits for the polynomial space of each tetrahedron."""
        # Twice the insphere radius. The affine face factors are twice area / |J|.
        diameter = 2 / self.faces[:, :, 3].sum(axis=1)
        speed = np.sqrt(self.medium[:, 0] * self.medium[:, 1])
        hp = getattr(self, "hp", None)
        order = self.spec.order if hp is None else hp.orders
        rate = (order + 1) ** 2 * speed / diameter
        if self.curved is not None:
            rate[self.curved.ids] *= self.curved.rate_scale
        rate += self.medium[:, 2:4].max(axis=1)
        return self.spec.courant / (rate + self.bulk.rate)

    def prepare_walls(self, dt, abscissae):
        """Exact local ADE propagation for a linearly varying outgoing characteristic.

        With w = E_t + Z q and wall E_t = C x + D q, the closed local system
        is x' = (A - B C/(Z+D)) x + B w/(Z+D). A small augmented exponential
        gives the two weights for the start/end values of w, even for stiff poles.
        Each stage reads the same start state. Commit the history once per full substep.
        """
        for offset, (law, impedance) in self.dynamic_laws.items():
            law.discretise(dt)  # Reuse the model's broadband passivity check.
            n = law.order
            closed = law.A - np.outer(law.B, law.C) / (impedance + law.D)
            if np.any(np.real(np.linalg.eigvals(closed)) >= 0):
                raise ValueError(f"Unstable characteristic termination for {law.ID!r}")
            pos = offset + 1
            for stage, fraction in enumerate((*abscissae, 1.0)):
                scale = dt * fraction
                augmented = np.zeros((n + 2, n + 2))
                augmented[:n, :n] = scale * closed
                augmented[:n, n] = scale * law.B / (impedance + law.D)
                augmented[n, n + 1] = 1
                response = expm(augmented)
                F = response[:n, :n]
                g1 = response[:n, n + 1]
                g0 = response[:n, n] - g1
                if stage < len(abscissae):
                    coeff = np.r_[law.C @ F, law.C @ g0, law.C @ g1]
                else:
                    coeff = np.r_[F.ravel(), g0, g1]
                self.wall_coeff[pos : pos + len(coeff)] = coeff
                pos += len(coeff)

    def ab_wall_coefficients(self, dt):
        """Endpoint x and interval-mean Cx for a quadratic outgoing characteristic."""
        coefficients = self.wall_coeff.copy()
        # Initial value, first and second derivative in normalized time,
        # from samples at 0, -1 and -2 local steps.
        polynomial = np.array([[1, 0, 0], [1.5, -2, 0.5], [1, -2, 1]])
        for offset, (law, impedance) in self.dynamic_laws.items():
            n = law.order
            augmented = np.zeros((n + 4, n + 4))
            augmented[:n, :n] = dt * (law.A - np.outer(law.B, law.C) / (impedance + law.D))
            augmented[:n, n] = dt * law.B / (impedance + law.D)
            augmented[n, n + 1] = augmented[n + 1, n + 2] = 1
            augmented[-1, :n] = law.C
            response = expm(augmented)
            weights = response[:, n : n + 3] @ polynomial
            packed = np.r_[
                response[-1, :n], weights[-1], response[:n, :n].ravel(), weights[:n].ravel()
            ]
            coefficients[offset + 1 : offset + 1 + len(packed)] = packed
        return coefficients
