"""Physical mesh, oriented traces, local wave speeds and impedance histories."""

import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from gprMax.dispersion import material_propagation
from gprMax.impedance_surfaces import SurfaceImpedanceModel
from gprMax.materials import DispersiveMaterial

from .reference import ReferenceTet


def _sizing_options(spec, materials):
    sizing = spec.mesh_sizing
    resolution = sizing.resolution(spec.order)
    media = {}
    for material in materials:
        if (
            material.is_pec
            or material.is_pmc
            or isinstance(material, DispersiveMaterial)
            or material.directional_materials is not None
        ):
            continue
        properties = [float(x) for x in (material.er, material.se, material.mr, material.sm)]
        if (
            not np.isfinite(properties).all()
            or min(material.er, material.mr) <= 0
            or min(material.se, material.sm) < 0
        ):
            continue
        beta = material_propagation(material, [sizing.max_frequency])[0].real
        if np.isfinite(beta) and beta > 0:
            wavelength = float(2 * np.pi / beta)
            media[material.ID] = dict(
                properties=properties,
                wavelength_m=wavelength,
                bulk_target_m=wavelength / resolution,
            )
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
        materials=spec.materials,
        boundaries={k: str(getattr(v, "ID", v)) for k, v in spec.boundaries.items()},
    )


def read_mesh(spec, dl=None, *, materials=(), export=False):
    if importlib.util.find_spec("gmsh") is None:
        raise ImportError("Install the DGTD extra with python -m pip install 'gprMax[dgtd]'")
    # Gmsh options, loaded CAD models and the current model are process-global.
    # An input .geo can also Include other files. Leave the caller's session alone.
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "mesh.npz"
        labels = [name for name, condition in spec.boundaries.items() if condition == "yee"]
        if spec.boundaries.get("yee", "yee") == "yee":
            labels.append("yee")
        options = {}
        if spec.match_yee:
            if dl is None:
                raise ValueError("match_yee requires a Yee grid spacing")
            options.update(spacing=(np.asarray(dl) / spec.length_scale).tolist(), labels=labels)
        if spec.solid_cad is not None:
            options["solid_cad"] = spec.solid_cad
        if spec.mesh_sizing is not None and (spec.solid_cad is not None or spec.geometry.suffix.lower() == ".geo"):
            options["sizing"] = _sizing_options(spec, materials)
        if export:
            options["export"] = str(output.with_suffix(".msh"))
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
        if result.returncode:
            raise ValueError(f"Gmsh failed for {spec.geometry}: {result.stderr.strip()}")
        with np.load(output, allow_pickle=False) as archive:
            data = dict(archive)
        if export:
            data["msh_file"] = output.with_suffix(".msh").read_bytes()
    data["vertices"] *= spec.length_scale
    if any(spec.origin):
        data["vertices"] += spec.origin
    if spec.bounds is not None:
        used = data["vertices"][np.unique(data["tet"])]
        bounds = np.array([used.min(axis=0), used.max(axis=0)])
        tolerance = 1e-8 * np.ptp(bounds, axis=0)
        if not np.allclose(bounds, spec.bounds, rtol=0, atol=tolerance):
            raise ValueError(f"DGTD mesh bounds {bounds.tolist()} differ from declared bounds {spec.bounds}")
    return data


class DGOperator:
    def __init__(self, mesh, spec, materials, wall_models, eps0, mu0):
        self.ref = ref = ReferenceTet(spec.order)
        self.vertices = mesh["vertices"]
        self.tets = mesh["tet"]
        self.volume_names = np.asarray(mesh["tet_names"])[mesh["tet_group"]]
        self.xyz = self.vertices[self.tets]
        jacobian = (self.xyz[:, 1:] - self.xyz[:, :1]).transpose(0, 2, 1)
        det = np.abs(np.linalg.det(jacobian))
        if not np.all(np.isfinite(det) & (det > 0)):
            raise ValueError("Degenerate Gmsh tetrahedron")
        self.inverse = np.linalg.inv(jacobian)
        self.medium = self._media(mesh, spec, materials, eps0, mu0)
        self.k = len(self.tets)
        self.n = ref.count
        self.nf = ref.triangle.count
        self.size = self.k * self.n * 6
        index_limit = np.iinfo(np.int32).max
        if max(self.size, 6 * 4 * self.nf * self.k) > index_limit:
            raise ValueError("DGTD field or face-flux array exceeds the kernel index range")
        self.history_size = 0
        self.characteristic = getattr(spec, "interface_flux", "alternating") == "characteristic"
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

        self.dynamic_laws = {}
        model_offsets = {}
        lookup = {tuple(p): i for i, p in enumerate(ref.powers)}
        face_permutations = {}
        for key, sides in owners.items():
            name = tagged.get(key)
            condition = spec.boundaries.get(name, name)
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
            for k, f in sides:
                if condition == "yee":
                    start = len(self.yee) * self.nf
                    self.plus[k, f] = -3 - start - np.arange(self.nf)
                    # A negative wall-law offset marks a characteristic Yee port.
                    if self.characteristic:
                        self.wall[k, f, 0] = -1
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
                        self.history_size += 3 * self.nf * (1 + model.order)
        self.wall_coeff = np.array(self.wall_coeff)
        # Twice the insphere radius. The affine face factors are twice area / |J|.
        diameter = 2 / self.faces[:, :, 3].sum(axis=1)
        speed = np.sqrt(self.medium[:, 0] * self.medium[:, 1])
        rate = (spec.order + 1) ** 2 * speed / diameter + self.medium[:, 2:4].max(axis=1)
        self.dt_limits = spec.courant / rate
        self.dt_limit = self.dt_limits.min()
        if not np.isfinite(self.dt_limit) or self.dt_limit <= 0 or self.history_size > index_limit:
            raise ValueError("DGTD mesh exceeds numeric or device index limits")
        digest = hashlib.sha256()
        for name in ("vertices", "tet", "tet_group", "tet_names", "tri", "tri_group", "tri_names"):
            digest.update(np.ascontiguousarray(mesh[name]).tobytes())
        self.mesh_hash = digest.hexdigest()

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

    @staticmethod
    def _media(mesh, spec, materials, eps0, mu0):
        table = {m.ID: m for m in materials}
        unknown = spec.materials.keys() - set(mesh["tet_names"])
        if unknown:
            raise ValueError(f"Unknown DGTD volume names: {sorted(unknown)}")
        rows = []
        for name in mesh["tet_names"]:
            material = table.get(spec.materials.get(name, name))
            if (
                material is None
                or isinstance(material, DispersiveMaterial)
                or material.directional_materials is not None
            ):
                raise ValueError(
                    f"DGTD volume {name!r} requires a named, nondispersive material on its Yee grid"
                )
            eps, mu = material.er * eps0, material.mr * mu0
            if (
                material.is_pec
                or material.is_pmc
                or not np.isfinite([eps, mu, material.se, material.sm]).all()
                or min(eps, mu) <= 0
                or min(material.se, material.sm) < 0
            ):
                raise ValueError(
                    f"Invalid medium in {name!r}. Apply PEC, PMC and SIBC to physical surfaces"
                )
            rows.append((1 / eps, 1 / mu, material.se / eps, material.sm / mu, np.sqrt(mu / eps)))
        return np.asarray(rows)[mesh["tet_group"]]
