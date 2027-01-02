"""Spatial convergence against TM11 and TE11 modes of a rectangular PEC cavity."""

from importlib.util import find_spec

import numpy as np
import pytest
from scipy.sparse import diags
from scipy.sparse.linalg import eigs, expm_multiply

from gprMax.config import SimulationConfig
from gprMax.dgtd import _RegionSpec
from gprMax.dgtd.mesh2d import read_mesh_2d
from gprMax.dgtd.operator2d import DGOperator2D
from gprMax.materials import Material
from gprMax.mode2d import mode2d_geometry


def _cavity_errors(path, mode, intervals):
    """Return relative frequency, dissipation and quarter-period field errors."""
    a, b = 0.16, 0.12
    path.write_text(
        'SetFactory("OpenCASCADE");\n'
        f"Rectangle(1)={{0,0,0,{a},{b}}};\n"
        'Physical Surface("free_space")={1};\n'
        f"Transfinite Curve {{1,2,3,4}}={intervals + 1};\n"
        "Transfinite Surface {1};\n"
    )
    spec = _RegionSpec(
        path,
        order=2,
        geometry_order=1,
        mode=mode2d_geometry(mode),
        bounds=((0, 0, 0), (a, b, np.inf)),
    )
    mesh = read_mesh_2d(spec)
    assert len(mesh.tri) == 2 * intervals**2
    eps = SimulationConfig.em_consts["e0"]
    mu = SimulationConfig.em_consts["m0"]
    op = DGOperator2D(mesh, spec, [Material(0, "free_space")], {}, eps, mu)

    # In energy variables (sqrt(eps) E, sqrt(mu) H), the electric and
    # magnetic standing waves have the same amplitude at their maxima.
    ku, kv = np.pi / a, np.pi / b
    k = np.hypot(ku, kv)
    omega = k / np.sqrt(eps * mu)
    u, v = op.uv.transpose(2, 0, 1)
    initial = np.zeros((op.k, op.n, 3))
    quarter = np.zeros_like(initial)
    if mode == "2D TMz":
        initial[..., 0] = np.sin(ku * u) * np.sin(kv * v)
        quarter[..., 1] = -kv / k * np.sin(ku * u) * np.cos(kv * v)
        quarter[..., 2] = ku / k * np.cos(ku * u) * np.sin(kv * v)
    else:
        initial[..., 2] = np.cos(ku * u) * np.cos(kv * v)
        quarter[..., 0] = -kv / k * np.cos(ku * u) * np.sin(kv * v)
        quarter[..., 1] = ku / k * np.sin(ku * u) * np.cos(kv * v)

    # Normalize time by the exact angular frequency. Exponential evolution
    # isolates spatial error and checks component signs independently of the
    # eigenfrequency, which is unchanged under time reversal.
    scale = diags(np.repeat(np.sqrt(op.inverse_mass), op.n, axis=0).ravel())
    generator = (scale @ op.curl @ scale) / omega
    evolved = expm_multiply(generator * (np.pi / 2), initial.ravel()).reshape(initial.shape)
    (resonance,) = eigs(
        generator.astype(complex),
        k=1,
        sigma=0.999j,
        v0=initial.ravel(),
        return_eigenvectors=False,
    )

    def norm(field):
        return np.sqrt(np.sum(field * (op.mass @ field)))

    return abs(resonance.imag - 1), -resonance.real, norm(evolved - quarter) / norm(quarter)


@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("mode", ["2D TMz", "2D TEz"])
def test_pec_cavity_frequency_and_fields_converge(tmp_path, mode):
    path = tmp_path / "cavity.geo"
    coarse_frequency, coarse_decay, coarse_field = _cavity_errors(path, mode, 3)
    frequency, decay, field = _cavity_errors(path, mode, 6)
    assert frequency < min(1e-5, coarse_frequency / 10)
    assert 0 <= decay < min(5e-5, coarse_decay / 10)
    # Expect approximately third-order field convergence from the P2 basis.
    assert field < min(0.004, coarse_field / 5)
