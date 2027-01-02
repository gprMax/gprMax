"""Local degree constraints on the two traces of modal apertures."""

from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.constants import epsilon_0, mu_0

import gprMax as g
import gprMax.config as config
from gprMax.dgtd.hp import configure
from gprMax.dgtd.hp_coupled import protected_planar
from gprMax.dgtd.operator import DGOperator, read_mesh
from gprMax.dgtd.operator2d import DGOperator2D
from gprMax.dgtd.port_verification import padded_windows
from gprMax.dgtd.traces2d import LineTrace, port_line
from gprMax.dgtd.user_objects import _DegreePolicy
from gprMax.dgtd.vector_port import _trace
from gprMax.materials import Material
from testing.dgtd.hp_refinement.controls import OrderSolver


@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("planar", [True, False])
def test_open_aperture_pins_both_traces_including_offset_and_padding(monkeypatch, sign, planar):
    monkeypatch.setattr(
        config, "sim_config", SimpleNamespace(em_consts=config.SimulationConfig.em_consts)
    )
    # A dielectric slab or rod crosses the aperture. Move the launch sheet
    # 20 mm away from the reference cut in the open guide verification test.
    depth = np.inf if planar else 0.36
    domain = g.DGTDDomain((0, 0, 0), (0.08, 0.36, depth))
    size = 0.006 if planar else 0.03
    domain.add(g.DGTDMesh("extremely_coarse", max_frequency=3e9, geometry_order=1, max_size=size))
    policy = _DegreePolicy(orders=lambda xyz: np.ones(len(xyz), int))
    domain.add(OrderSolver(field_order=2, hp_refinement=policy))
    domain.add(
        g.Box(
            p1=(0, 0.165, 0 if planar else 0.165),
            p2=(0.08, 0.195, np.inf if planar else 0.195),
            material_id="rod",
        )
    )
    port = g.EigenmodePort(
        port=1,
        p1=(0.04, 0.09, np.inf if planar else 0.09),
        p2=(0.04, 0.27, np.inf if planar else 0.27),
        direction="+" if sign > 0 else "-",
        modes=(1,),
        open_aperture=True,
        launch_offset=0.02,
    )
    domain.add(port)
    drive = g.EigenmodeExcitation(port=1, mode=1, waveform="auto")
    domain.add(drive)
    spec = domain.make_spec(mode="TM" if planar else None)
    materials = [Material(0, "free_space"), Material(1, "rod")]
    materials[1].er = 9
    mesh = read_mesh(spec, materials=materials)
    cls = DGOperator2D if planar else DGOperator
    op = cls(mesh, spec, materials, {}, epsilon_0, mu_0)
    protected = protected_planar(op, [port, drive]) if planar else ()
    hp = configure(op, [port, drive], protected=protected)
    if planar:
        lo, hi, _ = port_line(port, op.mode)
    else:
        lo, hi = np.array([port.kwargs["p1"], port.kwargs["p2"]])
    normal = sign * np.eye(len(lo))[0]
    shift = 0.02 * normal
    cuts = [("reference", lo, hi), ("launch", lo - shift, hi - shift), *padded_windows(lo, hi)]
    for name, a, b in cuts:
        if planar:
            cells = LineTrace(op, a, b, sign).cells
        else:
            cells = np.stack([_trace(op, a, b, side, 1.8e-9)[0] for side in (normal, -normal)])
        assert cells.shape[0] == 2 and hp.protected[cells].all(), name
        if not planar:
            assert hp.fast[cells].all(), name
        np.testing.assert_array_equal(hp.orders[cells], 2)
    assert np.any(~hp.protected)
    np.testing.assert_array_equal(hp.orders[~hp.protected], 1)
