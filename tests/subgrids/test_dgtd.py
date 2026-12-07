"""Analytic operators, oriented electromagnetic fluxes and end-to-end Yee exchange."""

import json
from importlib.util import find_spec
from itertools import combinations, permutations
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax
from gprMax.impedance_surfaces import SurfaceImpedanceModel
from gprMax.materials import Material
from gprMax.subgrids.dgtd.backends import OpenMP
from gprMax.subgrids.dgtd.coupling import YeeCoupling
from gprMax.subgrids.dgtd.operator import DGOperator
from gprMax.subgrids.dgtd.reference import ReferenceTet
from gprMax.subgrids.dgtd.runtime import RK_C


@pytest.mark.parametrize("p", [1, 2, 3, 4])
def test_reference_polynomial_exactness_and_discrete_integration_by_parts(p):
    ref = ReferenceTet(p)
    xyz = ref.nodes[:, 1:]
    scalar = (xyz @ [1, -2, 3] + 1) ** p
    grad = p * (xyz @ [1, -2, 3] + 1) ** (p - 1)
    for axis in range(3):
        np.testing.assert_allclose(
            ref.derivative[axis] @ scalar, grad * [1, -2, 3][axis], atol=2e-11
        )
        surface = np.zeros_like(ref.mass)
        for f, normal in enumerate(([1, 1, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1])):
            surface[np.ix_(ref.faces[f], ref.faces[f])] += normal[axis] * ref.triangle.mass
        md = ref.mass @ ref.derivative[axis]
        np.testing.assert_allclose(md + md.T, surface, atol=4e-14)


def _two_tets(p, wall):
    tet = np.array([[0, 1, 2, 3], [2, 0, 1, 4]])
    tri = np.array([np.delete(ids, f) for ids in tet for f in (0, 1, 2)])
    mesh = dict(
        vertices=np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]
        ),
        tet=tet,
        tet_names=np.array(["air"]),
        tet_group=np.zeros(2, int),
        tri=tri,
        tri_names=np.array(["wall"]),
        tri_group=np.zeros(6, int),
    )
    spec = SimpleNamespace(order=p, boundaries={"wall": wall}, materials={}, courant=0.75)
    return DGOperator(mesh, spec, [Material(0, "air")], {}, 1.0, 1.0)


@pytest.mark.parametrize("wall", ["pec", "pmc", SurfaceImpedanceModel("wall", D=0.25)])
def test_source_free_upwind_flux_energy_balance(wall):
    op = _two_tets(4, wall)
    rng = np.random.default_rng(364)
    state = rng.normal(size=op.size)
    rhs = np.zeros_like(state)
    OpenMP(2).maxwell(op, state, np.zeros(1), np.zeros(4 * op.k * op.nf * 6), rhs)()
    # Volumes here have |J|=1, epsilon=mu=1.
    u = state.reshape(op.k, op.n, 6)
    udot = rhs.reshape(op.k, op.n, 6)
    rate = np.einsum("kic,ij,kjc->", u, op.ref.mass, udot)
    expected = 0.0
    for k in range(op.k):
        for f in range(4):
            face = u[k, op.ref.faces[f]]
            n = op.faces[k, f, :3]
            area2 = op.faces[k, f, 3]
            et = face[:, :3] - np.outer(face[:, :3] @ n, n)
            ht = face[:, 3:] - np.outer(face[:, 3:] @ n, n)
            mass = op.ref.triangle.mass * area2

            def norm2(v):
                return np.sum(v * (mass @ v))

            if f == 3:
                other = state.reshape(-1, 6)[op.plus[k, f]]
                expected -= 0.25 * (
                    norm2(np.cross(n, face[:, :3] - other[:, :3]))
                    + norm2(np.cross(n, face[:, 3:] - other[:, 3:]))
                )
            elif wall == "pec":
                expected -= norm2(et)
            elif wall == "pmc":
                expected -= norm2(ht)
            else:
                expected -= (norm2(et) + wall.D * norm2(ht)) / (1 + wall.D)
    np.testing.assert_allclose(rate, expected, rtol=1e-12)


def test_dynamic_wall_recovers_complex_impedance_with_a_stiff_pole():
    # Prescribe a sinusoidal outgoing characteristic on a plane face. This tests
    # the actual flux/history kernels against Z(i*omega), independent of a cavity.
    wall = SurfaceImpedanceModel("wall", A=[[-4, 1], [0, -30000]], B=[2, 0.4], C=[0.8, 1], D=0.3)
    op = _two_tets(1, wall)
    dt = 1 / 100
    op.prepare_walls(dt, RK_C)
    state = np.zeros(op.size)
    flux = np.zeros(4 * op.k * op.nf * 6)
    evaluate = OpenMP(1).maxwell(op, state, np.zeros(1), flux, np.empty_like(state))
    electric, current = [], []
    # Face opposite vertex 1 of the first tet has normal -x. Drive its tangential Ey.
    for step in range(700):
        for stage, fraction in enumerate((*RK_C, 1.0)):
            outgoing = np.cos(2 * np.pi * dt * (step + fraction))
            state[1::6] = outgoing
            evaluate(stage)
            if stage == 0 and step >= 500:
                q = -flux.reshape(op.k, 4, op.nf, 6)[0, 1, 0, 1] / op.faces[0, 1, 3]
                current.append(q)
                electric.append(outgoing - q)
    phase = np.exp(-2j * np.pi * dt * np.arange(len(current)))
    measured = (phase @ electric) / (phase @ current)
    np.testing.assert_allclose(measured, wall.impedance(1.0), rtol=4e-4)


def test_nonmatching_yee_interface_cancels_discrete_power():
    # Six tetrahedra fill a 2x2x2 Yee box. Every side triangle crosses Yee edges.
    xyz = np.array([[i & 1, (i >> 1) & 1, i >> 2] for i in range(8)]) * 2 + 2
    tets = np.array([[0, 1 << a, (1 << a) + (1 << b), 7] for a, b, _ in permutations(range(3))])
    faces, counts = np.unique(
        [sorted(f) for tet in tets for f in combinations(tet, 3)], axis=0, return_counts=True
    )
    mesh = dict(
        vertices=xyz.astype(float),
        tet=tets,
        tet_names=np.array(["air"]),
        tet_group=np.zeros(6, int),
        tri=faces[counts == 1],
        tri_names=np.array(["yee"]),
        tri_group=np.zeros((counts == 1).sum(), int),
    )
    spec = SimpleNamespace(order=4, boundaries={}, materials={}, courant=0.75, match_yee=False)
    air = Material(2, "air")
    grid = SimpleNamespace(
        dgtd=spec,
        dl=np.ones(3),
        local_to_global=lambda coord: coord,
        materials=[air],
        ID=np.full((6, 7, 7, 7), 2),
        solid=np.full((7, 7, 7), 2),
        Ex=np.zeros((7, 7, 7)),
        Hx=np.zeros((7, 7, 7)),
        n_boundary_cells_x=0,
        n_boundary_cells_y=0,
        n_boundary_cells_z=0,
        nwx=6,
        nwy=6,
        nwz=6,
        pmls={"internal_specs": []},
        impedance_surfaces=None,
        voltagesources=[],
        hertziandipoles=[],
        magneticdipoles=[],
        transmissionlines=[],
        magneticfrillsources=[],
        networkterminals=[],
        eigenmodesources=[],
        eigenmodereceivers=[],
        discreteplanewaves=[],
        sar_monitors=[],
    )
    op = DGOperator(mesh, spec, [air], {}, 1.0, 1.0)
    link = YeeCoupling(op, grid, 1.0)
    rng = np.random.default_rng(201)
    fields = rng.normal(size=op.size)
    edges = rng.normal(size=len(link.edge_ids))
    trace = np.zeros(link.drive.shape[0])
    rhs = np.zeros_like(fields)
    evaluate = OpenMP(2).maxwell(op, fields, trace, np.zeros(op.k * 4 * op.nf * 6), rhs)
    evaluate()
    unforced = rhs.copy()
    trace[:] = link.drive @ edges
    evaluate()
    jac = abs(np.linalg.det(op.xyz[:, 1:] - op.xyz[:, :1]))
    dg_power = np.einsum(
        "k,kic,ij,kjc->",
        jac,
        fields.reshape(op.k, op.n, 6),
        op.ref.mass,
        (rhs - unforced).reshape(op.k, op.n, 6),
    )
    component, *coords = np.unravel_index(link.edge_ids, (3, *grid.Ex.shape))
    coords = np.array(coords)
    on_face = ((coords == 2) | (coords == 4)) & (np.arange(3)[:, None] != component)
    exterior_fraction = 1 - 0.5 ** on_face.sum(0)
    yee_power = (exterior_fraction * edges) @ (link.feedback @ np.r_[fields, edges])
    assert abs(dg_power) > 1e-4
    np.testing.assert_allclose(dg_power, -yee_power, rtol=1e-12)


BOX = """
SetFactory("OpenCASCADE");
Box(1) = {36,36,36,12,12,12};
Physical Volume("core") = {1};
s() = Boundary{ Volume{1}; };
Physical Surface("yee") = {s()};
Mesh.MeshSizeMin = 12;
Mesh.MeshSizeMax = 12;
"""


SHEET = """
SetFactory("OpenCASCADE");
Box(1) = {36,36,36,6,12,12};
Box(2) = {42,36,36,6,12,12};
v() = BooleanFragments{ Volume{1}; Delete; }{ Volume{2}; Delete; };
s() = CombinedBoundary{ Volume{v()}; };
w() = Surface In BoundingBox{41.999,35.999,35.999,42.001,48.001,48.001};
Physical Volume("core") = {v()};
Physical Surface("yee") = {s()};
Physical Surface("coating") = {w()};
Mesh.MeshSizeMin = 12;
Mesh.MeshSizeMax = 12;
"""


def _run(
    path,
    geometry,
    *,
    p=2,
    ratio=1,
    material="free_space",
    gpu=None,
    iterations=85,
    match_yee=False,
    wall=None,
    geometry_only=False,
    n=1
):
    model = gprMax.Scene()
    for obj in (
        gprMax.Domain(p1=(0.09,) * 3),
        gprMax.Discretisation(p1=(0.003,) * 3),
        gprMax.TimeWindow(iterations=iterations),
        gprMax.OMPThreads(2),
        gprMax.PMLThickness(thickness=4),
        gprMax.Waveform(wave_type="ricker", amp=1, freq=5e9, id="pulse"),
        gprMax.HertzianDipole(p1=(0.024, 0.042, 0.042), polarisation="z", waveform_id="pulse"),
        gprMax.Rx(p1=(0.060, 0.042, 0.042), id="outer"),
    ):
        model.add(obj)
    patch = (
        gprMax.DGTDPatch(
            geometry,
            order=p,
            length_scale=0.001,
            materials={"core": material},
            match_yee=match_yee,
            boundaries={"coating": wall} if wall else {},
        )
        if geometry
        else None
    )
    fine = gprMax.SubGridHSG(p1=(0.030,) * 3, p2=(0.054,) * 3, id="fine", ratio=ratio, dgtd=patch)
    fine.add(gprMax.Material(er=4, se=0, mr=1, sm=0, id="glass"))
    if wall == "copper":
        fine.add(
            gprMax.SurfaceImpedance(
                id="copper", preset="copper", fit_frequency_range=(1e9, 10e9), fit_order=3
            )
        )
    fine.add(gprMax.Rx(p1=(0.042,) * 3, id="inner"))
    model.add(fine)
    gprMax.run(
        scenes=[model],
        outputfile=path,
        subgrid=True,
        autotranslate=True,
        geometry_only=geometry_only,
        n=n,
        geometry_fixed=n > 1,
        hide_progress_bars=True,
        log_level=40,
        cpu_precision="double",
        gpu_precision="double",
        **({} if gpu is None else {"gpu": [gpu]})
    )
    if geometry_only:
        return path.with_suffix(".fine.dgtd.msh")
    filename = path.with_name(path.name + str(n)) if n > 1 else path
    with h5py.File(filename.with_suffix(".h5")) as out:
        fields = [np.array(out[key]) for key in ("rxs/rx1/Ez", "subgrids/fine/rxs/rx1/Ez")]
        if patch:
            dgtd = out["subgrids/fine/dgtd"]
            attrs = dgtd.attrs
            assert attrs["nodes_per_element"] == (p + 1) * (p + 2) * (p + 3) // 6
            assert attrs["backend"] == ("CUDA" if gpu is not None else "OpenMP")
            assert attrs["match_yee"] == match_yee
            assert dgtd["volume_properties"][0, 0] == (4 if material == "glass" else 1)
            if wall == "copper":
                assert "coating" in attrs["impedance_sha256"]
                assert len(json.loads(dgtd["impedance_models"].asstr()[()])["coating"]["A"]) == 3
                assert attrs["substeps_per_half_step"] < 100
    return fields


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the optional DGTD mesher")
def test_pulse_through_gmsh_box_and_scattering_back_to_yee(tmp_path):
    geo = tmp_path / "box.geo"
    geo.write_text(BOX)
    reference = _run(tmp_path / "yee", None)
    background = _run(tmp_path / "air", geo)
    glass = _run(tmp_path / "glass", geo, material="glass")
    for ref, air, dielectric in zip(reference, background, glass):
        assert np.linalg.norm(ref) > 0
        assert np.linalg.norm(air - ref) / np.linalg.norm(ref) < 0.15
        assert np.linalg.norm(dielectric - air) / np.linalg.norm(air) > 0.04


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the optional DGTD mesher")
def test_opaque_pec_hole_in_gmsh_volume(tmp_path):
    geo = tmp_path / "hollow.geo"
    geo.write_text(
        """
        SetFactory("OpenCASCADE");
        Box(1) = {36,36,36,12,12,12};
        Box(2) = {39,39,39,6,6,6};
        air() = BooleanDifference{ Volume{1}; Delete; }{ Volume{2}; Delete; };
        metal_sides() = Surface In BoundingBox{38.999,38.999,38.999,45.001,45.001,45.001};
        box_sides() = Surface In BoundingBox{35.999,35.999,35.999,48.001,48.001,48.001};
        box_sides() -= metal_sides();
        Physical Volume("core") = {air()};
        Physical Surface("yee") = {box_sides()};
        Physical Surface("coating") = {metal_sides()};
        Mesh.MeshSizeMin = 6;
        Mesh.MeshSizeMax = 6;
        """
    )
    exterior, inside_metal = _run(tmp_path / "hole", geo, wall="pec", iterations=65)
    reference, inside_air = _run(tmp_path / "baseline", None, iterations=65)
    assert np.max(np.abs(inside_air)) > 1e-6
    np.testing.assert_array_equal(inside_metal, 0)
    assert np.linalg.norm(exterior - reference) > 0.01 * np.linalg.norm(reference)


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the optional DGTD mesher")
def test_p4_refining_hsg_cpu_cuda(tmp_path, gpu_device):
    geo = tmp_path / "box.geo"
    geo.write_text(BOX)
    options = dict(p=4, ratio=3, material="glass", iterations=45)
    cpu = _run(tmp_path / "cpu", geo, **options)
    gpu = _run(tmp_path / "cuda", geo, gpu=gpu_device, **options)
    for expected, actual in zip(cpu, gpu):
        assert np.max(np.abs(expected)) > 1e-6
        np.testing.assert_allclose(
            actual, expected, rtol=1e-8, atol=1e-10 * np.max(np.abs(expected))
        )


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the optional DGTD mesher")
def test_gmsh_matching_faces_and_geometry_only_roundtrip(tmp_path):
    geo = tmp_path / "sheet.geo"
    geo.write_text(SHEET)
    result = _run(tmp_path / "mesh", geo, wall="pmc", match_yee=True, geometry_only=True)
    assert result.is_file()
    _run(tmp_path / "mesh_solve", result, wall="pmc", match_yee=True, iterations=3)
    with h5py.File(tmp_path / "mesh_solve.h5") as h5:
        group = h5["subgrids/fine/dgtd"]
        names = list(group["tri_names"].asstr()[:])
        triangles = group["tri"][...][group["tri_group"][:] == names.index("yee")]
        assert len(triangles) == 6 * 4 * 4 * 2
        coords = group["vertices"][...][triangles] / 0.003
        np.testing.assert_allclose(coords, np.rint(coords), rtol=0, atol=1e-12)
        assert np.max(np.ptp(coords, axis=1)) < 1 + 1e-12


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the optional DGTD mesher")
def test_two_sided_fitted_copper_cpu_cuda_and_reused_mesh(tmp_path, gpu_device):
    geo = tmp_path / "sheet.geo"
    geo.write_text(SHEET)
    options = dict(wall="copper", iterations=60, p=2)
    cpu = _run(tmp_path / "cpu", geo, **options)
    cuda = _run(tmp_path / "gpu", geo, gpu=gpu_device, n=2, **options)
    for expected, actual in zip(cpu, cuda):
        assert np.max(np.abs(expected)) > 1e-6
        np.testing.assert_allclose(
            actual, expected, rtol=1e-8, atol=1e-10 * np.max(np.abs(expected))
        )
