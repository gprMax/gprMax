"""Mirror and rotation characters on unstructured Maxwell port cuts."""

import numpy as np
import pytest
from scipy.constants import epsilon_0, mu_0
from scipy.spatial import cKDTree

from gprMax.dgtd.reference import Simplex
from gprMax.dgtd.vector_modes import ApertureFEM
from tests.dgtd.test_dgtd_vector_modes import rectangle


def fan(n):
    angle = 0.17 + 2 * np.pi * np.arange(n) / n
    xy = np.vstack(([0, 0], 0.012 * np.stack((np.cos(angle), np.sin(angle)), axis=1)))
    tri = np.column_stack((np.zeros(n, int), 1 + np.arange(n), 1 + (np.arange(n) + 1) % n))
    return xy, tri


def port(xy, tri, eps_z, symmetry="auto", order=2, geometry=None):
    eps = np.full((len(tri), 3), epsilon_0)
    eps[:, 2] *= eps_z
    medium = np.tile([1 / epsilon_0, 1 / mu_0, 0, 0, np.sqrt(mu_0 / epsilon_0)], (len(tri), 1))
    return ApertureFEM(
        xy,
        tri,
        medium,
        Simplex(order, 2).nodes,
        order=order,
        geometry=geometry,
        symmetry=symmetry,
        frequency_tensors=lambda hz: (eps, np.full_like(eps, mu_0)),
    )


def transformed_samples(fem, frame, matrix):
    """Independently map triangles by centroid and trace nodes by position."""
    xy = fem.port_xy - fem.symmetry.center
    centers = xy.mean(axis=1)
    distance, other = cKDTree(centers).query(centers @ matrix)
    assert distance.max() < 1e-12
    delta = (xy @ matrix)[:, :, None] - xy[other, None, :]
    distance = np.linalg.norm(delta, axis=-1)
    assert distance.min(axis=-1).max() < 1e-12
    local = distance.argmin(axis=-1)
    for field, axial_vector in zip(frame.fields(), (False, True, False, True)):
        result = field[:, other[:, None], local]
        if field.shape[-1] == 2:
            result = result @ matrix.T
        if axial_vector:
            result *= np.linalg.det(matrix)
        yield field, result


def rotation(theta):
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


@pytest.mark.parametrize("requested", ["auto", "Cs"])
def test_one_oblique_mirror_separates_accidentally_repeated_te_modes(requested):
    # Only epsilon_zz changes across the centre. The transverse TE pair is
    # still repeated, but the material preserves just one mirror, tilted 30°.
    mesh = rectangle(6, 6, square=True)
    tri = mesh.tri
    xy = mesh.symmetry.xy * mesh.length
    turn = rotation(np.pi / 6)
    fem = port(xy @ turn.T, tri, 1 + 0.5 * (xy[tri, 0].mean(axis=1) < 0), requested)
    mirror = turn @ np.diag([1.0, -1.0]) @ turn.T
    previous = None
    for hz in (12e9, 12.1e9):
        raw = fem.solve(hz, 4)
        beta = raw.beta.copy()
        frame = fem.track(raw, previous)
        assert frame.aperture_group.name == frame.mesh_group.name == "Cs"
        assert frame.aperture_group.mirror_angle == pytest.approx(np.pi / 6)
        np.testing.assert_array_equal(frame.mirror_parity[:2], [1, -1])
        for field, reflected in transformed_samples(fem, frame, mirror):
            # Ez vanishes for this pair; scale its roundoff by transverse E.
            scale = np.max(abs(frame.electric[:2]))
            np.testing.assert_allclose(
                reflected[:2],
                field[:2] * np.array([1, -1])[:, None, None, None],
                atol=1e-12 * scale,
            )
        np.testing.assert_allclose(frame.beta[:2], beta[:2], rtol=1e-12)
        assert frame.channel_residual[:2].max() < 1e-10
        assert frame.divergence[:2].max() < 1e-10
        previous = frame
    # Both integrated E directions exist here, but they belong to two Cs singlets.
    with pytest.raises(ValueError, match="mode_polarizations.*Cs"):
        fem.track(fem.solve(12e9, 4), mode_polarizations="x")


@pytest.mark.parametrize("symmetry", [None, "C1", "Cs", "C2", "C2v"])
def test_declaring_an_accidental_pair_cannot_enable_polarization(symmetry):
    fem = port(*fan(8), 1.0, symmetry)
    raw = fem.solve(14e9, 3)
    np.testing.assert_allclose(raw.beta[0], raw.beta[1], rtol=1e-12)
    with pytest.raises(ValueError, match="mode_polarizations"):
        fem.track(raw, degenerate=(1, 2), mode_polarizations="x")


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7, 12])
@pytest.mark.parametrize("mirror", [False, True])
def test_finite_group_detection_and_explicit_subgroups(n, mirror):
    # Three distinct tensor values per sector break every reflection while
    # preserving rotations. The uniform fan has all 3n mirrors.
    xy, tri = fan(3 * n)
    pattern = 1.0 if mirror else np.tile([1.0, 1.2, 1.4], n)
    name = f"C{3 * n}v" if mirror else f"C{n}"
    for requested, expected in (("auto", name), (f"C{n}", f"C{n}"), ("C1", "C1")):
        fem = port(xy, tri, pattern, requested, order=1)
        eps, mu = fem.frequency_tensors(14e9)
        fem.symmetry.check(eps / epsilon_0, mu / mu_0)
        assert fem.symmetry.aperture.name == expected
        assert fem.symmetry.mesh_group.name == expected
    if not mirror:
        with pytest.raises(ValueError, match="material"):
            port(xy, tri, pattern, f"C{n}v").solve(14e9, 2)


def test_cyclic_doublet_has_conjugate_rotation_characters():
    xy, tri = fan(15)
    fem = port(xy, tri, np.tile([1.0, 1.2, 1.4], 5))
    frame = fem.track(fem.solve(14e9, 4))
    assert frame.aperture_group.name == "C5"
    assert set(frame.angular_index[:2]) == {1, 4}
    assert not frame.mirror_parity.any()
    angle = 2 * np.pi / 5
    characters = np.exp(1j * angle * frame.angular_index[:2])
    for field, rotated in transformed_samples(fem, frame, rotation(angle)):
        np.testing.assert_allclose(
            rotated[:2],
            field[:2] * characters[:, None, None, None],
            atol=1e-12 * np.max(abs(frame.electric[:2])),
        )
    assert frame.channel_residual[:2].max() < 1e-10


@pytest.mark.parametrize("gap", [1e-5, 2.0])
@pytest.mark.parametrize("cyclic", [True, False])
def test_transverse_vector_pair_can_be_oriented_in_a_wide_or_narrow_window(gap, cyclic):
    eps = np.tile([1.0, 1.2, 1.4], 5) if cyclic else 1.0
    fem = port(*fan(15), eps)
    frame = fem.track(
        fem.solve(14e9, 3), gap=gap, mode_polarizations=(3, 4, 0), requested_modes=(1,)
    )
    assert frame.aperture_group.name == ("C5" if cyclic else "C15v")
    moments = (fem.mass @ frame.electric[:2]).sum(axis=(1, 2))
    moments /= np.linalg.norm(moments, axis=1, keepdims=True)
    np.testing.assert_allclose(moments, [[0.6, 0.8], [-0.8, 0.6]], atol=1e-11)
    assert frame.channel_residual[:2].max() < 1e-10


@pytest.mark.parametrize("cyclic", [True, False])
def test_polarization_requires_symmetric_magnetic_fields_too(cyclic):
    eps = np.tile([1.0, 1.2, 1.4], 5) if cyclic else 1.0
    fem = port(*fan(15), eps)
    raw = fem.solve(14e9, 3)
    # Transverse E passes both the harmonic and moment checks. Break the
    # rotation action on the longitudinal H samples in just one triangle.
    raw.longitudinal_h[0, 0] *= -1
    with pytest.raises(ValueError, match="mode_polarizations.*field"):
        fem.track(raw, mode_polarizations="y")


def test_polarization_distinguishes_higher_harmonics_and_zero_mean_vector_pairs():
    fem = port(*fan(7), 1.0)
    frame = fem.track(fem.solve(26e9, 9))
    np.testing.assert_array_equal(frame.angular_index[[3, 4, 6, 7]], [2, 2, 1, 1])
    with pytest.raises(ValueError, match="mode_polarizations.*E1"):
        fem.track(fem.solve(26e9, 9), degenerate=(4, 5), mode_polarizations="x")
    with pytest.raises(ValueError, match="electric moments"):
        fem.track(fem.solve(26e9, 9), requested_modes=(7, 8), mode_polarizations="x")


@pytest.mark.parametrize("q,p", [(2, 1), (3, 2), (3, 4)])
def test_all_geometry_nodes_determine_mirrors_independently_of_field_order(q, p):
    xy, tri = fan(5)
    ref = Simplex(q, 2)
    geometry = ref.nodes @ xy[tri]
    rim = (ref.nodes[:, 0] == 0) & (ref.nodes[:, 1] > 0) & (ref.nodes[:, 2] > 0)
    geometry[0, rim] *= 1.05
    fem = port(xy, tri, 1.0, geometry=geometry, order=p)
    eps, mu = fem.frequency_tensors(14e9)
    fem.symmetry.check(eps / epsilon_0, mu / mu_0)
    assert fem.symmetry.aperture.name == fem.symmetry.mesh_group.name == "Cs"
    np.testing.assert_allclose(fem.geometry * fem.length + xy.min(axis=0), geometry, atol=1e-16)
    if q == 3:
        geometry[0, np.flatnonzero(rim)[0]] *= 1.02
        fem = port(xy, tri, 1.0, geometry=geometry, order=p)
        fem.symmetry.check(eps / epsilon_0, mu / mu_0)
        assert fem.symmetry.aperture.name == "C1"


def test_cs_labels_close_distinct_roots_without_mixing():
    mesh = rectangle(6, 6, square=True)
    xy = mesh.symmetry.xy * mesh.length
    fem = port(xy, mesh.tri, 1 + 0.5 * (xy[mesh.tri, 0].mean(axis=1) < 0))
    eps, _ = fem.frequency_tensors(12e9)
    eps[:, 0] *= 1.00001
    frame = fem.track(fem.solve(12e9, 4))
    assert frame.aperture_group.name == "Cs"
    assert 1e-12 < frame.gap[0] < 1e-5
    assert (0, 1) not in frame.groups
    assert set(frame.mirror_parity[:2]) == {1, -1}
    np.testing.assert_array_equal(frame.transform[:2, :2], np.diag(frame.transform.diagonal()[:2]))


def test_dihedral_doublet_and_requested_linear_polarizations():
    xy, tri = fan(7)
    fem = port(xy, tri, 1.0)
    for explicit in (False, True):
        frame = fem.track(fem.solve(14e9, 4), mode_polarizations="x" if explicit else None)
        assert frame.aperture_group.name == "C7v"
        np.testing.assert_array_equal(frame.angular_index[:2], [1, 1])
        if explicit:
            # Lab x and y are oblique to every reflection axis of this fan.
            np.testing.assert_array_equal(frame.mirror_parity[:2], [0, 0])
        else:
            np.testing.assert_array_equal(frame.mirror_parity[:2], [1, -1])
            axis = rotation(frame.aperture_group.mirror_angle)
            mirror = axis @ np.diag([1.0, -1.0]) @ axis.T
            for field, reflected in transformed_samples(fem, frame, mirror):
                np.testing.assert_allclose(
                    reflected[:2],
                    field[:2] * np.array([1, -1])[:, None, None, None],
                    atol=1e-12 * np.max(abs(frame.electric[:2])),
                )


def test_chiral_triangulation_keeps_physical_mirrors():
    xy, tri = fan(5)
    centers = len(xy) + np.arange(len(tri))
    xy = np.vstack((xy, [0.3, 0.2, 0.5] @ xy[tri]))
    tri = np.concatenate(
        [np.column_stack((tri[:, i], tri[:, (i + 1) % 3], centers)) for i in range(3)]
    )
    fem = port(xy, tri, 1.0)
    frame = fem.track(fem.solve(14e9, 3))
    assert frame.aperture_group.name == "C5v" and frame.mesh_group.name == "C5"
    np.testing.assert_array_equal(frame.angular_index[:2], [1, 1])
    np.testing.assert_array_equal(frame.mirror_parity[:2], [0, 0])


def test_wide_search_window_keeps_exact_pair_separate_from_neighbor():
    xy, tri = fan(15)
    fem = port(xy, tri, np.tile([1.0, 1.2, 1.4], 5))
    frame = fem.track(fem.solve(14e9, 3), gap=2)
    assert frame.groups == ((0, 1),)
    assert set(frame.angular_index[:2]) == {1, 4}
    assert frame.transform[2, :2].tolist() == [0, 0]


def test_repeated_root_with_two_odd_copies():
    # Two identical guides side by side. Reflection in their common horizontal
    # midline preserves each guide and reverses both TE10 electric fields.
    guide = rectangle(4, 2)
    xy = guide.symmetry.xy * guide.length
    tri = np.concatenate((guide.tri, guide.tri + len(xy)))
    fem = port(np.vstack((xy, xy + [0.04, 0])), tri, 1.0, "Cs")
    frame = fem.track(fem.solve(10e9, 3))
    assert (0, 1) in frame.groups
    np.testing.assert_array_equal(frame.mirror_parity[:2], [-1, -1])
    assert frame.aperture_group.mirror_angle == pytest.approx(0, abs=1e-12)


def test_single_outermost_vertex_still_admits_a_mirror():
    xy = np.array([[0, 0.02], [-0.005, 0], [0.005, 0]])
    tri = np.array([[0, 1, 2]])
    fem = port(xy, tri, 1.0)
    eps, mu = fem.frequency_tensors(14e9)
    fem.symmetry.check(eps / epsilon_0, mu / mu_0)
    assert fem.symmetry.aperture.name == "Cs"
    assert abs(fem.symmetry.aperture.mirror_angle) == pytest.approx(np.pi / 2)
