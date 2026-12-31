"""Current distribution on Yee edges in the tagged volume feed experiment."""

import numpy as np
import pytest

from gprMax.terminal_geometry import gap_weights

NAMES = ("untagged", "board", "feed")


def test_single_voxel_has_four_equal_axial_edges():
    tags = np.zeros((3, 4, 5), dtype=np.uint8)
    tags[2, 3, 4] = 2
    indices, weights, span = gap_weights(tags, NAMES, "feed", "z")

    assert span == 1
    assert set(map(tuple, indices)) == {(2, 3, 4), (3, 3, 4), (2, 4, 4), (3, 4, 4)}
    np.testing.assert_array_equal(weights, np.full(4, 0.25))


def test_shared_edges_accumulate_once():
    tags = np.zeros((4, 4, 3), dtype=np.uint8)
    tags[1:3, 1:3, 1] = 2
    indices, weights, span = gap_weights(tags, NAMES, "feed", "z")

    # One, two and four voxels contribute at corners, sides and the centre.
    assert span == 1 and len(indices) == 9
    current = np.zeros((5, 5, 3))
    current[tuple(indices.T)] = weights
    expected = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16
    np.testing.assert_array_equal(current[1:4, 1:4, 1], expected)


@pytest.mark.parametrize(
    "polarisation,axes", [("x", (0, 1, 2)), ("y", (1, 0, 2)), ("z", (2, 0, 1))]
)
def test_asymmetric_prism_conserves_current_at_every_node(polarisation, axes):
    tags = np.ones((7, 8, 10), dtype=np.uint8)
    # In axial, transverse, transverse order, extrude an offset L over four layers.
    local = tags.transpose(axes)
    local[1:5, 2:5, 3] = 2
    local[1:5, 4, 4] = 2
    indices, weights, span = gap_weights(tags, NAMES, "feed", polarisation)

    section = np.array([[1, 1, 0], [2, 2, 0], [2, 3, 1], [1, 2, 1]]) / 16
    assert span == 4 and len(indices) == span * np.count_nonzero(section)
    axial, u, v = indices[:, axes].T
    for layer in range(1, 5):
        selected = axial == layer
        assert weights[selected].sum() == 1
        current = np.zeros(np.add(local.shape[1:], 1))
        current[u[selected], v[selected]] = weights[selected]
        np.testing.assert_array_equal(current[2:6, 3:6], section)

    # Sum outgoing minus incoming current at every vertex. Only the two
    # terminal faces may have a net current, with opposite signs.
    divergence = np.zeros(np.add(tags.shape, 1))
    ends = indices.copy()
    ends[:, axes[0]] += 1
    np.add.at(divergence, tuple(indices.T), weights)
    np.add.at(divergence, tuple(ends.T), -weights)
    expected = np.zeros(np.add(local.shape, 1))
    expected[1, 2:6, 3:6] = section
    expected[5, 2:6, 3:6] = -section
    np.testing.assert_array_equal(divergence.transpose(axes), expected)


@pytest.mark.parametrize("gap", ["missing", "untagged"])
def test_gap_must_name_a_registered_tag(gap):
    with pytest.raises(ValueError, match="Missing feed tag"):
        gap_weights(np.zeros((2, 3, 4), dtype=np.uint8), NAMES, gap, "z")


def test_empty_tag():
    with pytest.raises(ValueError, match="No occupied feed voxels"):
        gap_weights(np.ones((2, 3, 4), dtype=np.uint8), NAMES, "feed", "z")


@pytest.mark.parametrize(
    "voxels",
    [
        pytest.param([(0, 0, 0), (0, 2, 0)], id="disconnected"),
        pytest.param([(0, 0, 0), (1, 1, 0)], id="diagonal-contact"),
        pytest.param([(0, 0, 0), (0, 0, 2)], id="missing-layer"),
        pytest.param([(0, 0, 0), (0, 0, 1), (1, 0, 1)], id="widening"),
        pytest.param([(0, 0, 0), (1, 0, 0), (1, 0, 1), (2, 0, 1)], id="shifted"),
    ],
)
def test_gap_requires_connected_constant_cross_section(voxels):
    tags = np.zeros((3, 3, 3), dtype=np.uint8)
    tags[tuple(np.array(voxels).T)] = 2
    with pytest.raises(ValueError, match="connected constant cross section"):
        gap_weights(tags, NAMES, "feed", "z")
