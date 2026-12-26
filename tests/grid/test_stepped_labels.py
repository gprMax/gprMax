"""Names of stepped sources and receivers must follow their position (issue #973)."""

import numpy as np
import pytest

from gprMax.grid.fdtd_grid import FDTDGrid

pytestmark = pytest.mark.unit


class _Item:
    def __init__(self, coord, ID, **attrs):
        self.coord = np.array(coord, dtype=np.int32)
        self.ID = ID
        self.__dict__.update(attrs)


def _grid(srcsteps, rxsteps, sources=(), rxs=()):
    grid = FDTDGrid.__new__(FDTDGrid)
    grid.srcsteps = np.array(srcsteps, dtype=np.int32)
    grid.rxsteps = np.array(rxsteps, dtype=np.int32)
    grid.hertziandipoles = list(sources)
    grid.magneticdipoles = []
    grid.rxs = list(rxs)
    return grid


def test_generated_names_follow_position_and_user_names_are_kept():
    source = _Item((14, 8, 10), "old")
    generated = _Item((12, 10, 10), "old", name_kind="generated")
    named = _Item((13, 10, 10), "probe", name_kind="user")
    port = _Item((5, 5, 5), "port", name_kind="generated", source_bound=True)

    _grid((4, 0, 0), (4, 0, 0), [source], [generated, named, port]).refresh_stepped_labels()

    assert source.ID == "_Item(14,8,10)"
    assert generated.ID == "_Item(12,10,10)"
    assert named.ID == "probe"
    assert port.ID == "port"


def test_names_are_untouched_without_steps():
    # Subgrids are never stepped and their names are not built from local indices
    source = _Item((40, 40, 40), "static name")
    receiver = _Item((41, 40, 40), "static name", name_kind="generated")

    _grid((0, 0, 0), (0, 0, 0), [source], [receiver]).refresh_stepped_labels()

    assert source.ID == "static name"
    assert receiver.ID == "static name"
