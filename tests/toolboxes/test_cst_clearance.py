"""Expanded open CST boundaries and the physical DGTD box inside the PML."""

from pathlib import Path

import numpy as np
import pytest
from scipy.constants import c

from gprMax.toolboxes.cst import build_scene
from gprMax.toolboxes.cst.project import FACES, parse_project


def _dipole(spaces=(), *, unit="mm", boundary="", reset=""):
    path = Path(__file__).resolve().parents[2] / "testing/other_codes/cst/dgtd/dipole_face.txt"
    history = path.read_text(encoding="utf-8").replace('.Geometry "mm"', f'.Geometry "{unit}"')
    extra = [f' .{face}Space "{size}"' for face, size in zip(FACES, spaces)]
    history = history.replace(' .Mue "1"', "\n".join([' .Mue "1"', *extra]))
    history = history.replace("With Boundary", reset + "With Boundary\n" + boundary)
    return parse_project(
        {"pad": 3.0},
        {
            "general": {
                "length": unit,
                "frequency": {"unit": "GHz", "minimum": 2, "maximum": 3},
            },
            "history": [{"type": "vba", "code": history.splitlines()}],
        },
    )


def _domain(model, **options):
    with pytest.warns(UserWarning, match="face ports"):
        return build_scene(model, pml=0.012, **options).dgtd_domain


@pytest.mark.parametrize(
    "space,extent_mm",
    [
        (0, (31.9792461, 31.9792461, 54.9792442)),
        (29.9792458, (31.9792461, 31.9792461, 54.9792442)),
        (59.9584916, (61.9584923, 61.9584923, 84.9584885)),
        (89.9377374, (91.9377365, 91.9377365, 114.937737)),
    ],
)
def test_dipole_expanded_open_domain(space, extent_mm):
    # SimulationDomain in the CST 2024.5 model.gex files at 1/4, 1/2 and 3/4 wavelength.
    domain = _domain(_dipole([space] * 6))
    expected = np.array(extent_mm) * 1e-3 + 0.012
    np.testing.assert_allclose(domain.p1, -expected, atol=4e-9, rtol=0)
    np.testing.assert_allclose(domain.p2, expected, atol=4e-9, rtol=0)
    base = _domain(_dipole())
    assert domain.solids == base.solids
    assert domain.mesh.max_size == base.mesh.max_size == c / 2.5e9 / 4 / 3


def test_manual_clearance_uses_saved_units_and_parameters():
    model = _dipole(["2*pad"] * 6, unit="cm", boundary=' .MinimumDistancePerWavelength "2"')
    domain = _domain(model)
    np.testing.assert_allclose(domain.p2, np.array([0.02, 0.02, 0.25]) + 0.06 + 0.012)
    assert domain.mesh.max_size == c / 2.5e9 / 2 / 3
    assert _domain(model, max_size=0.003).mesh.max_size == 0.003


def test_background_reset_clears_earlier_spacing():
    reset = 'With Background\n .XminSpace "80"\n .ResetBackground\n .Type "Normal"\nEnd With\n'
    model = _dipole([60] * 6, reset=reset)
    np.testing.assert_allclose(_domain(model).p2, _domain(_dipole()).p2)


@pytest.mark.parametrize(
    "spaces",
    [[60] * 5, [60] * 5 + [61], [0] + [60] * 5, [-60] * 6, [29.9792457] * 6],
)
def test_reject_partial_asymmetric_or_small_clearance(spaces):
    with pytest.raises(ValueError, match="uniform on all six faces"):
        _domain(_dipole(spaces))


@pytest.mark.parametrize(
    "option",
    [
        '.MinimumDistanceType "Absolute"',
        '.MinimumDistanceReferenceFrequencyType "User"',
        '.MinimumDistanceReferenceFrequencyType "Centernmonitors"',
        '.MinimumDistanceAtCenterFrequency "False"',
    ],
)
def test_reject_other_automatic_clearance_rules(option):
    with pytest.raises(ValueError, match="band-centre"):
        _domain(_dipole([60] * 6, boundary=option))
