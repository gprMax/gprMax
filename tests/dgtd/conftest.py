"""Common hardware probes for DGTD tests."""

import pytest


@pytest.fixture
def metal_dgtd_device():
    metal = pytest.importorskip("Metal")
    device = metal.MTLCreateSystemDefaultDevice()
    if device is None:
        pytest.skip("No Apple Metal device available")
    return device
