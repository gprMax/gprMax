"""Metal must use the DGTD interface masses only for the two bulk curls."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from gprMax import config
from gprMax.grid import metal_grid
from gprMax.updates import metal_updates


@pytest.mark.unit
@pytest.mark.parametrize("matched", [False, True])
def test_metal_bulk_tables_and_id_buffers(monkeypatch, matched):
    metal = Mock()
    monkeypatch.setattr(metal_grid, "import_module", lambda name: metal)
    monkeypatch.setattr(metal_updates, "import_module", lambda name: metal)
    monkeypatch.setattr(config, "sim_config", SimpleNamespace(dtypes={"C_float_or_double": "float"}))
    grid = metal_grid.MetalGrid()
    grid.size[:] = 2
    grid.symmetry_boundaries["x0"] = "pmc"
    grid.ID = np.zeros((6, 3, 3, 3), dtype=np.uint32)
    for component in grid.IDlookup:
        setattr(grid, component, np.zeros((3, 3, 3), dtype=np.float32))
    grid.updatecoeffsE = np.ones((1, 5), dtype=np.float32)
    grid.updatecoeffsH = np.ones((1, 5), dtype=np.float32)
    bulk = grid
    if matched:
        # Keep the physical row first, as in YeeStorage.host_table.
        bulk = SimpleNamespace(
            ID=grid.ID.copy(),
            updatecoeffsE=np.array([[1] * 5, [1, 0.75, 0.75, 0.75, 0]], dtype=np.float32),
            updatecoeffsH=np.array([[1] * 5, [1, 1.25, 1.25, 1.25, 0]], dtype=np.float32),
        )
        bulk.ID[:, 1, 1, 1] = 1
        storage = Mock()
        storage.bulk.return_value = bulk
        grid.dgtd_geometry = SimpleNamespace(link=SimpleNamespace(storage=storage))

    device = Mock()
    device.newLibraryWithSource_options_error_.return_value = (Mock(), None)
    device.newComputePipelineStateWithFunction_error_.return_value = (Mock(), None)
    device.newBufferWithBytes_length_options_.side_effect = lambda array, size, mode: array
    queue = Mock()
    magnetic, electric, pmc = Mock(), Mock(), Mock()
    queue.commandBuffer.side_effect = [magnetic, electric, pmc]
    updates = metal_updates.MetalUpdates(grid, shared=SimpleNamespace(dev=device, cmdqueue=queue))
    updates.update_magnetic()
    updates.update_electric_a()
    updates.update_symmetry_boundaries_electric()

    for command in (magnetic, electric):
        encoder = command.computeCommandEncoder.return_value
        ids, offset, index = encoder.setBuffer_offset_atIndex_.call_args_list[0].args
        assert (offset, index) == (0, 3)
        assert ids is bulk.ID
    pmc_encoder = pmc.computeCommandEncoder.return_value
    assert pmc_encoder.setBuffer_offset_atIndex_.call_args_list[0].args[0] is grid.ID
    assert grid.ID_dev is grid.ID
    assert grid.updatecoeffsE_dev is grid.updatecoeffsE
    assert grid.updatecoeffsH_dev is grid.updatecoeffsH
    length = 10 if matched else 5
    assert f"constant float updatecoeffsE[{length}]" in updates.knl_common
    assert f"constant float updatecoeffsH[{length}]" in updates.knl_common
    if matched:
        storage.bulk.assert_called_once_with(grid, grid.dgtd_geometry.link)
        assert "0.75," in updates.knl_common
        assert "1.25," in updates.knl_common
