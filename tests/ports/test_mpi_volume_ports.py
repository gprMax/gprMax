"""Serial and distributed terminal ownership on the final voxel geometry."""

import importlib.util
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest


def _simulate(output, distributed):
    import gprMax as g

    scene = g.Scene()
    scene.add(g.OMPThreads(1))
    scene.add(g.Domain((0.032, 0.024, 0.024)))
    scene.add(g.Discretisation((0.001,) * 3))
    scene.add(g.TimeWindow(iterations=180))
    scene.add(g.PMLThickness(thickness=4))
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=15e9, id="pulse"))
    for index, name in enumerate(("hard", "resistor", "line", "network")):
        # All four terminals are on the second rank. The first column
        # touches the internal boundary and uses the magnetic halo.
        x = 0.016 if index % 2 == 0 else 0.020
        y = 0.007 + 0.003 * index
        scene.add(
            g.Box(
                p1=(x, y, 0.010),
                p2=(x + 0.002, y + 0.002, 0.013),
                material_id="free_space",
                tag=name,
            )
        )
        location = {"polarisation": "z", "gap": name}
        if name == "line":
            scene.add(g.TransmissionLine(**location, resistance=50, waveform_id="pulse"))
        elif name == "network":
            scene.add(g.RationalNetwork(id="model", conductance=1 / 50))
            scene.add(g.NetworkTerminal(**location, network_id="model", id="n"))
            scene.add(g.NetworkExcitation("n", "pulse"))
            scene.add(g.NetworkPort("n", reference_impedance=50))
        else:
            scene.add(
                g.VoltageSource(
                    **location, id=name, waveform_id="pulse", resistance=50 if index else 0
                )
            )
    scene.add(g.Rx(p1=(0.012, 0.012, 0.012), outputs=["Ez"]))
    g.run(
        scenes=[scene],
        outputfile=output,
        cpu_precision="double",
        hide_progress_bars=True,
        mpi=[2, 1, 1] if distributed else None,
    )


@pytest.mark.integration
def test_volume_ports_on_noncoordinator_rank(tmp_path):
    # The workers execute this file outside the checkout, without the tests package.
    from tests.ports.test_mpi_voltage_boundary_integration import _mpi_launcher, _run

    launcher = _mpi_launcher()
    if launcher is None or importlib.util.find_spec("mpi4py") is None:
        pytest.skip("requires mpi4py and an MPI launcher")
    script = str(Path(__file__).resolve())
    _run((sys.executable, script, "serial"), tmp_path)
    _run((launcher, "-n", "2", sys.executable, script, "distributed"), tmp_path)
    with h5py.File(tmp_path / "serial.h5") as serial, h5py.File(tmp_path / "distributed.h5") as mpi:
        assert {"hard", "resistor", "n"} <= serial["ports"].keys()
        assert "tl1" in serial["tls"]
        assert np.any(serial["rxs/rx1/Ez"][:])

        def compare(name, obj):
            other = mpi[name]
            for key in (
                "FeedArea",
                "FeedBounds",
                "Position",
                "GapLength",
                "P1",
                "P2",
                "GapVolumeGroup",
            ):
                if key in obj.attrs:
                    np.testing.assert_array_equal(other.attrs[key], obj.attrs[key])
            if isinstance(obj, h5py.Dataset) and obj.dtype.kind in "fc":
                np.testing.assert_allclose(other[()], obj[()], rtol=2e-12, atol=1e-12, err_msg=name)

        serial.visititems(compare)


if __name__ == "__main__":
    _simulate(Path(sys.argv[1]), sys.argv[1] == "distributed")
