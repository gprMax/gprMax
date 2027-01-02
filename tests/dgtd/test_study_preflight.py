"""Check scene and drive selection before dispatching a DGTD solve."""

from types import SimpleNamespace

import numpy as np
import pytest

import gprMax as g
from gprMax import config, mpi_support
from gprMax.contexts import Context, MPIContext
from gprMax.dgtd import distributed, standalone
from gprMax.dgtd.study import bind_case
from gprMax.gprMax import args_defaults


@pytest.mark.parametrize("context_type", [Context, MPIContext])
@pytest.mark.parametrize("fixed", [True, False])
def test_restart_selects_scene_owning_mesh(monkeypatch, tmp_path, context_type, fixed):
    scenes = [g.Scene(), g.Scene()]
    for scene in scenes:
        scene.add(g.DGTDDomain())
    args = SimpleNamespace(**args_defaults)
    args.i, args.n = 3, 3 if fixed else 2
    args.scenes, args.geometry_fixed = scenes, fixed
    args.outputfile = tmp_path / "run"
    args.hide_progress_bars = True
    if context_type is MPIContext:
        args.mpi = (np.int64(1), 1, 1)
        world = SimpleNamespace(rank=0, size=1, Split=lambda color, key: object())
        monkeypatch.setattr(
            mpi_support, "require_mpi", lambda feature: SimpleNamespace(COMM_WORLD=world)
        )
    monkeypatch.setattr(config, "get_host_info", dict)
    monkeypatch.setattr(config, "sim_config", config.SimulationConfig(args))
    calls, mesh = [], object()

    def record(scene, model, cached):
        calls.append((scene, model.model_num, cached))
        return mesh

    monkeypatch.setattr(standalone, "run_domain", record)
    monkeypatch.setattr(distributed, "run_case", lambda comm, *args: record(*args))
    context = context_type()
    for number in context.model_range:
        context._run_model(number)
    if fixed:
        assert calls == [(scenes[0], 2, None), (scenes[0], 3, mesh), (scenes[0], 4, mesh)]
    else:
        assert calls == [(scenes[0], 2, None), (scenes[1], 3, None)]


@pytest.mark.parametrize(
    "dims", [(0, 1, 1), (1, -1, 1), (1, 1), (1, 1, 1, 1), (1.5, 2, 1), (True, 1, 1)]
)
def test_bad_partition_rejected_before_mpi_split(monkeypatch, dims):
    sim = SimpleNamespace(mpi=dims, model_start=0, model_end=1)
    monkeypatch.setattr(config, "sim_config", sim)
    monkeypatch.setattr(
        mpi_support, "require_mpi", lambda feature: pytest.fail("unexpected MPI call")
    )
    with pytest.raises(ValueError, match="three positive integer counts"):
        MPIContext()


def test_eigenmode_study_rejects_frill_before_solve():
    scene = g.Scene()
    domain = g.DGTDDomain()
    domain.add(g.EigenmodePort(port=1, modes=1, direction="+", p1=(0, 0, 0), p2=(1, 1, 0)))
    excitation = g.EigenmodeExcitation(port=1, mode=1, waveform="auto")
    domain.add(excitation)
    domain.add(g.MagneticFrillSource((0.5, 0.5, 0), "z", 50, "pulse"))
    scene.add(domain)
    case = g.StudyCase("drive", [g.ObjectState(excitation, port=1, mode=1)])
    with pytest.raises(ValueError, match="sole excitation"):
        bind_case(g.EigenmodeStudy([case]), scene, domain.children, None, 0)


def test_eigenmode_study_checks_ports_on_all_patches():
    scene = g.Scene()
    drive = g.EigenmodeExcitation(port=1, mode=1)
    for number, name in enumerate(("feed", "other"), 1):
        patch = g.SubGridDGTD(id=name)
        patch.add(g.EigenmodePort(port=number, modes=1, direction="+", p1=(0, 0, 0), p2=(1, 1, 0)))
        if number == 1:
            patch.add(drive)
        scene.add(patch)
    study = g.EigenmodeStudy([g.StudyCase("drive", [g.ObjectState(drive, port=1, mode=1)])])
    with pytest.raises(ValueError, match="belong to one grid.*other"):
        study.bind_scene(scene)
