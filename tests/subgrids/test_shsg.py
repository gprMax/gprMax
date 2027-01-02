"""Independent SHSG checks: coincident fields, not just equal peak amplitudes."""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax
from gprMax.toolboxes.Utilities.outputfiles_merge import merge_files

pytestmark = pytest.mark.integration

DL = 0.003
LOWER = np.array([11, 12, 11])
UPPER = np.array([17, 17, 18])


def point(indices):
    return tuple(float(x) * DL for x in indices)


def scene(size=(29, 29, 30), *, iterations=140, duration=None):
    model = gprMax.Scene()
    for item in (
        gprMax.Domain(p1=point(size)),
        gprMax.Discretisation(p1=(DL,) * 3),
        gprMax.PMLThickness(thickness=4),
        gprMax.OMPThreads(n=1),
        gprMax.TimeWindow(iterations=iterations) if duration is None else gprMax.TimeWindow(time=duration),
    ):
        model.add(item)
    return model


def add_grid(model, ratio=3, **kwargs):
    sg = gprMax.SubGridSHSG(p1=point(LOWER), p2=point(UPPER), ratio=ratio, id="box", **kwargs)
    model.add(sg)
    return sg


def dipole(target, position, axis, *, frequency=6e9):
    target.add(gprMax.Waveform(wave_type="ricker", amp=1, freq=frequency, id=axis))
    target.add(gprMax.HertzianDipole(p1=point(position), polarisation=axis, waveform_id=axis))


def solve(model, path, subgrid=True, **options):
    gprMax.run(
        scenes=[model],
        subgrid=subgrid,
        autotranslate=True,
        cpu_precision="double",
        outputfile=path,
        hide_progress_bars=True,
        log_level=40,
        **options,
    )
    return path.with_suffix(".h5")


def read_signals(group):
    return {
        (rx.attrs["Name"], field): rx[field][:]
        for rx in group.values()
        for field in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
    }


def overlap_model(switched):
    model = scene()
    fine = add_grid(model, 1) if switched else model
    dipole(model, (6, 13, 14), "y")
    dipole(fine, (14, 15, 13), "z")
    # Six off-axis receivers in the overlap, away from staggered boundaries.
    for axis in range(3):
        for side, edge in enumerate((LOWER[axis] - 2, UPPER[axis] + 1)):
            pos = [13, 14, 15]
            pos[axis] = edge
            for target in [model, fine] if switched else [model]:
                target.add(gprMax.Rx(p1=point(pos), id=f"face{axis}{side}"))
    return model


def test_both_grids_independently_recover_the_overlap(tmp_path):
    plain = solve(overlap_model(False), tmp_path / "uniform", subgrid=False)
    path = solve(overlap_model(True), tmp_path / "switched")
    with h5py.File(plain) as reference, h5py.File(path) as result:
        expected = read_signals(reference["rxs"])
        sg = result["subgrids/box"]
        assert sg.attrs["coupling_mode"] == "equal_resolution_shsg"
        assert sg.attrs["subgrid_pml_thickness"] == 0
        assert not sg.attrs["filter"]
        for group in (result["rxs"], sg["rxs"]):
            actual = read_signals(group)
            assert actual.keys() == expected.keys()
            for key, signal in expected.items():
                scale = max(np.max(abs(x)) for (_, f), x in expected.items() if f == key[1])
                assert scale > 0
                np.testing.assert_allclose(actual[key], signal, atol=scale * 1e-12, rtol=0)


def test_main_receivers_only_preserve_coupling_for_merge(tmp_path):
    def simulate(name, grid_type, **options):
        model = scene(iterations=20)
        model.add(grid_type(p1=point(LOWER), p2=point(UPPER), ratio=3, id="box", **options))
        dipole(model, (6, 14, 14), "y")
        model.add(gprMax.Rx(p1=point((22, 14, 14)), id="outside"))
        return solve(model, tmp_path / name)

    original = simulate("original", gprMax.SubGridSHSG)
    repeat = simulate("repeat", gprMax.SubGridSHSG)
    merged = merge_files([original, repeat], tmp_path / "same.h5")
    with h5py.File(merged) as result:
        assert result["rxs/rx1/Ey"].shape == (20, 2)
        grid = result["subgrids/box"]
        assert grid.attrs["nrx"] == 0
        for key in ("CellIndexOrigin", "nx_ny_nz"):
            np.testing.assert_array_equal(grid[f"trace_metadata/{key}"], [grid.attrs[key]] * 2)
        assert grid.attrs["coupling_mode"] == "refining_shsg"
        assert grid.attrs["coupling_time_alignment"] == "coincident_v1"
        np.testing.assert_array_equal(grid.attrs["shsg_fine_loss_EH"], [0.1, 0.1])

    hsg = simulate("ordinary", gprMax.SubGridHSG)
    lossless = simulate("lossless", gprMax.SubGridSHSG, fine_loss=(0, 0))
    for other, attribute in ((hsg, "coupling_mode"), (lossless, "shsg_fine_loss_EH")):
        with pytest.raises(ValueError, match=attribute):
            merge_files([original, other], tmp_path / "inconsistent.h5")

    # Older files have no time-alignment marker. They remain mutually
    # compatible but must not silently mix with synchronised runs.
    with h5py.File(repeat, "r+") as result:
        del result["subgrids/box"].attrs["coupling_time_alignment"]
    with pytest.raises(ValueError, match="coupling_time_alignment"):
        merge_files([original, repeat], tmp_path / "mixed.h5")
    with h5py.File(original, "r+") as result:
        del result["subgrids/box"].attrs["coupling_time_alignment"]
    merge_files([original, repeat], tmp_path / "legacy.h5")


@pytest.mark.parametrize("grid_type", [gprMax.SubGridHSG, gprMax.SubGridSHSG])
def test_moving_passive_grid_retains_per_trace_placement(tmp_path, grid_type):
    files, origins, sizes = [], [], []
    for shift, extra in ((0, 0), (2, 0), (0, 2)):
        model = scene(iterations=24)
        lower = LOWER + (shift, 0, 0)
        upper = UPPER + (shift + extra, 0, 0)
        model.add(grid_type(p1=point(lower), p2=point(upper), ratio=1, id="box"))
        dipole(model, (6, 14, 14), "y")
        model.add(gprMax.Rx(p1=point((23, 14, 14)), id="outside"))
        files.append(solve(model, tmp_path / f"scan{len(files)}"))
        with h5py.File(files[-1]) as output:
            attrs = output["subgrids/box"].attrs
            pad = attrs["is_os_sep"] + attrs["pml_separation"]
            origins.append(point(lower - pad))
            sizes.append(upper - lower + 2 * pad)
            np.testing.assert_allclose(attrs["CellIndexOrigin"], origins[-1])

    with h5py.File(merge_files(files, tmp_path / "scan.h5")) as merged:
        grid = merged["subgrids/box"]
        assert "nx_ny_nz" not in grid.attrs and "CellIndexOrigin" not in grid.attrs
        np.testing.assert_allclose(grid["trace_metadata/CellIndexOrigin"], origins)
        np.testing.assert_array_equal(grid["trace_metadata/nx_ny_nz"], sizes)
        for i, path in enumerate(files):
            with h5py.File(path) as original:
                np.testing.assert_array_equal(merged["rxs/rx1/Ey"][:, i], original["rxs/rx1/Ey"])


@pytest.mark.parametrize("grid_type", [gprMax.SubGridHSG, gprMax.SubGridSHSG])
def test_source_only_subgrid_keeps_excitation(tmp_path, grid_type):
    model = scene(iterations=20)
    fine = grid_type(p1=point(LOWER), p2=point(UPPER), ratio=3, id="box")
    model.add(fine)
    dipole(fine, (14, 14, 14), "z")
    model.add(gprMax.Rx(p1=point((22, 14, 14)), id="outside"))
    with h5py.File(solve(model, tmp_path / "source")) as result:
        grid = result["subgrids/box"]
        assert grid.attrs["nrx"] == 0
        assert grid.attrs["nsrc"] == 1
        assert grid["srcs/src1/excitation/samples"].shape == (60,)


@pytest.mark.parametrize("grid_type", [gprMax.SubGridHSG, gprMax.SubGridSHSG])
def test_transmit_and_receive_across_interface_on_native_clocks(tmp_path, grid_type):
    """Reciprocal transfer needs coincident Yee edges, moments and times."""
    ratio = 3

    def transfer(inward):
        model = scene(size=(32, 32, 32), iterations=180)
        fine = grid_type(p1=point(LOWER), p2=point(UPPER), ratio=ratio, id="fine")
        model.add(fine)
        outside = point((6, 14, 14))
        # The fine y-edge starts one fine cell later so its centre agrees
        # with the centre of the coarse y-edge.
        inside = point((14, 14 + 1 / ratio, 14))
        tx, rx = (model, fine) if inward else (fine, model)
        tx.add(gprMax.Waveform(wave_type="ricker", amp=1 if inward else ratio, freq=4e9, id="w"))
        tx.add(gprMax.HertzianDipole(p1=outside if inward else inside, polarisation="y", waveform_id="w"))
        rx.add(gprMax.Rx(p1=inside if inward else outside, id="probe"))
        with h5py.File(solve(model, tmp_path / str(inward))) as data:
            group = data["subgrids/fine"] if inward else data
            return group["rxs/rx1/Ey"][:]

    forward, reverse = transfer(True), transfer(False)
    # No fitted time shift. Starting the fine grid one step early gave
    # 11–14% mismatch here; residual interpolation errors are about 2–3%.
    assert np.linalg.norm(forward[::ratio] - reverse) < 0.04 * np.linalg.norm(reverse)


@pytest.mark.parametrize("grid_type", [gprMax.SubGridHSG, gprMax.SubGridSHSG])
def test_mixed_ratios_preserve_hard_start_and_final_samples(tmp_path, grid_type):
    """The last fine samples must agree with continuing for one main step."""
    def simulate(steps):
        model = scene(size=(50, 32, 32), iterations=steps)
        for r, x in ((3, 12), (5, 34)):
            fine = grid_type(p1=point((x, 12, 12)), p2=point((x + 5, 17, 17)), ratio=r, id=f"r{r}")
            model.add(fine)
            pos = point((x + 2, 14, 14))
            fine.add(gprMax.Waveform(wave_type="impulse", amp=1, freq=1e9, id="w"))
            fine.add(gprMax.VoltageSource(
                p1=pos, polarisation="z", waveform_id="w", resistance=0, start=0, stop=1e-13, id="feed"
            ))
            fine.add(gprMax.Rx(p1=pos, id="feed_rx"))
            fine.add(gprMax.Rx(p1=point((x, 14, 14)), id="boundary"))
        dipole(model, (24, 14, 14), "z")
        return solve(model, tmp_path / f"n{steps}")

    with h5py.File(simulate(28)) as short, h5py.File(simulate(29)) as long:
        for r in (3, 5):
            path = f"subgrids/r{r}/rxs"
            values = read_signals(short[path])
            reference = read_signals(long[path])
            assert values["feed_rx", "Ez"][0] == pytest.approx(-r / DL)
            assert values["feed_rx", "Ez"][1] != 0
            assert values["boundary", "Ez"][-1] != 0
            for key, signal in values.items():
                assert len(signal) == 28 * r
                np.testing.assert_array_equal(signal, reference[key][:len(signal)])


@pytest.mark.parametrize("grid_type", [gprMax.SubGridHSG, gprMax.SubGridSHSG])
@pytest.mark.parametrize("spacing,hard", [(0.001, True), (0.003, False)])
def test_default_drive_covers_all_refined_samples(tmp_path, grid_type, spacing, hard):
    """At 1 mm, sample 102 lies one ULP past the nominal 35-step main window."""
    def run(steps):
        model = gprMax.Scene()
        model.add(gprMax.Domain(p1=(29 * spacing,) * 3))
        model.add(gprMax.Discretisation(p1=(spacing,) * 3))
        model.add(gprMax.PMLThickness(thickness=4))
        model.add(gprMax.OMPThreads(n=1))
        model.add(gprMax.TimeWindow(iterations=steps))
        fine = grid_type(p1=tuple(LOWER * spacing), p2=tuple(UPPER * spacing), ratio=3, id="box")
        model.add(fine)
        fine.add(gprMax.Waveform(wave_type="contsine", freq=12e6 / spacing, amp=1, id="w"))
        pos = (14 * spacing,) * 3
        if hard:
            fine.add(gprMax.VoltageSource(p1=pos, resistance=0, polarisation="z", waveform_id="w"))
        else:
            fine.add(gprMax.HertzianDipole(p1=pos, polarisation="z", waveform_id="w"))
        fine.add(gprMax.Rx(p1=pos))
        with h5py.File(solve(model, tmp_path / f"drive{steps}")) as result:
            grid = result["subgrids/box"]
            return grid["srcs/src1/excitation/samples"][:], grid["rxs/rx1/Ez"][:]

    drive, field = run(35)
    long_drive, long_field = run(36)
    assert len(field) == 105 and abs(long_drive[104]) > 0.1
    np.testing.assert_array_equal(drive, long_drive[:len(drive)])
    np.testing.assert_array_equal(field, long_field[:len(field)])
    if hard:
        np.testing.assert_allclose(field[-3:], -drive[102:105] / (spacing / 3))


def test_explicit_stop_keeps_exact_fine_sample_boundary(tmp_path):
    """A seconds-based window must not widen an explicit stop by even one ULP."""
    def run(name, stops):
        model = scene(duration=1.92e-10)
        fine = add_grid(model)
        fine.add(gprMax.Waveform(wave_type="contsine", freq=4e9, amp=1, id="w"))
        for index, stop in enumerate(stops):
            window = {} if stop is None else {"start": 0, "stop": stop}
            fine.add(gprMax.VoltageSource(
                p1=point((13 + index, 14, 14)), polarisation="z",
                waveform_id="w", resistance=0, **window,
            ))
        return solve(model, tmp_path / name)

    with h5py.File(run("full", [None])) as output:
        grid = output["subgrids/box"]
        dt = grid.attrs["dt"]
        samples = grid["srcs/src1/excitation/samples"][:]
    index = len(samples) - 2
    assert abs(samples[index]) > 0.1 and abs(samples[-1]) > 0.1
    time = index * dt
    stops = [np.nextafter(time, 0), time, np.nextafter(time, np.inf)]
    with h5py.File(run("limited", stops)) as output:
        for number, last in enumerate((index - 1, index, index), start=1):
            actual = output[f"subgrids/box/srcs/src{number}/excitation/samples"][:]
            np.testing.assert_array_equal(actual[:last + 1], samples[:last + 1])
            np.testing.assert_array_equal(actual[last + 1:], 0)


def test_signal_between_two_independent_subgrids(tmp_path):
    paths = []
    for switched in (False, True):
        model = scene((43, 29, 30))
        for centre, name in ((12, "transmit"), (30, "receive")):
            owner = model
            if switched:
                owner = gprMax.SubGridSHSG(
                    p1=point((centre - 3, 11, 11)), p2=point((centre + 3, 17, 17)), ratio=1, id=name
                )
                model.add(owner)
            if name == "transmit":
                dipole(owner, (centre, 14, 14), "y")
            else:
                owner.add(gprMax.Rx(p1=point((centre, 14, 14)), id="far"))
        paths.append(solve(model, tmp_path / ("pair" if switched else "plain"), subgrid=switched))

    with h5py.File(paths[0]) as plain, h5py.File(paths[1]) as pair:
        ref = plain["rxs/rx1/Ey"][:]
        assert np.max(np.abs(ref)) > 0
        np.testing.assert_allclose(
            pair["subgrids/receive/rxs/rx1/Ey"][:], ref, rtol=0, atol=1e-12 * np.max(np.abs(ref))
        )


def test_refined_pulse_and_reused_geometry(tmp_path):
    model = scene()
    sg = add_grid(model)
    dipole(model, (6, 14, 14), "y")
    sg.add(gprMax.Rx(p1=point((14, 14 + 1 / 3, 14)), id="inside"))
    model.add(gprMax.Rx(p1=point((22, 14, 14)), id="outside"))
    solve(model, tmp_path / "reuse", n=2, geometry_fixed=True)
    uniform = scene()
    dipole(uniform, (6, 14, 14), "y")
    for x in (14, 22):
        uniform.add(gprMax.Rx(p1=point((x, 14, 14))))
    ref = solve(uniform, tmp_path / "coarse", subgrid=False)
    with h5py.File(ref) as reference, h5py.File(tmp_path / "reuse1.h5") as first, h5py.File(
        tmp_path / "reuse2.h5"
    ) as second:
        meta = first["subgrids/box"].attrs
        assert meta["coupling_mode"] == "refining_shsg"
        assert meta["filter"] and meta["subgrid_pml_thickness"] == 0
        np.testing.assert_array_equal(meta["shsg_main_loss_EH"], [0, 0.0375])
        np.testing.assert_array_equal(meta["shsg_fine_loss_EH"], [0.1, 0.1])
        # Co-locate the y edges and compare at main-grid times. No fitting.
        for index, group, stride in [(1, "subgrids/box/rxs", 3), (2, "rxs", 1)]:
            path = f"{group}/rx1/Ey"
            np.testing.assert_array_equal(first[path][:], second[path][:])
            expected = reference[f"rxs/rx{index}/Ey"][:]
            assert np.linalg.norm(expected) > 0
            error = np.linalg.norm(first[path][::stride] - expected) / np.linalg.norm(expected)
            assert error < (0.15 if stride == 3 else 0.05)


@pytest.mark.parametrize(
    "case, match",
    [
        ("flat", "enclose a volume"),
        ("pml", "between the outer surface"),
        ("overlap", "overlapping coupling"),
        ("mixed", "one type of subgrid"),
        ("coarse material", "different .* materials"),
        ("fine material", "different .* materials"),
        ("source in overlap", "working region"),
        ("receiver in main core", "working region"),
    ],
)
def test_unsupported_coupling_is_rejected_before_solving(tmp_path, case, match):
    model = scene()
    if case in ("flat", "pml"):
        lower = [17, 12, 11] if case == "flat" else [8, 12, 11]
        model.add(gprMax.SubGridSHSG(p1=point(lower), p2=point(UPPER), id="bad"))
    else:
        sg = add_grid(model, ratio=1 if case.endswith("material") else 3)
        if case == "overlap":
            model.add(gprMax.SubGridSHSG(p1=point(LOWER), p2=point(UPPER), id="two"))
        elif case == "mixed":
            model.add(gprMax.SubGridHSG(p1=point(LOWER), p2=point(UPPER), id="other"))
        elif case.endswith("material"):
            owner = sg if case == "fine material" else model
            owner.add(gprMax.Box(p1=point(LOWER - 1), p2=point(LOWER + 1), material_id="pec"))
        elif case == "source in overlap":
            dipole(model, (10, 13, 14), "z")
        else:
            model.add(gprMax.Rx(p1=point((14, 14, 14))))
    with pytest.raises(ValueError, match=match):
        solve(model, tmp_path / "invalid")


@pytest.mark.parametrize("value", [True, 1, -2, 2, 3.5])
def test_separation_is_whole_coarse_cells(value):
    with pytest.raises(ValueError, match="is_os_sep"):
        gprMax.SubGridSHSG(is_os_sep=value)


def test_shsg_rejects_inactive_hsg_controls():
    with pytest.raises(TypeError, match="subgrid_pml_thickness"):
        gprMax.SubGridSHSG(subgrid_pml_thickness=6)


@pytest.mark.parametrize("solver,distributed", [("cuda", True), ("opencl", False), ("metal", False), ("cpu", True)])
def test_no_silent_fallback(monkeypatch, solver, distributed):
    from gprMax import config

    monkeypatch.setattr(config, "sim_config", SimpleNamespace(general={"solver": solver}))
    model = SimpleNamespace(G=SimpleNamespace(is_distributed=distributed))
    with pytest.raises(ValueError, match="CPU or CUDA without domain decomposition"):
        gprMax.SubGridSHSG().build(model)


def test_plane_wave_must_clear_the_outer_filter(tmp_path):
    model = scene()
    add_grid(model)
    model.add(gprMax.Waveform(wave_type="ricker", amp=1, freq=5e9, id="pulse"))
    # Strictly encloses the two surfaces but crosses the precursor stencil.
    model.add(
        gprMax.DiscretePlaneWaveAxial(axis="x", psi=90, p1=point(LOWER - 4), p2=point(UPPER + 4), waveform_id="pulse")
    )
    with pytest.raises(ValueError, match="SHSG precursor"):
        solve(model, tmp_path / "filter", geometry_only=True)


@pytest.mark.parametrize("fine", [False, True])
def test_loss_uses_actual_component_positions_and_not_voxel_centres(fine, monkeypatch):
    from gprMax import config
    from gprMax.subgrids.shsg_loss import apply_loss

    monkeypatch.setattr(config, "sim_config", SimpleNamespace(em_consts={"e0": 1.0}))
    components = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
    grid = SimpleNamespace(
        materials=[SimpleNamespace(numID=0, ID="free_space", er=1, mr=1)],
        dt=1.0,
        IDlookup={key: i for i, key in enumerate(components)},
        ID=np.zeros((6, 9, 8, 7), dtype=np.uint32),
        updatecoeffsE=np.ones((1, 5)),
        updatecoeffsH=np.ones((1, 5)),
        maxpoles=0,
    )
    lower, upper = np.array([1, 2, 1]), np.array([7, 6, 5])
    factors = (0.1, 0.1) if fine else (0, 0.0375)
    with apply_loss(grid, [(lower, upper)], fine=fine, factors=factors):
        for i, component in enumerate(components):
            offset = 0.5 * np.eye(3)[i % 3]
            if component.startswith("H"):
                offset = 0.5 - offset
            points = np.moveaxis(np.indices(grid.ID.shape[1:]), 0, -1) + offset
            inside = np.all((points >= lower) & (points <= upper), axis=-1)
            expected = ~inside if fine else inside & component.startswith("H")
            np.testing.assert_array_equal(grid.ID[i], expected)
    assert not grid.ID.any()


def test_solver_failure_restores_materials_and_releases_views(monkeypatch, tmp_path):
    from gprMax.subgrids.updates import SwitchedSubgridUpdates

    model = scene()
    sg = add_grid(model)
    sg.add(gprMax.Rx(p1=point((14, 14, 14))))
    dipole(model, (6, 14, 14), "y")
    saved = []

    def stop(updates):
        main = updates.grid
        fine = updates.updaters[0].grid
        for grid in (main, fine):
            assert np.max(grid.ID) == len(grid.materials)
            saved.append(grid)
        raise RuntimeError("test interruption")

    monkeypatch.setattr(SwitchedSubgridUpdates, "hsg_2", stop)
    with pytest.raises(RuntimeError, match="test interruption"):
        solve(model, tmp_path / "interrupted")
    for grid in saved:
        assert np.max(grid.ID) < len(grid.materials)
        assert len(grid.updatecoeffsE) == len(grid.updatecoeffsH) == len(grid.materials)
    assert not hasattr(saved[1].outer, "Ex")
    assert not hasattr(saved[1].inner, "ID")
