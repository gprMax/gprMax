# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# gprMax is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with gprMax. If not, see <https://www.gnu.org/licenses/>.

"""Frequency-domain SAR output from a fine HSG subgrid."""

import h5py
import numpy as np
import pytest

import gprMax


def _subgrid_sar_scene(
    *,
    source_on_main_grid=False,
    main_spacing=0.003,
    ratio=3,
    filtering=True,
    threads=1,
    directional=False,
    window="rectangular",
):
    scene = gprMax.Scene()
    scene.add(gprMax.Domain(p1=(0.09, 0.09, 0.09)))
    scene.add(gprMax.Discretisation(p1=(main_spacing,) * 3))
    scene.add(gprMax.TimeWindow(time=4e-10))
    scene.add(gprMax.PMLThickness(thickness=0))
    scene.add(gprMax.OMPThreads(threads))

    subgrid = gprMax.SubGridHSG(
        p1=(0.03, 0.03, 0.03),
        p2=(0.06, 0.06, 0.06),
        ratio=ratio,
        id="fine_grid",
        filter=filtering,
    )
    scene.add(subgrid)
    subgrid.add(gprMax.Material(er=4, se=0.5, mr=1, sm=0, id="tissue"))
    subgrid.add(gprMax.MaterialDensity(density=1000, material_ids="tissue"))
    material = {"material_id": "tissue"}
    if directional:
        for name, sigma in (("tissue_y", 0.2), ("tissue_z", 0.7)):
            subgrid.add(gprMax.Material(er=4, se=sigma, mr=1, sm=0, id=name))
            subgrid.add(gprMax.MaterialDensity(density=1000, material_ids=name))
        material = {"material_ids": ("tissue", "tissue_y", "tissue_z")}
    subgrid.add(
        gprMax.Box(
            p1=(0.040, 0.040, 0.040),
            p2=(0.050, 0.050, 0.050),
            **material,
            tag="target",
        )
    )

    waveform = gprMax.Waveform(wave_type="ricker", amp=1, freq=5e9, id="pulse")
    source = gprMax.HertzianDipole(
        p1=(0.045, 0.045, 0.045) if not source_on_main_grid else (0.018, 0.045, 0.045),
        polarisation="z",
        waveform_id="pulse",
    )
    if source_on_main_grid:
        scene.add(waveform)
        scene.add(source)
    else:
        subgrid.add(waveform)
        subgrid.add(source)

    output = gprMax.SAR(
        frequencies=(5e9,),
        waveform_id="pulse",
        tags="target",
        id="fine_sar",
        spectrum_limit="nyquist",
        averaging_masses=(0.001,),
        window=window,
    )
    subgrid.add(output)
    return scene, output


@pytest.mark.parametrize("ratio", (1, 3))
def test_directional_subgrid_contraction_and_reuse(tmp_path, ratio):
    scene, output = _subgrid_sar_scene(
        directional=True, ratio=ratio, main_spacing=0.001 if ratio == 1 else 0.003
    )
    gprMax.run(
        scenes=[scene],
        n=2,
        geometry_fixed=True,
        subgrid=True,
        autotranslate=True,
        outputfile=tmp_path / "directional",
        cpu_precision="double",
        hide_progress_bars=True,
    )
    monitor = output._monitor
    assert np.all(output.result.valid)
    expected = np.zeros_like(output.result.absorbed_power_density)
    for component, sigma in zip(("Ex", "Ey", "Ez"), (0.5, 0.2, 0.7)):
        e = np.mean(
            monitor.accumulators[component][:, monitor.cell_edge_indices[component]], axis=2
        )
        expected += 0.5 * sigma * np.abs(e * output.result.normalisation_scale[:, None]) ** 2
    np.testing.assert_allclose(output.result.sar, expected / 1000, rtol=2e-14)
    with h5py.File(tmp_path / "directional1.h5") as first, h5py.File(
        tmp_path / "directional2.h5"
    ) as second:
        np.testing.assert_array_equal(
            first["subgrids/fine_grid/sar/fine_sar/sar"],
            second["subgrids/fine_grid/sar/fine_sar/sar"],
        )


def _uniform_fine_sar_scene():
    scene = gprMax.Scene()
    scene.add(gprMax.Domain(p1=(0.09, 0.09, 0.09)))
    scene.add(gprMax.Discretisation(p1=(0.001, 0.001, 0.001)))
    scene.add(gprMax.TimeWindow(time=4e-10))
    scene.add(gprMax.PMLThickness(thickness=0))
    scene.add(gprMax.OMPThreads(8))
    scene.add(gprMax.Material(er=4, se=0.5, mr=1, sm=0, id="tissue"))
    scene.add(gprMax.MaterialDensity(density=1000, material_ids="tissue"))
    scene.add(
        gprMax.Box(
            p1=(0.040, 0.040, 0.040),
            p2=(0.050, 0.050, 0.050),
            material_id="tissue",
            tag="target",
        )
    )
    scene.add(gprMax.Waveform(wave_type="ricker", amp=1, freq=5e9, id="pulse"))
    scene.add(
        gprMax.HertzianDipole(p1=(0.045, 0.045, 0.045), polarisation="z", waveform_id="pulse")
    )
    scene.add(
        gprMax.SAR(
            frequencies=(5e9,),
            waveform_id="pulse",
            tags="target",
            id="fine_sar",
            spectrum_limit="nyquist",
            averaging_masses=(0.001,),
        )
    )
    return scene


def _subgrid_power_normalised_scene():
    scene = gprMax.Scene()
    scene.add(gprMax.Domain(p1=(0.09, 0.09, 0.09)))
    scene.add(gprMax.Discretisation(p1=(0.003, 0.003, 0.003)))
    scene.add(gprMax.TimeWindow(time=4e-10))
    scene.add(gprMax.PMLThickness(thickness=0))
    scene.add(gprMax.OMPThreads(1))
    fine = gprMax.SubGridHSG(p1=(0.03, 0.03, 0.03), p2=(0.06, 0.06, 0.06), ratio=3, id="fine_grid")
    scene.add(fine)
    fine.add(gprMax.Material(er=4, se=0.5, mr=1, sm=0, id="tissue"))
    fine.add(gprMax.MaterialDensity(density=1000, material_ids="tissue"))
    fine.add(
        gprMax.Box(
            p1=(0.040, 0.040, 0.040),
            p2=(0.050, 0.050, 0.050),
            material_id="tissue",
            tag="target",
        )
    )
    fine.add(gprMax.Waveform(wave_type="ricker", amp=1, freq=5e9, id="pulse"))
    fine.add(
        gprMax.VoltageSource(
            p1=(0.045, 0.045, 0.045),
            polarisation="z",
            resistance=50,
            waveform_id="pulse",
            id="feed",
            spectrum_limit="nyquist",
        )
    )
    output = gprMax.SAR(
        frequencies=(5e9,),
        waveform_id="pulse",
        tags="target",
        id="power_sar",
        spectrum_limit="nyquist",
        normalisation="incident_power",
        port_id="fine_grid/feed",
        target_power=1.0,
    )
    fine.add(output)
    return scene, output


@pytest.mark.integration
@pytest.mark.parametrize("source_on_main_grid", (False, True))
@pytest.mark.parametrize("window", ("rectangular", "hann_end"))
def test_sar_runs_on_fine_timestep_and_writes_subgrid_group(tmp_path, source_on_main_grid, window):
    scene, api_output = _subgrid_sar_scene(source_on_main_grid=source_on_main_grid, window=window)
    output = tmp_path / ("main_source" if source_on_main_grid else "fine_source")

    gprMax.run(
        scenes=[scene],
        n=1,
        outputfile=output,
        subgrid=True,
        autotranslate=True,
        hide_progress_bars=True,
        cpu_precision="single",
    )

    assert api_output.result.sar.shape[0] == 1
    assert api_output.result.cell_indices.shape[0] > 0
    assert np.all(api_output.result.valid)
    assert np.all(np.isfinite(api_output.result.sar))

    with h5py.File(output.with_suffix(".h5"), "r") as result:
        assert "sar" not in result
        fine = result["subgrids/fine_grid"]
        assert fine.attrs["Iterations"] == 3 * result.attrs["Iterations"]
        np.testing.assert_allclose(fine.attrs["dx_dy_dz"], (0.001, 0.001, 0.001))
        sar = fine["sar/fine_sar"]
        assert sar.attrs["Window"] == window
        if window == "hann_end":
            assert sar.attrs["WindowTaperFraction"] == 0.2
            assert api_output._monitor.window[0] == 1
            assert api_output._monitor.window[-1] == 0
            assert api_output._monitor._source_window[0] == 1
            # The final source sample is half a step before the field endpoint.
            intervals = len(api_output._monitor._source_window)
            last_weight = np.sin(np.pi / (0.8 * intervals)) ** 2
            np.testing.assert_allclose(api_output._monitor._source_window[-1], last_weight)
        assert sar.attrs["CellIndexFrame"] == "subgrid-local"
        expected_origin = (
            np.asarray((0.03, 0.03, 0.03))
            - np.asarray(
                (
                    fine.attrs["is_os_sep"] * fine.attrs["ratio"]
                    + fine.attrs["pml_separation"]
                    + fine.attrs["subgrid_pml_thickness"],
                )
                * 3
            )
            * 0.001
        )
        np.testing.assert_allclose(sar.attrs["CellIndexOrigin"], expected_origin)
        np.testing.assert_allclose(sar.attrs["CellCentreOffset"], (0.0005,) * 3)
        np.testing.assert_array_equal(sar["cell_indices"], api_output.result.cell_indices)
        np.testing.assert_allclose(sar["sar"], api_output.result.sar)
        assert "spatial_average/1g" in sar
        assert np.isfinite(sar["spatial_average/1g/peak_sar"][0])


@pytest.mark.integration
@pytest.mark.parametrize("window", ("rectangular", "hann_end"))
def test_subgrid_sar_state_is_reset_for_geometry_fixed_runs(tmp_path, window):
    scene, _ = _subgrid_sar_scene(window=window)
    output = tmp_path / "reused"

    gprMax.run(
        scenes=[scene],
        n=2,
        geometry_fixed=True,
        outputfile=output,
        subgrid=True,
        autotranslate=True,
        hide_progress_bars=True,
        cpu_precision="single",
    )

    with h5py.File(f"{output}1.h5", "r") as first, h5py.File(f"{output}2.h5", "r") as second:
        first_sar = first["subgrids/fine_grid/sar/fine_sar/sar"][...]
        second_sar = second["subgrids/fine_grid/sar/fine_sar/sar"][...]
        np.testing.assert_allclose(second_sar, first_sar, rtol=2e-6, atol=0)


@pytest.mark.integration
@pytest.mark.parametrize("window", ("rectangular", "hann_end"))
def test_radiometry_uses_shared_subgrid_absorption_path(tmp_path, window):
    scene, sar_output = _subgrid_sar_scene()
    subgrid = scene.subgrid_objects[0]
    subgrid.children_output.remove(sar_output)
    output = gprMax.Radiometry(
        frequencies=(5e9,),
        waveform_id="pulse",
        tags="target",
        id="fine_radiometry",
        spectrum_limit="nyquist",
        normalisation="current_moment",
        target_amplitude=0.001,
        window=window,
    )
    subgrid.add(output)
    filename = tmp_path / "subgrid_radiometry"

    gprMax.run(
        scenes=[scene],
        n=1,
        outputfile=filename,
        subgrid=True,
        autotranslate=True,
        hide_progress_bars=True,
        cpu_precision="single",
    )

    assert np.all(output.result.valid)
    with h5py.File(filename.with_suffix(".h5"), "r") as result:
        group = result["subgrids/fine_grid/radiometry/fine_radiometry"]
        assert group.attrs["CellIndexFrame"] == "subgrid-local"
        assert "normalised_absorption_density" in group


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("ratio", (1, 3))
def test_subgrid_end_taper_matches_cuda(tmp_path, gpu_device, ratio):
    for gpu, name in ((False, "cpu"), (True, "cuda")):
        # Keep the SAR wavelength-resolution mask satisfied in the lossy target
        # for both ratios; a 3 mm, ratio-one grid is too coarse at 5 GHz.
        scene, _ = _subgrid_sar_scene(window="hann_end", ratio=ratio, main_spacing=0.001 if ratio == 1 else 0.003)
        scene.subgrid_objects[0].add(
            gprMax.Radiometry(
                frequencies=(5e9,),
                waveform_id="pulse",
                tags="target",
                id="fine_radiometry",
                spectrum_limit="nyquist",
                window="hann_end",
            )
        )
        options = {"gpu": [gpu_device], "gpu_precision": "double"} if gpu else {"cpu_precision": "double"}
        gprMax.run(
            scenes=[scene],
            outputfile=tmp_path / name,
            subgrid=True,
            autotranslate=True,
            hide_progress_bars=True,
            **options,
        )
    with h5py.File(tmp_path / "cpu.h5") as cpu, h5py.File(tmp_path / "cuda.h5") as cuda:
        for path in ("sar/fine_sar/sar", "radiometry/fine_radiometry/normalised_absorption_density"):
            path = f"subgrids/fine_grid/{path}"
            expected = cpu[path][...]
            assert np.all(np.isfinite(expected))
            np.testing.assert_allclose(cuda[path][...], expected, rtol=5e-7, atol=5e-7 * np.max(np.abs(expected)))


@pytest.mark.integration
def test_subgrid_sar_agrees_with_uniform_fine_grid(tmp_path):
    uniform_path = tmp_path / "uniform"
    subgrid_path = tmp_path / "subgrid"
    subgrid_scene, _ = _subgrid_sar_scene()

    gprMax.run(
        scenes=[_uniform_fine_sar_scene()],
        n=1,
        outputfile=uniform_path,
        hide_progress_bars=True,
        cpu_precision="double",
    )
    gprMax.run(
        scenes=[subgrid_scene],
        n=1,
        outputfile=subgrid_path,
        subgrid=True,
        autotranslate=True,
        hide_progress_bars=True,
        cpu_precision="double",
    )

    paths = (
        "tags/target/absorbed_power",
        "tags/target/mass_average_sar",
        "tags/target/peak_voxel_sar",
        "spatial_average/1g/peak_sar",
    )
    with h5py.File(uniform_path.with_suffix(".h5"), "r") as uniform, h5py.File(
        subgrid_path.with_suffix(".h5"), "r"
    ) as nested:
        uniform_sar = uniform["sar/fine_sar"]
        nested_sar = nested["subgrids/fine_grid/sar/fine_sar"]
        for path in paths:
            np.testing.assert_allclose(
                nested_sar[path][...], uniform_sar[path][...], rtol=0.05, atol=0
            )


@pytest.mark.integration
def test_ratio_one_subgrid_sar_matches_identical_uniform_grid(tmp_path):
    uniform_path = tmp_path / "uniform_ratio_one"
    subgrid_path = tmp_path / "subgrid_ratio_one"
    subgrid_scene, _ = _subgrid_sar_scene(main_spacing=0.001, ratio=1, threads=8)

    gprMax.run(
        scenes=[_uniform_fine_sar_scene()],
        n=1,
        outputfile=uniform_path,
        hide_progress_bars=True,
        cpu_precision="double",
    )
    gprMax.run(
        scenes=[subgrid_scene],
        n=1,
        outputfile=subgrid_path,
        subgrid=True,
        autotranslate=True,
        hide_progress_bars=True,
        cpu_precision="double",
    )

    with h5py.File(uniform_path.with_suffix(".h5"), "r") as uniform, h5py.File(
        subgrid_path.with_suffix(".h5"), "r"
    ) as nested:
        uniform_sar = uniform["sar/fine_sar"]
        nested_sar = nested["subgrids/fine_grid/sar/fine_sar"]
        uniform_centres = (
            uniform_sar["cell_indices"][...] * 0.001
            + uniform_sar.attrs["CellIndexOrigin"]
            + uniform_sar.attrs["CellCentreOffset"]
        )
        nested_centres = (
            nested_sar["cell_indices"][...] * 0.001
            + nested_sar.attrs["CellIndexOrigin"]
            + nested_sar.attrs["CellCentreOffset"]
        )
        uniform_order = np.lexsort(uniform_centres.T[::-1])
        nested_order = np.lexsort(nested_centres.T[::-1])

        np.testing.assert_allclose(
            nested_centres[nested_order], uniform_centres[uniform_order], rtol=0, atol=1e-15
        )
        uniform_cells = uniform_sar["sar"][0][uniform_order]
        nested_cells = nested_sar["sar"][0][nested_order]
        cell_delta = nested_cells - uniform_cells
        assert np.linalg.norm(cell_delta) / np.linalg.norm(uniform_cells) < 1e-7
        assert np.max(np.abs(cell_delta)) / np.max(uniform_cells) < 1e-7
        for path in (
            "tags/target/absorbed_power",
            "tags/target/mass_average_sar",
            "tags/target/peak_voxel_sar",
            "spatial_average/1g/peak_sar",
        ):
            np.testing.assert_allclose(
                nested_sar[path][...], uniform_sar[path][...], rtol=1e-7, atol=0
            )


@pytest.mark.integration
def test_subgrid_sar_uses_qualified_model_port_for_power_normalisation(tmp_path):
    scene, api_output = _subgrid_power_normalised_scene()
    output = tmp_path / "power_normalised"

    gprMax.run(
        scenes=[scene],
        n=1,
        outputfile=output,
        subgrid=True,
        autotranslate=True,
        hide_progress_bars=True,
        cpu_precision="single",
    )

    assert np.all(api_output.result.valid)
    assert np.all(np.isfinite(api_output.result.normalising_power))
    with h5py.File(output.with_suffix(".h5"), "r") as result:
        sar = result["subgrids/fine_grid/sar/power_sar"]
        assert sar.attrs["Normalisation"] == "incident_power"
        assert sar.attrs["PortID"] == "fine_grid/feed"
        assert np.all(np.isfinite(sar["sar"]))
