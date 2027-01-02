"""Check the archived LTS benchmarks independently of the simulation drivers."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

pd = pytest.importorskip("pandas", reason="DGTD comparison tables use pandas")

from examples.dgtd.pec_sphere.sampling import ANGLE, FREQ, relative_error, rms
from testing.dgtd.subgrid_pec_sphere.plot import mie_cuts

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "examples" / "dgtd"


@pytest.mark.unit
def test_sphere_plot_checks_only_the_selected_rcs_frequency(tmp_path):
    from examples.dgtd.pec_sphere.plot_rcs import plot_rcs
    from examples.dgtd.pec_sphere.sampling import read_rcs

    path = tmp_path / "sphere.h5"
    with h5py.File(path, "w") as h:
        band = h.create_group("ntff/box/frequency/band")
        band["frequencies"] = FREQ
        band["rcs_valid"] = np.ones(len(FREQ), dtype=bool)
        cuts = band.create_group("far_field/cuts")
        angle = np.deg2rad(ANGLE)
        c, s, z = np.cos(angle), np.sin(angle), np.zeros_like(angle)
        cuts["directions"] = np.vstack((np.column_stack((c, s, z)), np.column_stack((c, z, s))))
        fields = cuts.create_group("fields")
        for name in ("Etheta", "Ephi", "rcs"):
            fields[name] = np.ones((len(FREQ), 2 * len(ANGLE)))
        # A weak incident bin masks the normalized RCS, while raw fields remain finite.
        band["rcs_valid"][0] = False
        fields["rcs"][0] = np.nan
        with pytest.raises(ValueError, match="Invalid sphere RCS"):
            read_rcs(h)

    plot_rcs(path)
    assert (tmp_path / "rcs.png").stat().st_size > 0
    samples = np.genfromtxt(tmp_path / "rcs.csv", names=True, delimiter=",")
    np.testing.assert_array_equal(samples["angle_deg"], ANGLE)
    for plane in ("H", "E"):
        np.testing.assert_array_equal(samples[f"{plane}_m2"], np.ones_like(ANGLE))
    with h5py.File(path, "r+") as h:
        h["ntff/box/frequency/band/rcs_valid"][list(FREQ).index(3.5e9)] = False
    with pytest.raises(ValueError, match="too weak at 3.5 GHz"):
        plot_rcs(path)


@pytest.mark.unit
@pytest.mark.parametrize("p,q", [(1, 1), (2, 2), (3, 3), (4, 3)])
def test_sphere_uses_matched_geometry_and_local_steps(p, q):
    from examples.dgtd.pec_sphere import run_dgtd as standalone
    from examples.dgtd_subgrid.pec_sphere import run_dgtd as coupled

    for region, method in (
        (standalone.build_scene(order=p).dgtd_domain, "lts-ab3"),
        (coupled.build_scene(order=p).dgtd_region, "lts-verlet"),
    ):
        assert region.mesh.preset == "coarse" and region.mesh.geometry_order == "auto"
        assert region.solver.mesh_refinement is True
        spec = region.make_spec()
        assert (spec.order, spec.geometry_order) == (p, q)
        assert (spec.time_integrator, spec.lts_levels) == (method, 4)


@pytest.mark.unit
def test_antenna_benchmarks_run_the_refinement_pilot():
    from examples.dgtd.coaxial_monopole import run_dgtd as coax
    from examples.dgtd.horn import run_dgtd as horn
    from examples.dgtd.microstrip_patch import run_dgtd as patch

    for case in (coax, horn, patch):
        region = case.build_scene().dgtd_domain
        assert region.mesh.preset == "coarse"
        assert region.solver.mesh_refinement is True
        assert region.mesh.geometry_order == "auto"
        spec = region.make_spec()
        assert (spec.order, spec.geometry_order) == (2, 2)
        assert (spec.time_integrator, spec.lts_levels) == ("lts-ab3", 4)
        assert case.build_scene(mesh_refinement=False).dgtd_domain.solver.mesh_refinement is False


@pytest.mark.unit
@pytest.mark.parametrize(
    "case,method", [("pec_sphere", "lts-ab3"), ("subgrid_pec_sphere", "lts-verlet")]
)
def test_adaptive_order_study(case, method):
    folder = REPO / "testing" / "dgtd" / case / "results"
    data = pd.read_csv(folder / "orders.csv", float_precision="round_trip")
    cuts = pd.read_csv(folder / "orders_rcs.csv", float_precision="round_trip")
    theory = mie_cuts(None)
    np.testing.assert_allclose(cuts.Mie_m2, theory.ravel(), rtol=1.0e-10, atol=0)
    np.testing.assert_array_equal(cuts.angle_deg, np.tile(ANGLE, 2 * len(FREQ)))
    np.testing.assert_array_equal(cuts.GHz, np.repeat(FREQ / 1e9, 2 * len(ANGLE)))
    assert set(data.integrator) == {method}
    assert set(data.p) == {1, 2, 3, 4}
    assert (data.weakest_incident_db >= -40).all()
    assert np.isfinite(data.relative_field_difference).all()
    assert data.relative_field_difference.max() < 1.0e-8
    assert (data.pilot > 0).all() and (data.base > 0).all()
    assert (data.accepted == (data.base_hash != data.mesh)).all()
    for p in range(1, 5):
        rows = data[(data.p == p) & (data.q == min(p, 3))]
        assert rows.mesh.nunique() == 1
        if method == "lts-verlet":
            assert set(rows.backend) == {"CUDA", "OpenMP"}
            assert set(rows.matching) == {"broadband"}
    for r in data.itertuples():
        assert r.n_h + r.n_2h + r.n_4h + r.n_8h == r.tetrahedra
        assert 0 <= r.curved <= r.tetrahedra and (r.curved > 0) == (r.q > 1)
        assert r.solve_s > 0 and r.refinement_s > 0
        sigma = cuts[f"p{r.p}_q{r.q}_m2"].to_numpy().reshape(theory.shape)
        assert np.isfinite(sigma).all() and np.all(sigma >= 0)
        assert rms(relative_error(sigma, theory)) == pytest.approx(r.band_rms, rel=1e-9)


@pytest.mark.unit
def test_curved_lts_energy_record():
    folder = REPO / "testing" / "dgtd" / "subgrid_stability" / "results"
    summary = pd.read_csv(folder / "sphere_summary.csv", float_precision="round_trip")
    traces = pd.read_csv(folder / "sphere_energy.csv", float_precision="round_trip")
    assert len(summary) > 0
    for r in summary.itertuples():
        assert r.pec_sphere and r.order == r.geometry_order == 2
        assert r.time_integrator == "lts-verlet" and r.lts_levels == 4
        assert r.interface_matching == "broadband"
        assert 0 < r.slow_tetrahedra < r.tetrahedra and r.curved_tetrahedra > 0
        assert r.outcome == "completed" and r.last_sample_step == r.host_steps_requested >= 50000
        trace = traces[traces.case == r.case]
        np.testing.assert_array_equal(
            trace.step,
            np.unique(
                np.r_[
                    1,
                    np.arange(r.sample_interval, r.last_sample_step + 1, r.sample_interval),
                    r.last_sample_step,
                ]
            ),
        )
        np.testing.assert_allclose(trace.time_s, trace.step * r.host_dt_s, rtol=1e-12, atol=0)
        energy = trace.modified_energy_J
        assert np.isfinite(energy).all()
        median = energy[trace.time_s.between(2e-9, 6e-9)].median()
        drift = np.max(abs(energy[trace.time_s >= 2.0e-9] / median - 1))
        assert drift == pytest.approx(r.max_invariant_deviation, abs=3e-16)
        assert drift < 1.0e-9


def antenna_summary(case):
    return json.loads((ROOT / case / "results" / "summary.json").read_text(encoding="utf-8"))


@pytest.mark.unit
@pytest.mark.parametrize("case", ["coaxial_monopole", "microstrip_patch", "horn"])
def test_yee_antenna_reference_uses_broadband_tracking(case):
    meta = antenna_summary(case)["fdtd"]
    assert meta["tracking"] == "auto" and meta["midpoint_refinement"]
    assert meta["anchor_policy"].startswith("auto_broadband")
    assert meta["active_anchors"] >= 2
    if case == "horn":
        assert meta["adaptive_anchors"] > 0


@pytest.mark.unit
def test_yee_antenna_reference_rejects_single_anchor_fallback(tmp_path):
    from examples.dgtd._shared.antenna import yee_metadata

    path = tmp_path / "fdtd.h5"
    with h5py.File(path, "w") as h:
        port = h.create_group("eigenmode_ports/port1")
        port.attrs["AnchorFrequencies"] = [9.075e9]
        port.attrs["ResolvedAnchorPolicy"] = "auto_single_fallback"
    with pytest.raises(ValueError, match="broadband modal coverage"):
        yee_metadata(path, np.linspace(3e9, 6e9, 7))


@pytest.mark.unit
@pytest.mark.parametrize(
    "case,run,bins,window_ns",
    [
        ("coaxial_monopole", "through_cpu", 7, 0.7),
        ("coaxial_monopole", "through_cuda", 7, 0.7),
        ("coaxial_monopole", "dgtd", 7, 1.2),
        ("horn", "dgtd", 41, 3),
        ("microstrip_patch", "dgtd", 23, 5),
    ],
)
def test_antenna_archive_matches_defaults(case, run, bins, window_ns):
    meta = antenna_summary(case)[run]
    assert meta["order"] == meta["geometry_order"] == 2
    assert meta["preset"] == "coarse" and meta["refinement"]["pilot_tetrahedra"] > 0
    assert meta["time_integrator"] == "lts-ab3" and meta["lts_levels"] == 4
    assert set(meta["stride_counts"]) <= {"1", "2", "4", "8"}
    assert sum(meta["stride_counts"].values()) == meta["tetrahedra"]
    # Each matched feed adds a PML-terminated guide behind its physical port.
    assert 0 < meta["physical_tetrahedra"] < meta["tetrahedra"]
    assert (meta["curved_tetrahedra"] > 0) == (case != "horn")
    assert meta["output_dt_s"] == pytest.approx(8 * meta["integration_dt_s"], abs=0)
    duration_ns = (meta["recorded_steps"] - 1) * meta["output_dt_s"] * 1e9
    assert duration_ns == pytest.approx(window_ns)
    assert len(meta["ports"]) == (2 if run.startswith("through") else 1)
    for port in meta["ports"].values():
        assert port["valid_bins"] == bins
        assert port["invalid_out_of_band_hz"] == ([18e9] if case == "coaxial_monopole" else [])


@pytest.mark.unit
def test_through_line_agrees_with_tem_on_both_backends():
    from scipy.constants import c

    name = "coaxial_monopole"
    meta = antenna_summary(name)
    samples = pd.read_csv(ROOT / name / "results" / "through.csv", float_precision="round_trip")
    assert meta["through_cpu"]["mesh_hash"] == meta["through_cuda"]["mesh_hash"]
    responses = []
    for backend in ("through_cpu", "through_cuda"):
        rows = samples[samples.case == backend]
        np.testing.assert_array_equal(rows.Hz, np.linspace(3e9, 6e9, 7))
        response = (
            rows[["S11_re", "S21_re"]].to_numpy() + 1j * rows[["S11_im", "S21_im"]].to_numpy()
        )
        s11, s21 = response.T
        theory = np.exp(-2j * np.pi * rows.Hz.to_numpy() * 0.012 / c)
        np.testing.assert_allclose(rows.theory_S21_re + 1j * rows.theory_S21_im, theory)
        assert 20 * np.log10(max(abs(s11))) == pytest.approx(meta[backend]["max_S11_dB"])
        assert max(abs(np.angle(s21 / theory, deg=True))) == pytest.approx(
            meta[backend]["max_phase_error_deg"]
        )
        assert max(abs(s11)) < 1e-4 and max(abs(s21 - theory)) < 1e-4
        responses.append(response)
    delta = np.max(abs(responses[0] - responses[1]))
    assert delta == pytest.approx(meta["through_backend_max_complex_delta"], abs=1e-15)
    assert delta < 1e-9


@pytest.mark.unit
@pytest.mark.parametrize(
    "case,prefix,nfreq,ncuts,nangles",
    [("coaxial_monopole", "monopole_", 7, 3, 37), ("microstrip_patch", "", 23, 11, 74)],
)
def test_coax_fed_antenna_samples(case, prefix, nfreq, ncuts, nangles):
    folder = ROOT / case / "results"
    s = pd.read_csv(folder / (prefix + "s11.csv"))
    cuts = pd.read_csv(folder / (prefix + "patterns.csv"))
    solvers = {"COMSOL", "gprMax DGTD", "gprMax FDTD"}
    assert set(s.method) == set(cuts.method) == solvers
    reflection = s.pivot(index="Hz", columns="method", values=["S11_re", "S11_im"])
    assert len(reflection) == nfreq and np.isfinite(reflection).all().all()
    assert np.max(np.hypot(s.S11_re, s.S11_im)) <= 1.05
    by_cut = cuts.groupby(["method", "Hz"]).normalized_E
    assert len(by_cut) == ncuts * len(solvers) and (by_cut.size() == nangles).all()
    assert cuts.normalized_E.between(0, 1).all()
    np.testing.assert_allclose(by_cut.max(), 1)


@pytest.mark.unit
@pytest.mark.parametrize(
    "case,filename",
    [("microstrip_patch", "s11.csv"), ("coaxial_monopole", "monopole_s11.csv"), ("horn", "s11.csv")],
)
def test_comsol_reference_matches_checked_mesh(case, filename):
    fem = antenna_summary(case)["comsol"]
    assert fem["field_order"] == 2 and fem["geometry_shape"] == "cubic Lagrange"
    assert fem["linearized_elements"] == 0
    levels = pd.DataFrame(fem["levels"])
    assert len(levels) >= 3 and (np.diff(levels.tetrahedra) > 0).all()
    assert (np.diff(levels.adaptation_dofs) > 0).all()
    assert (levels.min_relative_jacobian > 0).all() and (levels.min_curved_skewness > 0).all()
    check = fem["verification"]
    assert check["levels"] == [len(levels) - 2, len(levels) - 1]
    assert fem["sweep_level"] in check["levels"]
    data = pd.read_csv(ROOT / case / "results" / filename).rename(
        columns={
            "solver": "method",
            "frequency_Hz": "Hz",
            "S11_real": "S11_re",
            "S11_imag": "S11_im",
        }
    )
    reference = data[data.method == "COMSOL"].set_index("Hz")
    assert len(reference) == fem["sweep_frequencies"]
    assert 0 <= fem["max_LinErr"] <= 0.01 and 0 <= fem["max_LinRes"] < 0.001
    verification = pd.DataFrame(check["rows"]).set_index("Hz")
    assert verification.index.is_unique
    reflection = reference.S11_re + 1j * reference.S11_im
    measured = verification.sweep_S11_re + 1j * verification.sweep_S11_im
    control = verification.comparison_S11_re + 1j * verification.comparison_S11_im
    np.testing.assert_allclose(reflection.loc[measured.index], measured, atol=1e-13, rtol=0)
    np.testing.assert_allclose(abs(measured - control), verification.abs_complex_change, atol=1e-13)
    if case == "horn":
        assert fem["port"]["mode"] == "TE10" and 8.4e9 in verification.index
        assert verification.abs_sweep_minus_pilot.max() < 1e-5
    else:
        assert fem["port"]["type"] == "Numeric" and fem["port"]["reference_ohm"] == 50.0
        assert fem["port"]["mode_frequency_Hz"] in verification.index
        assert len(verification) >= 3 and np.isfinite(verification.field_change).all()
        assert (verification.field_change >= 0).all()
        modes = levels.loc[check["levels"]]
        assert (modes.boundary_dofs > 0).all()
        index = modes.effective_index_re + 1j * modes.effective_index_im
        np.testing.assert_allclose(index, 1, atol=1e-3)


@pytest.mark.unit
def test_coaxial_waveguide_references():
    from examples.dgtd._shared.coax_impedance import renormalize, vacuum_coax_impedance

    z = vacuum_coax_impedance(2.0, 4.6)
    assert z == pytest.approx(50.0, rel=0.002)
    patch = pd.read_csv(ROOT / "microstrip_patch/results/s11.csv")
    np.testing.assert_allclose(patch[patch.method == "COMSOL"].native_Z_ohm, z)
    folder = ROOT / "coaxial_monopole" / "results"
    raw = np.loadtxt(folder / "comsol_monopole_cut.csv", delimiter=",", comments="%")
    assert raw.shape == (7 * 37, 10) and np.isfinite(raw).all()
    samples = raw[::37]
    table = pd.read_csv(folder / "monopole_s11.csv")
    rows = table[table.method == "COMSOL"]
    np.testing.assert_allclose(rows.Hz, samples[:, 0])
    expected = renormalize(samples[:, 2] + 1j * samples[:, 3], z, 50.0)
    np.testing.assert_allclose(rows.S11_re + 1j * rows.S11_im, expected, atol=1e-13, rtol=0)


@pytest.mark.unit
def test_horn_sampled_errors():
    folder = ROOT / "horn" / "results"
    s = pd.read_csv(folder / "s11.csv").set_index("frequency_Hz")
    # The COMSOL GHz export differs from the DFT grid by up to one float spacing.
    s.index = s.index.round().astype("int64")
    reference = s[s.solver == "COMSOL"]
    assert len(reference) == 10
    for solver in ("gprMax DGTD", "gprMax FDTD"):
        rows = s[s.solver == solver]
        assert len(rows) == 41
        assert rows.S11_dB.idxmin() == 8_400_000_000
        if solver == "gprMax FDTD":
            assert rows.S11_dB.min() == pytest.approx(-40.61, abs=0.005)
        np.testing.assert_allclose(
            rows.S11_dB, 20 * np.log10(np.hypot(rows.S11_real, rows.S11_imag))
        )
        shared = rows.loc[reference.index]
        diff = np.hypot(shared.S11_real - reference.S11_real, shared.S11_imag - reference.S11_imag)
        np.testing.assert_allclose(shared.abs_complex_S11_minus_FEM, diff, atol=1e-14)


@pytest.mark.unit
def test_patch_port_uses_quadratic_boundary_edges():
    from examples.dgtd.microstrip_patch.plot import P, edge_curves

    with np.load(ROOT / "microstrip_patch" / "results" / "geometry.npz") as mesh:
        edges = mesh["dgtd_edges"]
    assert edges.shape[1:] == (3, 2)
    curves = edge_curves(edges)
    np.testing.assert_allclose(curves[:, [0, curves.shape[1] // 2, -1]], edges, atol=1e-13)
    r = np.linalg.norm(edges - P["feed_axis_xy"], axis=2)
    for radius in (P["pin_radius"], P["bore_radius"]):
        boundary = np.isclose(r[:, [0, -1]], radius).all(axis=1)
        assert boundary.any()
        np.testing.assert_allclose(r[boundary, 1], radius, atol=1e-10)
