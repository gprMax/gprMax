"""Check the archived LTS benchmarks independently of the simulation drivers."""

import json
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas", reason="DGTD comparison tables use pandas")

from testing.dgtd.pec_sphere.sampling import ANGLE, FREQ, relative_error, rms
from testing.dgtd.subgrid_pec_sphere.plot import mie_cuts

ROOT = Path(__file__).resolve().parents[2] / "testing" / "dgtd"


@pytest.mark.unit
@pytest.mark.parametrize("p,q", [(1, 1), (2, 2), (3, 3), (4, 3)])
def test_sphere_uses_matched_geometry_and_local_steps(p, q):
    from testing.dgtd.pec_sphere import run_dgtd as standalone
    from testing.dgtd.subgrid_pec_sphere import run_dgtd as coupled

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
    from testing.dgtd.coaxial_monopole import run_dgtd as coax
    from testing.dgtd.horn import run_dgtd as horn
    from testing.dgtd.microstrip_patch import run_dgtd as patch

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
    folder = ROOT / case / "results"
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
    folder = ROOT / "subgrid_stability" / "results"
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
        np.testing.assert_allclose(
            rows.S11_dB, 20 * np.log10(np.hypot(rows.S11_real, rows.S11_imag))
        )
        shared = rows.loc[reference.index]
        diff = np.hypot(shared.S11_real - reference.S11_real, shared.S11_imag - reference.S11_imag)
        np.testing.assert_allclose(shared.abs_complex_S11_minus_FEM, diff, atol=1e-14)


@pytest.mark.unit
def test_patch_port_uses_quadratic_boundary_edges():
    from testing.dgtd.microstrip_patch.plot import P, edge_curves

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
