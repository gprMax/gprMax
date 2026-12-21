"""Check the archived LTS order studies independently of the simulation drivers."""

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
        assert region.make_spec().time_integrator == "lts-ab3"
        assert case.build_scene(mesh_refinement=False).dgtd_domain.solver.mesh_refinement is False


@pytest.mark.unit
@pytest.mark.parametrize(
    "case,method", [("pec_sphere", "lts-ab3"), ("subgrid_pec_sphere", "lts-verlet")]
)
def test_adaptive_order_study(case, method):
    folder = ROOT / case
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
    folder = ROOT / "subgrid_stability"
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
