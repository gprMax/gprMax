"""Compare five-frequency horn S11 and absolute directivity from DGTD, Yee FDTD and COMSOL FEM."""

import argparse
import csv
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import c, physical_constants
from scipy.integrate import simpson

from gprMax.ntff.antenna import directivity_from_intensity, radiation_intensity, spherical_quadrature
from gprMax.ntff.equivalent_currents import EquivalentCurrentPhasors, evaluate_love_currents
from gprMax.ntff.evaluator import spherical_directions


FREQUENCIES = np.arange(8, 13) * 1e9
NAMES = ("COMSOL FEM", "gprMax DGTD", "gprMax Yee FDTD", "gprMax Yee + DGTD")
COLORS = ("#24272b", "#087cab", "#cf6224", "#6c589a")
STYLES = ("-", "--", "-.", ":")
VACUUM_IMPEDANCE = physical_constants["characteristic impedance of vacuum"][0]


def gprmax_results(path):
    with h5py.File(path) as f:
        root = f if "eigenmode_ports" in f else f["dgtd"]
        port = root["eigenmode_ports/port1"]
        band_path = "ntff/surface/frequency/band"
        exterior = root.name == "/dgtd" and band_path in f
        band = (f if exterior else root)[band_path]
        pat = band["far_field/pattern"]
        mask = port["power_wave_valid_S"][:].ravel() & port["coefficient_valid_S"][:].ravel()
        s = port["S"][:].ravel()
        if not mask.all() or not np.asarray(port["power_wave_valid"]).all() or not np.isfinite(s).all():
            raise ValueError(f"{path} contains invalid modal reflection data")
        np.testing.assert_allclose(band["frequencies"][:], FREQUENCIES, rtol=1e-12)
        d = pat["fields/directivity_dbi"][:]
        if d.shape != (5, len(pat["theta"])) or not np.isfinite(d).all():
            raise ValueError(f"{path} contains incomplete far fields")
        # The time-domain transforms carry a time factor in E/H. Spectral
        # powers consequently have units W s², which cancel in each ratio.
        radiated = pat["radiated_power"][:]
        if exterior:
            from gprMax.subgrids.dgtd.native_ntff import _port_power
            from gprMax import NTFFAntennaPorts
            association = NTFFAntennaPorts(transform_id="band", port_ids=("port1",))
            incident, accepted, valid = _port_power(root, association, FREQUENCIES)
        else:
            powers = pat["port_power"] if "port_power" in pat else pat["antenna_power"]
            accepted = powers["accepted_power"][:]
            incident = powers["incident_power"][:]
            valid = powers["gain_valid"][:] & powers["realized_gain_valid"][:]
        if not (
            valid.all()
            and np.isfinite([radiated, accepted, incident]).all()
            and np.min([radiated, accepted, incident]) > 0
        ):
            raise ValueError(f"{path} contains invalid radiated, incident or accepted powers")
        intensity = (abs(pat["fields/Etheta"][:]) ** 2 + abs(pat["fields/Ephi"][:]) ** 2) / (2 * VACUUM_IMPEDANCE)
        np.testing.assert_allclose(d, directivity_from_intensity(intensity, radiated)[1], atol=2e-6)
        if not exterior:
            np.testing.assert_allclose(
                pat["fields/realized_gain_dbi"][:], directivity_from_intensity(intensity, incident)[1], atol=2e-6
            )
            np.testing.assert_allclose(pat["fields/radiation_efficiency"][:], radiated / accepted)
        return dict(
            direction=d,
            theta=pat["theta"][:],
            phi=pat["phi"][:],
            port_f=port["frequency"][:],
            s=s,
            power_fraction=radiated / accepted,
        )


def fem_results(surface, port_path, theta, phi, frequencies=FREQUENCIES):
    data = np.genfromtxt(surface, names=True, delimiter=",", encoding="utf8")
    port = np.genfromtxt(port_path, names=True, delimiter=",", encoding="utf8", ndmin=1)
    np.testing.assert_allclose(port["frequency_hz"], frequencies, rtol=1e-12)
    s = port["S11_re"] + 1j * port["S11_im"]
    if not np.isfinite(s).all() or (np.abs(s) > 1.001).any():
        raise ValueError("COMSOL FEM reflection is nonfinite or inconsistent with a passive single port")
    eta = VACUUM_IMPEDANCE
    result, radiated_powers, surface_powers, accepted_powers = [], [], [], []
    for i, freq in enumerate(frequencies):
        a = data[np.isclose(data["frequency_hz"], freq, rtol=1e-12)]
        if not len(a):
            raise ValueError(f"No COMSOL surface samples at {freq:g} Hz")

        def triples(label):
            return np.column_stack([a[label + axis] for axis in "xyz"])

        def field(label):
            return np.column_stack([a[label + j + "_re"] + 1j * a[label + j + "_im"] for j in "xyz"])

        x, n, w = triples(""), triples("n"), a["area_m2"]
        E, H = field("E"), field("H")
        if not all(np.isfinite(col).all() for col in (x, n, w, E, H)) or np.any(w <= 0):
            raise ValueError("Invalid COMSOL E/H samples or quadrature weights")
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, rtol=1e-12)
        np.testing.assert_allclose(w @ n, np.zeros(3), atol=w.sum() * 1e-10)
        currents = EquivalentCurrentPhasors(
            x,
            n,
            np.ascontiguousarray(w),
            np.ascontiguousarray(np.cross(n, H)[None]),
            np.ascontiguousarray(-np.cross(n, E)[None]),
        )
        gauss = spherical_quadrature(np.linalg.norm(x - x.mean(axis=0), axis=1).max(), 2 * np.pi * freq / c, float)
        th, ph = np.r_[theta, gauss.theta], np.r_[phi, gauss.phi]
        electric = evaluate_love_currents(
            currents,
            [freq],
            spherical_directions(th, ph, degrees=True),
            origin=np.zeros(3),
            wave_speed=c,
            impedance=eta,
        )
        intens = radiation_intensity(electric, th, ph, eta)
        radiated = intens[:, len(theta) :] @ gauss.weights
        d = directivity_from_intensity(intens[:, : len(theta)], radiated)[1][0]
        measured_flux = 0.5 * np.sum(w * np.einsum("ij,ij->i", n, np.cross(E, np.conjugate(H))).real)
        if measured_flux <= 0 or not np.isfinite(d).all():
            raise ValueError("Check COMSOL outward normals, phasor convention and field columns")
        # COMSOL's single, propagating TE10 port specifies time-averaged
        # incident watts. Compare its steady-state radiation to accepted watts.
        incident = float(port["incident_power_W"][i]) if "incident_power_W" in port.dtype.names else 1.0
        accepted = incident * (1 - abs(s[i]) ** 2)
        if not np.isfinite(accepted) or accepted <= 0:
            raise ValueError(f"COMSOL has no positive accepted power at {freq:g} Hz")
        radiated_powers.append(radiated.item())
        surface_powers.append(measured_flux)
        accepted_powers.append(accepted)
        result.append(d)
    radiated = np.asarray(radiated_powers)
    return dict(
        direction=np.stack(result),
        theta=theta,
        phi=phi,
        port_f=np.asarray(frequencies),
        s=s,
        radiated=radiated,
        surface_power=np.asarray(surface_powers),
        accepted=np.asarray(accepted_powers),
        power_fraction=radiated / accepted_powers,
        far_to_surface_power=radiated / surface_powers,
        extraction="closed-box Love currents",
    )


def native_fem_results(fem_folder, box, frequencies=FREQUENCIES):
    """Read the native COMSOL angular Efar export at the requested physical directions."""
    path = fem_folder / "native_farfield.csv.gz"
    if not path.is_file():
        return None
    angles = np.genfromtxt(path, names=True, delimiter=",", encoding="utf-8-sig", ndmin=1)
    summary = np.genfromtxt(fem_folder / "native_summary.csv", names=True, delimiter=",", encoding="utf-8-sig", ndmin=1)
    np.testing.assert_allclose(np.unique(angles["frequency_hz"]), frequencies, rtol=1e-12, atol=0)
    np.testing.assert_allclose(np.sort(summary["frequency_hz"]), frequencies, rtol=1e-12, atol=0)

    theta, phi = box["theta"], box["phi"]
    target_order = np.lexsort((phi, theta))
    theta_grid = np.arange(0, 181, 5)
    phi_grid = np.arange(0, 360, 5)
    th_rad = np.deg2rad(theta_grid)
    expected_theta, expected_phi = np.meshgrid(theta_grid, phi_grid, indexing="ij")
    np.testing.assert_allclose(theta[target_order], expected_theta.ravel(), atol=1e-8, rtol=0)
    np.testing.assert_allclose(phi[target_order], expected_phi.ravel(), atol=1e-8, rtol=0)
    patterns, powers = [], []
    for i, freq in enumerate(frequencies):
        rows = angles[np.isclose(angles["frequency_hz"], freq, rtol=1e-12, atol=0)]
        rows = rows[np.lexsort((rows["phi_deg"], rows["theta_deg"]))]
        np.testing.assert_allclose(rows["theta_deg"], theta[target_order], rtol=0, atol=1e-8)
        np.testing.assert_allclose(rows["phi_deg"], phi[target_order], rtol=0, atol=1e-8)
        fields = np.column_stack([rows[f"Efar{axis}_re"] + 1j * rows[f"Efar{axis}_im"] for axis in "xyz"])
        u = np.sum(np.abs(fields) ** 2, axis=1) / (2 * VACUUM_IMPEDANCE)
        if not np.isfinite(u).all() or not np.isfinite(rows["directivity_dbi"]).all():
            raise ValueError(f"Nonfinite COMSOL native field at {freq:g} Hz")
        np.testing.assert_allclose(u, rows["intensity_W_per_sr"], rtol=5e-7, atol=0)
        polar = u.reshape(theta_grid.size, phi_grid.size).mean(axis=1) * np.sin(th_rad)
        radiated = 2 * np.pi * simpson(polar, x=th_rad)
        row = summary[np.isclose(summary["frequency_hz"], freq, rtol=1e-12, atol=0)][0]
        np.testing.assert_allclose(radiated, row["native_radiated_W"], rtol=5e-7)
        np.testing.assert_allclose(box["accepted"][i], row["port_accepted_W"], rtol=5e-7)
        np.testing.assert_allclose(10 * np.log10(4 * np.pi * u / radiated), rows["directivity_dbi"], atol=3e-6)
        d = np.empty_like(theta, dtype=float)
        d[target_order] = rows["directivity_dbi"]
        np.testing.assert_allclose(d[theta == 0], row["boresight_directivity_dbi"], atol=3e-6)
        powers.append(radiated)
        patterns.append(d)
    powers = np.asarray(powers)
    return dict(
        box,
        direction=np.stack(patterns),
        radiated=powers,
        power_fraction=powers / box["accepted"],
        far_to_surface_power=powers / box["surface_power"],
        extraction="native COMSOL Efar, 5-degree sphere quadrature",
    )


def cut(run, i, angle):
    t, p = run["theta"], run["phi"]
    # Both meridians contain theta=0. Keep one boresight sample so that the
    # beam RMS gives it the same weight as every other angular sample.
    l, r = np.isclose(p, angle + 180) & ~np.isclose(t, 0), np.isclose(p, angle)
    tl, tr = t[l], t[r]
    il, ir = np.argsort(-tl), np.argsort(tr)
    return np.r_[-tl[il], tr[ir]], np.r_[run["direction"][i, l][il], run["direction"][i, r][ir]]


def forward_lobe(angles, reference_db, drop_db=10.0):
    """Contiguous samples around the forward-hemisphere maximum down to peak − drop."""
    forward = np.flatnonzero(np.abs(angles) <= 90)
    if not len(forward) or not np.isfinite(reference_db[forward]).all():
        raise ValueError("Missing finite forward-hemisphere reference samples")
    peak = forward[np.argmax(reference_db[forward])]
    threshold = reference_db[peak] - drop_db
    lo = hi = peak
    while lo > forward[0] and reference_db[lo - 1] >= threshold:
        lo -= 1
    while hi < forward[-1] and reference_db[hi + 1] >= threshold:
        hi += 1
    return slice(lo, hi + 1)


def add_fem_notch_samples(fem, path):
    """Merge extra solved reflection samples without changing any pattern frequency."""
    if not path.is_file():
        return
    extra = np.genfromtxt(path, names=True, delimiter=",", encoding="utf-8-sig", ndmin=1)
    f = extra["frequency_hz"]
    s = extra["S11_re"] + 1j * extra["S11_im"]
    if not len(f) or not np.isfinite(f).all() or np.any(f <= 0):
        raise ValueError(f"Invalid FEM notch sample frequencies in {path}")
    if not np.isfinite(s).all() or np.any(np.abs(s) > 1.001):
        raise ValueError(f"Invalid FEM notch reflection data in {path}")

    # Keep the original broadband run at any repeated frequency.
    frequencies = list(fem["port_f"])
    coefficients = list(fem["s"])
    for frequency, coefficient in zip(f, s):
        if not np.isclose(frequencies, frequency, rtol=1e-12, atol=0).any():
            frequencies.append(frequency)
            coefficients.append(coefficient)
    order = np.argsort(frequencies)
    fem["port_f"] = np.asarray(frequencies)[order]
    fem["s"] = np.asarray(coefficients)[order]


def write_extraction_check(folder, box, native):
    """Compare the two extraction surfaces/operators on the same solved FEM mesh."""
    with (folder / "horn_fem_extraction_check.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "frequency_Hz",
                "plane",
                "native_boresight_dBi",
                "closed_box_boresight_dBi",
                "closed_box_minus_native_boresight_dB",
                "main_beam_rms_difference_dB",
                "main_beam_max_difference_dB",
                "full_cut_rms_difference_dB",
                "full_cut_max_difference_dB",
                "native_radiated_W",
                "closed_box_radiated_W",
                "closed_box_outward_flux_W",
                "closed_box_radiated_to_native",
                "beam_min_deg",
                "beam_max_deg",
                "beam_sample_count",
            ]
        )
        for i, freq in enumerate(FREQUENCIES):
            for angle, plane in ((90, "E"), (0, "H")):
                t, reference = cut(native, i, angle)
                _, reconstructed = cut(box, i, angle)
                inside = forward_lobe(t, reference)
                delta = reconstructed - reference
                beam = delta[inside]
                writer.writerow(
                    [
                        freq,
                        plane,
                        reference[t == 0].item(),
                        reconstructed[t == 0].item(),
                        delta[t == 0].item(),
                        np.sqrt(np.mean(beam**2)),
                        np.max(abs(beam)),
                        np.sqrt(np.mean(delta**2)),
                        np.max(abs(delta)),
                        native["radiated"][i],
                        box["radiated"][i],
                        box["surface_power"][i],
                        box["radiated"][i] / native["radiated"][i],
                        t[inside.start],
                        t[inside.stop - 1],
                        len(beam),
                    ]
                )


def write_refinement(folder, fem_folder, base_box, base_native=None):
    refined_folder = fem_folder / "refined_10ghz"
    if not refined_folder.is_dir():
        return
    surface = refined_folder / "surface_fields.csv"
    if not surface.is_file():
        surface = refined_folder / "surface_fields.csv.gz"
    base = base_box
    refined = fem_results(surface, refined_folder / "s11.csv", base["theta"], base["phi"], [10e9])
    if base_native is not None:
        refined_native = native_fem_results(refined_folder, refined, frequencies=[10e9])
        if refined_native is not None:
            base, refined = base_native, refined_native
    at_10 = np.flatnonzero(FREQUENCIES == 10e9).item()
    base_s = base["s"][np.flatnonzero(np.isclose(base["port_f"], 10e9, rtol=1e-12, atol=0)).item()]
    refined_s = refined["s"].item()
    with (folder / "horn_fem_refinement_10GHz.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "frequency_Hz",
                "plane",
                "base_boresight_dBi",
                "refined_boresight_dBi",
                "base_S11_real",
                "base_S11_imag",
                "refined_S11_real",
                "refined_S11_imag",
                "base_S11_dB",
                "refined_S11_dB",
                "abs_complex_S11_difference",
                "main_beam_rms_difference_dB",
                "main_beam_max_difference_dB",
                "beam_min_deg",
                "beam_max_deg",
                "beam_sample_count",
                "farfield_extraction",
            ]
        )
        for angle, plane in ((90, "E"), (0, "H")):
            t, coarse = cut(base, at_10, angle)
            _, fine = cut(refined, 0, angle)
            inside = forward_lobe(t, fine)
            delta = coarse[inside] - fine[inside]
            writer.writerow(
                [
                    10e9,
                    plane,
                    coarse[t == 0].item(),
                    fine[t == 0].item(),
                    base_s.real,
                    base_s.imag,
                    refined_s.real,
                    refined_s.imag,
                    20 * np.log10(abs(base_s)),
                    20 * np.log10(abs(refined_s)),
                    abs(refined_s - base_s),
                    np.sqrt(np.mean(delta**2)),
                    np.max(abs(delta)),
                    t[inside.start],
                    t[inside.stop - 1],
                    len(delta),
                    base["extraction"],
                ]
            )


def compare(folder, fem_folder, reference_folder=None):
    ref = reference_folder or folder
    dg, fdtd = [gprmax_results(ref / ("horn_five_band_" + s + ".h5")) for s in ("standalone", "fdtd")]
    hybrid_path = folder / "horn_five_band_hybrid.h5"
    hybrid = gprmax_results(hybrid_path)
    surface = fem_folder / "surface_fields.csv"
    if not surface.is_file():
        surface = fem_folder / "surface_fields.csv.gz"
    box = fem_results(surface, fem_folder / "s11.csv", dg["theta"], dg["phi"])
    native = native_fem_results(fem_folder, box)
    if native is not None:
        write_extraction_check(folder, box, native)
    fem = native if native is not None else box
    write_refinement(folder, fem_folder, box, native)
    add_fem_notch_samples(fem, fem_folder / "notch" / "s11.csv")
    runs = [fem, dg, fdtd, hybrid]
    fem_label = "COMSOL FEM (native Efar)" if native is not None else "COMSOL FEM (closed box)"
    with h5py.File(hybrid_path) as h5:
        hybrid_label = NAMES[3]
        if "ntff" in h5 and "dgtd" in h5:
            formulation = h5["ntff/surface/frequency/band"].attrs["formulation"]
            monitor = "Ramahi" if formulation == "ksir" else "equivalent currents"
            hybrid_label = f"FDTD–DGTD (Yee {monitor})"
    plot_names = (fem_label, *NAMES[1:3], hybrid_label)
    for run in runs:
        np.testing.assert_allclose(run["theta"], dg["theta"])
        np.testing.assert_allclose(run["phi"], dg["phi"])

    fig, axes = plt.subplots(5, 2, figsize=(11, 13), sharex=True, sharey=True, layout="constrained")
    metrics, samples = [], []
    for i, freq in enumerate(FREQUENCIES):
        for j, (angle, plane) in enumerate(((90, "E"), (0, "H"))):
            ax = axes[i, j]
            t, ref = cut(fem, i, angle)
            # Limit dB errors to the contiguous forward beam above peak -10 dB.
            inside = forward_lobe(t, ref)
            for name, label, color, style, run in zip(NAMES, plot_names, COLORS, STYLES, runs):
                _, d = cut(run, i, angle)
                ax.plot(t, d, style, color=color, lw=1.35, label=label)
                delta = d[inside] - ref[inside]
                metrics.append(
                    [
                        freq,
                        name,
                        plane,
                        float(d[t == 0][0]),
                        float(np.sqrt(np.mean(delta**2))),
                        float(np.max(abs(delta))),
                        float(run["power_fraction"][i]),
                        t[inside.start],
                        t[inside.stop - 1],
                        inside.stop - inside.start,
                        fem["extraction"],
                    ]
                )
                samples.extend([freq, name, plane, x, y] for x, y in zip(t, d))
            ax.grid(alpha=0.2)
            ax.set(xticks=np.arange(-180, 181, 45), xlim=(-180, 180), ylim=(-32, 15), yticks=(-30, -20, -10, 0, 10))
            if j == 0:
                ax.set_ylabel(f"{freq/1e9:g} GHz\nDirectivity (dBi)")
            if i == 0:
                ax.set_title(plane + "-plane  ·  " + ("yz" if j == 0 else "xz"))
            if i == 4:
                ax.set_xlabel("Signed angle from boresight (degrees)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    fig.savefig(folder / "horn_fem_patterns.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.05), sharey=True, layout="constrained")
    at_10 = np.flatnonzero(FREQUENCIES == 10e9).item()
    for ax, angle, plane in zip(axes, (90, 0), ("E-plane (yz)", "H-plane (xz)")):
        for name, color, style, run in zip(plot_names, COLORS, STYLES, runs):
            t, directivity = cut(run, at_10, angle)
            ax.plot(t, directivity, style, color=color, lw=1.7, label=name)
        ax.set(
            title="10 GHz · " + plane,
            xlabel="Signed angle from boresight (degrees)",
            xticks=np.arange(-180, 181, 45),
            xlim=(-180, 180),
            ylim=(-25, 15),
        )
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Directivity (dBi)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    fig.savefig(folder / "horn_fem_cuts_10GHz.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), layout="constrained")
    for index, (name, color, style, run) in enumerate(zip(plot_names, COLORS, STYLES, runs)):
        d = run["direction"][:, np.flatnonzero(run["theta"] == 0)[0]]
        axes[0].plot(FREQUENCIES / 1e9, d, style, marker="o" if index == 0 else None, color=color, label=name)
        axes[1].plot(
            run["port_f"] / 1e9, 20 * np.log10(abs(run["s"])), style if index else "o", color=color, label=name
        )
    axes[0].set(ylabel="Boresight directivity (dBi)", xlabel="Frequency (GHz)")
    axes[1].set(ylabel="Feed-plane |S11| (dB)", xlabel="Frequency (GHz)")
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    fig.savefig(folder / "horn_fem_band.png", dpi=170)
    plt.close(fig)
    s_rows = []
    for name, run in zip(NAMES, runs):
        for freq, value in zip(run["port_f"], run["s"]):
            db = 20 * np.log10(abs(value))
            matches = np.flatnonzero(np.isclose(fem["port_f"], freq, rtol=1e-12, atol=0))
            difference, complex_error = "", ""
            if len(matches):
                reference = fem["s"][matches.item()]
                difference = db - 20 * np.log10(abs(reference))
                complex_error = abs(value - reference)
            s_rows.append([freq, name, value.real, value.imag, db, difference, complex_error])
    outputs = {
        "horn_fem_metrics": (
            [
                "frequency_Hz",
                "solver",
                "plane",
                "boresight_dBi",
                "main_beam_rms_error_dB",
                "main_beam_max_error_dB",
                "radiated_to_accepted",
                "beam_min_deg",
                "beam_max_deg",
                "beam_sample_count",
                "FEM_reference_extraction",
            ],
            metrics,
        ),
        "horn_fem_cuts": (["frequency_Hz", "solver", "plane", "signed_theta_deg", "directivity_dBi"], samples),
        "horn_fem_s11": (
            [
                "frequency_Hz",
                "solver",
                "S11_real",
                "S11_imag",
                "S11_dB",
                "S11_dB_minus_FEM_dB",
                "abs_complex_S11_minus_FEM",
            ],
            s_rows,
        ),
        "horn_fem_flux": (
            ["frequency_Hz", "far_to_surface_power", "radiated_to_accepted", "FEM_reference_extraction"],
            zip(
                FREQUENCIES, fem["far_to_surface_power"], fem["power_fraction"], [fem["extraction"]] * len(FREQUENCIES)
            ),
        ),
    }
    for stem, (header, rows) in outputs.items():
        with (folder / (stem + ".csv")).open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("fem_folder", type=Path)
    parser.add_argument("--reference-folder", type=Path)
    args = parser.parse_args()
    compare(args.folder, args.fem_folder, args.reference_folder)
