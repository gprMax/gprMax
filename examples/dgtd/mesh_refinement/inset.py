"""A microstrip-fed inset patch for testing automatic mesh refinement."""

import numpy as np

import gprMax as g


def build_scene(*, mesh_refinement=False):
    scene = g.Scene()
    scene.add(g.TimeWindow(time=4e-9))
    scene.add(g.OMPThreads(n=4))
    region = g.DGTDDomain(p1=(-0.041, -0.043, -0.032), p2=(0.041, 0.043, 0.034))
    region.add(g.PMLThickness(thickness_m=0.010))
    region.add(
        g.DGTDSolver(
            field_order=2,
            time_integrator="lts-ab3",
            mesh_refinement=mesh_refinement,
        )
    )
    region.add(g.DGTDMesh(preset="fine", max_frequency=10e9))

    def sheet(x0, y0, x1, y1, z=1.6):
        region.add(
            g.Plate(
                p1=np.array([x0, y0, z]) * 1e-3, p2=np.array([x1, y1, z]) * 1e-3, material_id="pec"
            )
        )

    for label in ("board", "drive"):
        region.add(g.Material(er=2.2, se=0, mr=1, sm=0, id=label))
    region.add(g.Box(p1=(-0.020, -0.022, 0), p2=(0.020, 0.022, 0.0016), material_id="board"))
    # The drive is a fixed volume of the same dielectric under the strip.
    region.add(g.Box(p1=(-0.0024, -0.020, 0), p2=(0.0024, -0.0185, 0.0016), material_id="drive"))
    sheet(-20, -22, 20, 22, 0)
    sheet(-12, 1, 12, 14)
    sheet(-12, -5.5, -3.6, 1)
    sheet(3.6, -5.5, 12, 1)
    sheet(-2.4, -20, 2.4, 1)
    region.add(g.Waveform(wave_type="ricker", freq=5e9, amp=1, id="pulse"))
    region.add(
        g.VoltageSource(
            p1=(0, -0.01925, 0.0008),
            polarisation="z",
            waveform_id="pulse",
            resistance=50,
            gap="drive",
            id="input",
        )
    )
    scene.add(region)
    return scene


def spectrum(port, frequencies):
    """Complex waves at the same 50 ohm terminal on each mesh."""
    time = port["time"][:]
    v = port["Vtotal"][:]
    ri = 50 * port["Itotal"][:]
    kernel = np.exp(-2j * np.pi * frequencies[:, None] * time)
    inc = kernel @ (v + ri)
    peak = np.max(abs(np.fft.rfft(v + ri)))
    if peak == 0 or np.min(abs(inc)) < 1e-2 * peak:
        raise ValueError("Insufficient incident power")
    return (kernel @ (v - ri)) / inc


FREQUENCIES = np.arange(420, 540) * 1e7


def metrics(h):
    freq = FREQUENCIES
    port = h["ports/input"]
    if (
        not np.isclose(port.attrs["GapLength"], 0.0016)
        or port.attrs["GapVolumeGroup"] != "drive"
        or port.attrs["ReferenceImpedance"] != 50
        or port.attrs["Resistance"] != 50
    ):
        raise ValueError("Changed launch gap or reference impedance")
    # Use the same validity checks as the port FFT. For this nondispersive
    # model, polynomial intervals per wavelength scale exactly as 1/f.
    valid_edge = port["polynomial_intervals_per_wavelength"][1] * port["frequency"][1] / 10
    if valid_edge < freq[-1]:
        return dict(mesh_limit_GHz=valid_edge * 1e-9, valid_band=False)
    s11 = spectrum(port, freq)
    if not np.all(np.isfinite(s11)):
        raise ValueError("Nonfinite reflection")
    i = np.argmin(abs(s11))
    return dict(
        mesh_limit_GHz=valid_edge * 1e-9,
        valid_band=True,
        frequency_GHz=freq[i] * 1e-9,
        min_s11_db=20 * np.log10(abs(s11[i])),
        s11_real=s11.real.tolist(),
        s11_imag=s11.imag.tolist(),
    )
