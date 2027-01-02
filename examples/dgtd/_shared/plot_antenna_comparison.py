"""Plot antenna reflection or principal-plane directivity for the comparison models."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

ANTENNAS = ("loop_antenna", "siw_slot_antenna")
INK, BLUE, ORANGE = "#163348", "#1556aa", "#c4471d"


def read_samples(antenna, solver, kind, path=None):
    """Load a saved table or a replacement CSV exported by the solver."""
    folder = Path(__file__).resolve().parents[1] / antenna
    if path is None:
        with np.load(folder / "results" / "comparison.npz", allow_pickle=False) as data:
            return data[f"{solver}_{kind}"]
    # Keep decimal points in frequency labels such as xz_3.125GHz_dBi.
    with path.open(encoding="utf8") as stream:
        columns = stream.readline().strip().split(",")
        return np.loadtxt(
            stream, delimiter=",", dtype=[(col, float) for col in columns], ndmin=1
        )


def series(antenna, dgtd_path, comsol_path, cst):
    """Use the reference solver for the selected antenna."""
    yield "DGTD", BLUE, "-", "dgtd", dgtd_path
    if antenna == "siw_slot_antenna":
        if comsol_path is not None:
            raise ValueError("Use a CST reference for the SIW slot antenna")
        yield "CST", "#00805e", "-.", "cst", cst
    else:
        yield "COMSOL", ORANGE, "--", "comsol", comsol_path


def read_trace(antenna, solver, path):
    data = read_samples(antenna, solver, "s11", path)
    f = data["frequency_hz"] / 1e9
    s = data["S11_real"] + 1j * data["S11_imag"]
    if (
        len(f) < 2
        or not np.isfinite(f).all()
        or not np.all(np.diff(f) > 0)
        or not np.isfinite(s).all()
    ):
        raise ValueError(
            f"Expected increasing frequencies and finite complex S11 for {solver} in {antenna}"
        )
    return f, s


def draw_reflection(ax, antenna, dgtd_path=None, comsol_path=None, *, cst=None):
    loop = antenna == "loop_antenna"
    title = (
        "Loop antenna  ·  50 Ω" if loop else "SIW slot antenna  ·  9.84 mm taper"
    )
    ax.set_title(title, loc="left", weight="bold", color=INK, fontsize=15, pad=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#a3b5c1")
    ax.tick_params(colors=INK)
    ax.grid(color="#dde6ec", linewidth=0.8)
    ax.set_axisbelow(True)
    for solver, color, style, key, path in series(antenna, dgtd_path, comsol_path, cst):
        f, s = read_trace(antenna, key, path)
        db = 20 * np.log10(abs(s))
        i = db.argmin()
        label = f"{solver}    {f[i]:.3f} GHz    {db[i]:.2f} dB"
        ax.plot(
            f,
            db,
            style,
            color=color,
            lw=2,
            marker="o" if solver == "COMSOL" else None,
            ms=4,
            mfc="white",
            label=label,
        )
    ax.set(
        xlim=(2, 4.25) if loop else (8, 12),
        xlabel="Frequency (GHz)",
        ylabel=r"$|S_{11}|$ (dB)",
    )
    ax.set_ylim(top=0)
    ax.legend(
        loc="upper right" if loop else "lower left",
        title="Sampled minima",
        fontsize=10,
        alignment="left",
        frameon=False,
        handlelength=2.5,
    )


def draw_patterns(antenna, dgtd_path=None, comsol_path=None, *, cst=None):
    loop = antenna == "loop_antenna"
    traces = []
    for solver, color, style, key, path in series(antenna, dgtd_path, comsol_path, cst):
        samples = read_samples(antenna, key, "cuts", path)
        if not traces:
            columns = samples.dtype.names
        elif samples.dtype.names != columns:
            raise ValueError("The planes and frequencies must match across solvers")
        values = np.column_stack([samples[col] for col in columns])
        if (
            len(values) < 2
            or not np.isfinite(values).all()
            or not np.all(np.diff(values[:, 0]) > 0)
        ):
            raise ValueError(
                f"The {solver} cuts must be finite and ordered by increasing angle"
            )
        if not traces:
            degrees = values[:, 0]
        elif not np.array_equal(values[:, 0], degrees):
            raise ValueError("Use the same angular samples for each solver")
        traces.append((solver, color, style, values))
    angles = np.deg2rad(degrees)
    count = (len(columns) - 1) // 2
    if columns[0] != "angle_deg" or count < 1 or len(columns) != 1 + 2 * count:
        raise ValueError("Expected two planes with one column per frequency")
    for xz, yz in zip(columns[1 : count + 1], columns[count + 1 :]):
        if (
            not xz.startswith("xz_")
            or not xz.endswith("GHz_dBi")
            or yz != "yz_" + xz[3:]
        ):
            raise ValueError("Expected matching xz and yz directivity cuts in dBi")
    peak = max(values[:, 1:].max() for _, _, _, values in traces)
    upper = max(8, 4 * np.ceil(peak / 4))
    fig = Figure(figsize=(3.25 * count + 0.7, 7.3))
    fig.subplots_adjust(
        left=0.095, right=0.97, top=0.82, bottom=0.085, hspace=0.31, wspace=0.32
    )
    title = "Loop antenna" if loop else "SIW slot antenna  ·  9.84 mm taper"
    fig.text(
        0.035,
        0.935,
        f"{title}  ·  Directivity (dBi)",
        color=INK,
        weight="bold",
        fontsize=16,
    )
    for row, plane in enumerate(("xz", "yz")):
        for col in range(count):
            i = 1 + row * count + col
            ax = fig.add_subplot(2, count, i, projection="polar")
            if row == 0:
                label = columns[i].split("_")[1].replace("GHz", " GHz")
                ax.set_title(label, pad=11, color=INK, weight="bold")
            if col == 0:
                ax.text(
                    -0.26,
                    0.5,
                    plane,
                    transform=ax.transAxes,
                    fontsize=14,
                    weight="bold",
                    color=INK,
                    ha="center",
                    va="center",
                )
            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)
            ax.set_thetagrids(
                np.arange(0, 360, 45),
                ["0°", "45°", "90°", "135°", "180°", "−135°", "−90°", "−45°"],
            )
            ax.set_rlim(-24, upper)
            ax.set_rticks(np.arange(-16, upper, 8))
            ax.set_rlabel_position(6)
            ax.tick_params(labelsize=8, colors=INK)
            ax.grid(color="#ccd8df")
            ax.spines["polar"].set_color("#90a2af")
            for solver, color, style, values in traces:
                ax.plot(
                    angles,
                    np.maximum(values[:, i], -24),
                    color=color,
                    lw=1.9,
                    ls=style,
                    label=solver,
                )
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.978),
        frameon=False,
        ncol=len(traces),
        handlelength=3,
    )
    fig.text(
        0.52,
        0.012,
        f"0° points along +z. Positive angles turn towards +x or +y. The radial scale spans −24 to +{upper:g} dBi.",
        ha="center",
        color=INK,
        fontsize=9,
    )
    return fig


def draw_sweeps(antenna, dgtd_path=None, comsol_path=None, *, cst=None):
    names = ANTENNAS if antenna == "both" else (antenna,)
    fig = Figure(figsize=(7.4 * len(names), 4.8), layout="constrained")
    axes = fig.subplots(1, len(names), squeeze=False)[0]
    for name, ax in zip(names, axes):
        draw_reflection(ax, name, dgtd_path, comsol_path, cst=cst)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("antenna", choices=(*ANTENNAS, "both"))
    parser.add_argument(
        "--far-field",
        action="store_true",
        help="Compare xz and yz directivity cuts in dBi",
    )
    parser.add_argument("--dgtd", type=Path)
    parser.add_argument("--comsol", type=Path)
    parser.add_argument(
        "--cst", type=Path, help="CST reflection or directivity CSV for the SIW"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.cst and args.antenna != "siw_slot_antenna":
        parser.error("--cst applies to the SIW slot antenna only")
    if args.comsol and args.antenna != "loop_antenna":
        parser.error("--comsol applies to the loop antenna only")
    if args.antenna == "both" and (args.dgtd or args.far_field):
        parser.error("Choose a single antenna for directivity cuts or custom inputs")
    draw = draw_patterns if args.far_field else draw_sweeps
    figure = draw(args.antenna, args.dgtd, args.comsol, cst=args.cst)
    output = args.output or Path(
        "far_field.png" if args.far_field else "comparison.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=175)
    return figure


if __name__ == "__main__":
    main()
