"""Compare line and cylindrical feeds on a 50 mm dipole in DGTD, FDTD, COMSOL RF and CST."""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


DATA = Path(__file__).parent / "results"


def load(path):
    values = np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(5), ndmin=2)
    f, r, x, real, imag = values.T
    z, s = r + 1j * x, real + 1j * imag
    if not np.isfinite(values).all() or not np.all(np.diff(f) > 0):
        raise ValueError(f"Expected finite samples in increasing frequency order in {path}")
    np.testing.assert_allclose(s, (z - 50) / (z + 50))
    return f / 1e9, z, s


def load_cst(path):
    """Read the broadband curve and the flag for each directly solved frequency."""
    spectrum = load(path)
    solved = np.loadtxt(path, delimiter=",", skiprows=1, usecols=5)
    if not np.isin(solved, [0, 1]).all() or not solved.any():
        raise ValueError(f"Expected CST solver sample flags in {path}")
    return spectrum, np.flatnonzero(solved)


def compare(line, volume, fdtd, comsol, output, *, cst=DATA / "cst.csv"):
    f, z, s = load(comsol)
    if not np.array_equal(f, np.linspace(2, 3, 9)):
        raise ValueError("Expected nine COMSOL samples from 2 to 3 GHz at 125 MHz intervals.")
    sweep, samples = load_cst(cst)
    spectra = {"CST": sweep, "comsol": (f, z, s)}
    for key, path, solver, feed in [
        ("line", line, "DGTD", "regularized line"),
        ("volume", volume, "DGTD", "cylinder"),
        ("fdtd", fdtd, "FDTD", "voxelized cylinder"),
    ]:
        fd, zd, sd = load(path)
        band = (fd >= f[0]) & (fd <= f[-1])
        fd, zd, sd = fd[band], zd[band], sd[band]
        shared = np.isin(fd, f)
        if not np.array_equal(fd[shared], f):
            raise ValueError(f"{path} must include every COMSOL frequency.")
        dz, ds = abs(zd[shared] / z - 1), abs(sd[shared] - s)
        print(
            f"{solver} {feed} vs COMSOL, max relative difference in Z {dz.max():.3%} "
            f"at {f[dz.argmax()]} GHz, max absolute difference in S11 {ds.max():.6f} "
            f"at {f[ds.argmax()]} GHz"
        )
        spectra[key] = fd, zd, sd
    draw(spectra, samples, output)


def table(ax, spectra, styles):
    """List the port values at the centre of the comparison band."""
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Port response at 2.5 GHz", loc="left", fontsize=12, pad=8)
    xcols = [0.045, 0.595, 0.765, 0.978]
    for col, label in enumerate(["Solver and feed", "R (Ω)", "X (Ω)", "|S₁₁| (dB)"]):
        ax.text(
            xcols[col],
            0.893,
            label,
            fontsize=10.2,
            color=MUTED,
            fontweight="bold",
            ha="right" if col else "left",
        )
    for i, (key, (name, col, _, marker)) in enumerate(styles.items()):
        freq, imp, refl = spectra[key]
        centre = np.flatnonzero(freq == 2.5)
        if centre.size != 1:
            raise ValueError(f"Missing 2.5 GHz sample for {name}")
        j = centre[0]
        y = 0.817 - i * 0.16
        ax.axhline(y, color="#dce5eb", lw=0.8)
        ax.plot(0.016, y - 0.077, color=col, marker=marker, **MARKER_STYLE)
        for k, value in enumerate(
            [
                name,
                f"{imp[j].real:.2f}",
                f"{imp[j].imag:.2f}",
                f"{20*np.log10(abs(refl[j])):.2f}".replace("-", "−"),
            ]
        ):
            ax.text(
                xcols[k],
                y - 0.077,
                value,
                ha="right" if k else "left",
                va="center",
                fontsize=10.8,
                color=INK,
            )
    ax.axhline(0.025, color="#dce5eb", lw=0.8)


INK = "#112C40"
MUTED = "#415a70"
MARKER_STYLE = {"markersize": 5.8, "markeredgewidth": 1.4, "markerfacecolor": "none"}
STYLES = {
    "line": ("DGTD · regularized line", "#1666A7", (0, (4, 2.5)), "o"),
    "volume": ("DGTD · cylinder", "#BC690B", "-", "s"),
    "fdtd": ("FDTD · cylinder", "#79519F", (0, (1, 1.6)), "^"),
    "comsol": ("COMSOL · cylinder", "#087862", "none", "D"),
    "CST": ("CST · two-point line port", "#975463", "-", "v"),
}


@mpl.rc_context(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
    }
)
def draw(spectra, samples, output):
    fig, axs = plt.subplots(2, 2, figsize=(12.8, 8.15))
    fig.subplots_adjust(left=0.073, right=0.967, bottom=0.09, top=0.78, wspace=0.20, hspace=0.48)
    fig.text(0.5, 0.935, "50 mm PEC dipole", ha="center", fontsize=22, fontweight="bold")
    fig.text(
        0.5,
        0.891,
        "Two 23 mm rods   ·   4 × 4 mm cross section   ·   4 mm vacuum gap   ·   50 Ω reference",
        ha="center",
        fontsize=11,
        color=MUTED,
    )
    axes = list(axs.flat)[:3]
    common = spectra["comsol"][0]
    keys = []
    for key, (name, col, ls, marker) in STYLES.items():
        freq, imp, refl = spectra[key]
        marked = samples if key == "CST" else np.isin(freq, common)
        db = 20 * np.log10(abs(refl))
        for ax, y in zip(axes, (imp.real, imp.imag, db)):
            # Draw solid lines beneath the broken lines so that both feeds remain visible.
            ax.plot(freq, y, color=col, ls=ls, lw=1.9, zorder=2 if ls == "-" else 3)
            ax.plot(
                freq[marked],
                y[marked],
                color=col,
                ls="none",
                marker=marker,
                zorder=4,
                **MARKER_STYLE,
            )
        keys.append(
            Line2D([], [], lw=1.9, ls=ls, color=col, marker=marker, label=name, **MARKER_STYLE)
        )
    fig.legend(
        handles=keys,
        loc="center",
        bbox_to_anchor=(0.5, 0.845),
        ncol=5,
        frameon=False,
        fontsize=10.7,
        handlelength=2.7,
        columnspacing=1.35,
    )
    for i, (ax, title, limits, ticks) in enumerate(
        zip(
            axes,
            ["Resistance (Ω)", "Reactance (Ω)", "Reflection  |S₁₁|  (dB)"],
            [(20, 125), (-75, 125), (-24, 0)],
            [np.arange(20, 121, 20), np.arange(-50, 101, 50), np.arange(-20, 1, 5)],
        )
    ):
        ax.set_title(title, loc="left", fontsize=12, pad=8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#adbfcd")
        ax.tick_params(length=0, pad=6)
        ax.set_yticks(ticks)
        ax.set_ylim(*limits)
        ax.set_xticks(np.arange(2, 3.01, 0.2))
        ax.set_xlim(1.985, 3.015)
        ax.grid(axis="y", color="#dce5eb", lw=0.85)
        ax.set_axisbelow(True)
        if i == 1:
            ax.axhline(0, color="#9aafbf", lw=1.05)
        ax.set_xlabel("Frequency (GHz)", labelpad=5)
    table(axs[1, 1], spectra, STYLES)
    fig.savefig(output, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--line", type=Path, default=DATA / "line.csv")
    parser.add_argument("--volume", type=Path, default=DATA / "volume.csv")
    parser.add_argument("--fdtd", type=Path, default=DATA / "fdtd.csv")
    parser.add_argument("--comsol", type=Path, default=DATA / "comsol_1.csv")
    parser.add_argument("--cst", type=Path, default=DATA / "cst.csv")
    parser.add_argument("--output", type=Path, default=Path("dipole.png"))
    args = parser.parse_args()
    compare(args.line, args.volume, args.fdtd, args.comsol, args.output, cst=args.cst)
