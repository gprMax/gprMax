"""Shared order colours and elapsed times for the DGTD comparisons."""

import numpy as np


def order_colours():
    """Always map P2 through P6 to the same five coolwarm colours."""
    import matplotlib.pyplot as plt

    return plt.get_cmap("coolwarm")([0.04, 0.31, 0.60, 0.78, 0.96])


def shot_times(results, target):
    """Sum the target shot and, for a subtracted echo, its background."""
    shots = [results[target]]
    if "background" in results:
        shots.append(results["background"])
    return {
        key: np.array([sum(s[m][key] for s in shots) for m in ("mesh", "joint")])
        for key in ("loop_s", "total_s")
    }


def draw_times(ax, times, title, detail=""):
    """Plot the two solves with their setup and output overhead."""
    ink = "#132439"
    loop = np.asarray(times["loop_s"])
    total = np.asarray(times["total_s"])
    labels = ["Mesh only", "Joint hp"]
    ax.set_title(title, loc="left", weight="bold", color=ink, pad=10)
    ax.set_title(detail, loc="right", fontsize=10, color=ink, pad=10)
    ax.barh(labels, loop, height=0.46, color=ink, label="Time loop")
    ax.barh(
        labels,
        total - loop,
        left=loop,
        height=0.46,
        color="#cbd6e7",
        label="Setup and I/O",
    )
    limit = max(total)
    for i, (step, elapsed) in enumerate(zip(loop, total, strict=True)):
        inside = step >= 0.18 * limit
        if inside or elapsed - step >= 0.27 * limit:
            ax.text(
                step / 2 if inside else step + 0.015 * limit,
                i,
                f"{step:.2f} s" if inside else f"Loop {step:.2f} s",
                ha="center" if inside else "left",
                va="center",
                color="white" if inside else ink,
                fontsize=9,
            )
        ax.text(
            elapsed + 0.015 * limit,
            i,
            f"{elapsed:.2f} s",
            va="center",
            color=ink,
            fontsize=10,
        )
    ax.set(ylim=(1.55, -0.87), xlim=(0, 1.22 * limit), xlabel="Elapsed time (s)")
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
