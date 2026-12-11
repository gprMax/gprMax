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

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gprMax.utilities.utilities import fft_power, handle_plot_output
from gprMax.waveforms import Waveform

logger = logging.getLogger(__name__)


def check_timewindow(timewindow, dt):
    """Checks and sets time window and number of iterations.

    Args:
        timewindow: float of time window.
        dt: flost of time discretisation.

    Returns:
        timewindow: float of time window.
        iterations: int of number of interations.
    """

    try:
        finite_dt = bool(np.isfinite(dt))
    except TypeError:
        finite_dt = False
    if not finite_dt or not dt > 0:
        raise ValueError("Time step must be finite and greater than zero")

    # Time window could be a string, float or int, so convert to string then check
    timewindow = str(timewindow)

    try:
        timewindow = int(timewindow)
        if timewindow < 1:
            raise ValueError("Number of iterations must be greater than zero")
        iterations = timewindow
        timewindow = (timewindow - 1) * dt

    except ValueError:
        try:
            timewindow = float(timewindow)
        except ValueError:
            raise ValueError(f"Time window {timewindow!r} is not a valid number")
        if not np.isfinite(timewindow) or timewindow <= 0:
            raise ValueError("Time window must have a finite value greater than zero")
        iterations = int(np.ceil(timewindow / dt)) + 1

    return timewindow, iterations


def mpl_plot(
    w,
    timewindow,
    dt,
    iterations,
    fft=False,
    show=True,
    output_file=None,
    image_format=None,
    dpi=150,
):
    """Plots waveform and prints useful information about its properties.

        This previews the waveform formula evaluated at whole timesteps,
        time = n * dt for n = 0, 1, ..., iterations - 1. It does not read
        simulation outputs or reproduce the sampling and gating applied by
        individual source types, so it may not match a recorded output
        sample-for-sample (e.g. finite-resistance voltage ports store N - 1
        aligned samples, whereas receiver histories store N).

    Args:
        w: Waveform class instance.
        timewindow: float of time window.
        dt: float of time discretisation.
        iterations: int of number of iterations.
        fft: boolean flag to plot FFT.
        show: boolean flag to display the plot interactively; if False, or
            if the current matplotlib backend is not interactive, the plot
            is saved to file instead.
        output_file: Path or str of the output file or directory. Defaults to
            None (which saves to ``Path.cwd() / w.type``).
        image_format: output image format (``'png'``, ``'pdf'``, or ``'svg'``).
            Defaults to None (inferred from ``output_file`` extension when
            present, otherwise ``'png'``).
        dpi: positive integer resolution in dots per inch for saved figures.

    Returns:
        plt: matplotlib plot object.
    """
    resolved_format = image_format
    if output_file is not None:
        raw_str = str(output_file)
        target_str = raw_str.strip()
        if not target_str or output_file == Path(""):
            raise ValueError("Output file path cannot be empty")
        target = Path(output_file)
        if target.is_dir() or raw_str.endswith(("/", "\\")):
            target.mkdir(parents=True, exist_ok=True)
            savefile = target / w.type
        else:
            if target.parent:
                target.parent.mkdir(parents=True, exist_ok=True)
            savefile = target
            if resolved_format is None and target.suffix.lower() in {".png", ".pdf", ".svg"}:
                resolved_format = target.suffix.lower().lstrip(".")
    else:
        savefile = Path.cwd() / w.type
    if resolved_format is None:
        resolved_format = "png"

    # Validate once before bulk sampling.
    w.validate()

    time = np.arange(iterations, dtype=float) * dt
    waveform = np.zeros(len(time))
    timeiter = np.nditer(time, flags=["c_index"])

    while not timeiter.finished:
        waveform[timeiter.index] = w.calculate_value(timeiter[0], dt)
        timeiter.iternext()

    logger.info("Waveform characteristics...")
    logger.info(f"Type: {w.type}")
    logger.info(f"Maximum (absolute) amplitude: {np.max(np.abs(waveform)):g}")

    if w.freq and w.type != "gaussian" and w.type != "impulse":
        logger.info(f"Centre frequency: {w.freq:g} Hz")

    if w.type in [
        "gaussian",
        "gaussiandot",
        "gaussiandotnorm",
        "gaussianprime",
        "gaussiandoubleprime",
    ]:
        delay = 1 / w.freq
        logger.info(f"Time to centre of pulse: {delay:g} s")
    elif w.type in ["gaussiandotdot", "gaussiandotdotnorm", "ricker"]:
        delay = np.sqrt(2) / w.freq
        logger.info(f"Time to centre of pulse: {delay:g} s")
    elif w.type == "gauspulse":
        w.calculate_coefficients()
        logger.info(f"Time to centre of pulse: {w.chi:g} s")
        logger.info("Fractional bandwidth: 0.5 at -6 dB; initial envelope: -60 dB")

    logger.info(f"Time window: {timewindow:g} s ({iterations} iterations)")
    logger.info(f"Time step: {dt:g} s")

    if fft:
        # FFT
        freqs, power = fft_power(waveform, dt)

        # Set plotting range to 4 times frequency at max power of waveform or
        # 4 times the centre frequency
        positive = np.flatnonzero(freqs >= 0)
        if w.type == "impulse":
            pltrange = positive[-1] + 1
        else:
            finite = positive[np.isfinite(power[positive])]
            freqmaxpower = finite[np.argmax(power[finite])] if finite.size else 0
            upper_frequency = 4 * max(freqs[freqmaxpower], w.freq or 0)
            above = np.flatnonzero(freqs > upper_frequency)
            pltrange = above[0] if (above.size and upper_frequency > 0) else positive[-1] + 1
        pltrange = np.s_[0:pltrange]

        fig, (ax1, ax2) = plt.subplots(
            nrows=1, ncols=2, num=w.type, figsize=(20, 10), facecolor="w", edgecolor="w"
        )

        # Plot waveform
        ax1.plot(time, waveform, "r", lw=2)
        ax1.set_xlabel("Time [s]")
        ax1.set_ylabel("Amplitude")

        # Plot frequency spectra
        markerline, stemlines, baseline = ax2.stem(freqs[pltrange], power[pltrange], "-.")
        plt.setp(baseline, "linewidth", 0)
        plt.setp(stemlines, "color", "r")
        plt.setp(markerline, "markerfacecolor", "r", "markeredgecolor", "r")
        ax2.plot(freqs[pltrange], power[pltrange], "r", lw=2)
        ax2.set_xlabel("Frequency [Hz]")
        ax2.set_ylabel("Power [dB]")

    else:
        fig, ax1 = plt.subplots(num=w.type, figsize=(10, 10), facecolor="w", edgecolor="w")

        # Plot waveform
        ax1.plot(time, waveform, "r", lw=2)
        ax1.set_xlabel("Time [s]")
        ax1.set_ylabel("Amplitude")

    # Turn on grid
    [ax.grid(which="both", axis="both", linestyle="-.") for ax in fig.axes]

    handle_plot_output(
        plt,
        fig,
        str(savefile),
        show=show,
        image_format=resolved_format,
        dpi=dpi,
    )

    return plt


def _require_finite(value, name):
    """Reject missing or non-finite CLI numeric arguments."""
    try:
        finite = bool(np.isfinite(value))
    except TypeError:
        finite = False
    if not finite:
        raise ValueError(f"The waveform requires a finite {name}")
    return value


def main(argv=None):
    """Plot a built-in waveform from command-line arguments.

    Args:
        argv: argument list excluding the program name. Defaults to
            ``sys.argv[1:]`` when None, matching ``argparse`` behaviour.
            Accepting it explicitly keeps the CLI testable without
            subprocesses.

    Returns:
        plt: matplotlib plot object from :func:`mpl_plot`.
    """
    logging.basicConfig(format="%(message)s", level=logging.INFO)
    plottable_waveforms = [wave_type for wave_type in Waveform.types if wave_type != "user"]
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Plot built-in waveforms that can be used for sources.",
        usage="python -m gprMax.toolboxes.Plotting.plot_source_wave type amp freq timewindow dt",
    )
    parser.add_argument("type", help="type of waveform", choices=plottable_waveforms)
    parser.add_argument("amp", type=float, help="amplitude of waveform")
    parser.add_argument(
        "freq",
        type=float,
        help="centre frequency of waveform (Hertz); a positive placeholder, "
        "e.g. 1, for impulse, whose frequency is otherwise unused",
    )
    parser.add_argument("timewindow", help="time window to view waveform")
    parser.add_argument("dt", type=float, help="time step to view waveform")
    parser.add_argument("-fft", action="store_true", default=False, help="plot FFT of waveform")
    parser.add_argument(
        "-save",
        action="store_true",
        default=False,
        help="save plot directly to file, i.e. do not display",
    )
    parser.add_argument(
        "-o",
        "--output-file",
        "--output",
        default=None,
        dest="output_file",
        help="output filename or directory for saved plot",
    )
    parser.add_argument(
        "--format",
        choices=("png", "pdf", "svg"),
        default=None,
        help="image format for saved plots (default: png or inferred from -o extension)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="resolution in DPI for saved plots (default: 150)",
    )
    args = parser.parse_args(argv)

    if args.output_file is not None:
        if not str(args.output_file).strip() or args.output_file == Path(""):
            raise ValueError("Output file path cannot be empty")

    if args.type.lower() not in plottable_waveforms:
        raise ValueError(f"The waveform must have one of: {', '.join(plottable_waveforms)}")
    _require_finite(args.amp, "amplitude")
    # Impulse needs a positive placeholder too, though its value is unused.
    _require_finite(args.freq, "excitation frequency greater than zero")
    if not args.freq > 0:
        raise ValueError("The waveform requires a finite excitation frequency greater than zero")
    _require_finite(args.dt, "time step greater than zero")
    if not args.dt > 0:
        raise ValueError("Time step must be finite and greater than zero")

    # Create waveform instance
    w = Waveform()
    w.type = args.type
    w.amp = args.amp
    w.freq = args.freq

    timewindow, iterations = check_timewindow(args.timewindow, args.dt)
    return mpl_plot(
        w,
        timewindow,
        args.dt,
        iterations,
        fft=args.fft,
        show=not (args.save or args.output_file is not None),
        output_file=args.output_file,
        image_format=args.format,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
