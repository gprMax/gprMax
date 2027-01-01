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
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

from gprMax.utilities.utilities import handle_plot_output

from ..Utilities.outputfiles_merge import _grid_group, get_output_data
from ..Utilities.receiver_identity import (
    natural_key,
    receiver_catalogue,
    receiver_recorded,
    select_receiver,
)
from ..Utilities.trace_time import (
    _missing_columns_are_valid,
    _missing_columns_match,
    receiver_time_offset,
)


def gather_receiver_outputs(filename, rxcomponent, *, return_time_offset=False, grid_path="/"):
    """Gather one component from all receivers without duplicating rx1."""
    with h5py.File(filename, "r") as output:
        grid = _grid_group(output, grid_path)
        rxs = grid.get("rxs", {})
        nrx = int(grid.attrs.get("nrx", 0))
        receivers = [key for key in sorted(rxs, key=natural_key) if receiver_recorded(rxs[key])]
        has_receivers = len(rxs) > 0

    if nrx == 0 or not has_receivers:
        raise ValueError(f"No receivers found in {filename}")
    if not receivers:
        raise ValueError(
            f"No recorded receivers found in {filename}; every receiver has Recorded=false"
        )

    traces = []
    dt = None
    offset = None
    for key in receivers:
        rx = int(key.removeprefix("rx"))
        outputdata, candidate_dt, candidate_offset = get_output_data(
            filename, rx, rxcomponent, return_time_offset=True, grid_path=grid_path
        )
        if dt is not None and (
            not np.isclose(dt, candidate_dt, rtol=1e-12, atol=0.0)
            or not np.isclose(offset, candidate_offset, rtol=1e-12, atol=1e-30)
            or outputdata.shape[0] != traces[0].shape[0]
        ):
            raise ValueError("Gathered receivers have inconsistent sample times")
        dt, offset = candidate_dt, candidate_offset
        traces.append(np.asarray(outputdata))

    if return_time_offset:
        return np.column_stack(traces), dt, offset
    return np.column_stack(traces), dt


def _gathered_columns(output, count):
    recorded = []
    for key in sorted(output.get("rxs", {}), key=natural_key):
        group = output["rxs"][key]
        if not receiver_recorded(group):
            continue
        flags = output.get(f"trace_metadata/rxs/{key}/Recorded")
        if not isinstance(flags, h5py.Dataset):
            return None
        recorded.extend(np.asarray(flags, dtype=bool))
    return np.asarray(recorded) if len(recorded) == count else None


def _validate_missing_traces(filename, outputdata, rxnumber, rxcomponent, trace_group):
    with h5py.File(filename, "r") as output:
        if trace_group == "gathered":
            valid = _missing_columns_match(
                outputdata, _gathered_columns(output, outputdata.shape[1])
            )
        else:
            if trace_group is None:
                path = f"rxs/rx{rxnumber}"
            else:
                path = str(trace_group).strip("/")
                if path.startswith(("name:", "study:", "build:", "rxs/", "rx")) or path.isdigit():
                    path = select_receiver(receiver_catalogue(output), path).path
            group = output.get(path)
            dataset = group.get(rxcomponent) if isinstance(group, h5py.Group) else None
            valid = isinstance(dataset, h5py.Dataset) and _missing_columns_are_valid(
                dataset, outputdata
            )
        if not valid:
            raise ValueError(
                f"Trace data contain NaN or infinite values: {trace_group or rxnumber} in {filename}"
            )


def mpl_plot(
    filename,
    outputdata,
    dt,
    rxnumber,
    rxcomponent,
    show=True,
    trace_group=None,
    time_offset=None,
    output_dir=None,
):
    """Creates a plot of the B-scan.

    Args:
        filename: string of filename (including path) of output file.
        outputdata: array of A-scans, i.e. B-scan data.
        dt: float of temporal resolution of the model.
        rxnumber: int of receiver output number.
        rxcomponent: string of receiver output field/current component.
        show: boolean flag to display the plot interactively; if False, or
            if the current matplotlib backend is not interactive, the plot
            is saved to file instead.
        trace_group: optional HDF5 group for a terminal-voltage B-scan.
        time_offset: physical sample-zero time from the loader. Without it,
            use the legacy receiver component convention (voltage defaults to zero).
        output_dir: Path or str of output directory for saved plots. Defaults
            to None (saving in the same directory as ``filename``).

    Returns:
        plt: matplotlib plot object.
    """

    if output_dir is not None:
        if not str(output_dir).strip():
            raise ValueError("Output directory cannot be empty")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    file = Path(filename)
    outputdata = np.asarray(outputdata)
    if outputdata.ndim != 2 or 0 in outputdata.shape or np.iscomplexobj(outputdata):
        raise ValueError("A B-scan must be a nonempty finite real time-by-trace matrix")
    if not np.isfinite(outputdata).all():
        _validate_missing_traces(file, outputdata, rxnumber, rxcomponent, trace_group)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("B-scan sample interval must be finite and positive")
    time_offset = (
        receiver_time_offset(rxcomponent, dt) if time_offset is None else float(time_offset)
    )
    if not np.isfinite(time_offset):
        raise ValueError("B-scan time offset must be finite")

    trace_id = str(trace_group).strip("/") if trace_group else f"rx{rxnumber}"
    safe_trace_id = trace_id.replace("/", "_")
    fig = plt.figure(
        num=f"{file.stem} - {trace_id}",
        figsize=(20, 10),
        facecolor="w",
        edgecolor="w",
    )
    colour_limit = np.nanmax(np.abs(outputdata))
    if not np.isfinite(colour_limit) or colour_limit == 0:
        colour_limit = 1

    plt.imshow(
        outputdata,
        extent=[
            0,
            outputdata.shape[1],
            time_offset + (outputdata.shape[0] - 0.5) * dt,
            time_offset - 0.5 * dt,
        ],
        interpolation="nearest",
        aspect="auto",
        cmap="seismic",
        vmin=-colour_limit,
        vmax=colour_limit,
    )
    plt.xlabel("Trace number")
    plt.ylabel("Time [s]")

    # Grid properties
    ax = fig.gca()
    ax.grid(which="both", axis="both", linestyle="-.")

    cb = plt.colorbar()
    if "E" in rxcomponent:
        cb.set_label("Field strength [V/m]")
    elif "H" in rxcomponent:
        cb.set_label("Field strength [A/m]")
    elif "I" in rxcomponent:
        cb.set_label("Current [A]")
    elif rxcomponent.startswith("V"):
        cb.set_label("Voltage [V]")

    suffix = f"_{safe_trace_id}"
    save_base = (output_dir / file.name) if output_dir is not None else file
    handle_plot_output(plt, fig, str(save_base), suffix=suffix, show=show, input_filenames=[file])

    return plt


def main(argv=None):
    """Plot B-scan from command-line arguments.

    Args:
        argv: argument list excluding the program name. Defaults to
            ``sys.argv[1:]`` when None, matching ``argparse`` behaviour.

    Returns:
        plt: matplotlib plot object from :func:`mpl_plot`.
    """
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Plots a B-scan image.",
        usage="python -m gprMax.toolboxes.Plotting.plot_Bscan outputfile output",
    )
    parser.add_argument("outputfile", help="name of output file including path")
    parser.add_argument(
        "rx_component",
        help="name of output component to be plotted",
        choices=["Ex", "Ey", "Ez", "Hx", "Hy", "Hz", "Ix", "Iy", "Iz", "Vtotal"],
    )
    parser.add_argument(
        "--trace-group",
        default=None,
        help="trace group (e.g. ports/receive) or receiver selector (e.g. name:surface)",
    )
    parser.add_argument(
        "-gather",
        action="store_true",
        default=False,
        help="gather together all receiver outputs in file",
    )
    parser.add_argument(
        "-save",
        action="store_true",
        default=False,
        help="save plot directly to file, i.e. do not display",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        "--output",
        default=None,
        dest="output_dir",
        help="output directory for saved plots",
    )
    parser.add_argument(
        "--grid",
        default="/",
        help="HDF5 grid path (default: /)",
    )
    args = parser.parse_args(argv)

    if args.output_dir is not None and not str(args.output_dir).strip():
        raise ValueError("Output directory cannot be empty")

    show = not (args.save or args.output_dir is not None)

    if args.trace_group is not None:
        if args.gather:
            parser.error("--trace-group and -gather cannot be used together")
        if args.rx_component != "Vtotal" and not (
            args.trace_group.startswith(("name:", "study:", "build:", "rxs/", "rx"))
            or args.trace_group.strip("/").isdigit()
        ):
            parser.error("--trace-group requires the Vtotal component")
        outputdata, dt, offset = get_output_data(
            args.outputfile,
            1,
            args.rx_component,
            trace_group=args.trace_group,
            return_time_offset=True,
            grid_path=args.grid,
        )
        return mpl_plot(
            args.outputfile,
            outputdata,
            dt,
            1,
            args.rx_component,
            show=show,
            trace_group=args.trace_group,
            time_offset=offset,
            output_dir=args.output_dir,
        )
    elif args.rx_component == "Vtotal":
        parser.error("Vtotal requires --trace-group")
    elif args.gather:
        rxsgather, dt, offset = gather_receiver_outputs(
            args.outputfile, args.rx_component, return_time_offset=True, grid_path=args.grid
        )
        return mpl_plot(
            args.outputfile,
            rxsgather,
            dt,
            1,
            args.rx_component,
            show=show,
            trace_group="gathered",
            time_offset=offset,
            output_dir=args.output_dir,
        )
    else:
        with h5py.File(args.outputfile, "r") as f:
            grid = _grid_group(f, args.grid)
            rxs = grid.get("rxs", {})
            nrx = int(grid.attrs.get("nrx", 0))
            receivers = [key for key in sorted(rxs, key=natural_key) if receiver_recorded(rxs[key])]
            has_receivers = len(rxs) > 0
        if nrx == 0 or not has_receivers:
            raise ValueError(f"No receivers found in {args.outputfile}")
        if not receivers:
            raise ValueError(
                f"No recorded receivers found in {args.outputfile}; every receiver has Recorded=false"
            )
        plotted = None
        for key in receivers:
            rx = int(key.removeprefix("rx"))
            outputdata, dt, offset = get_output_data(
                args.outputfile,
                rx,
                args.rx_component,
                return_time_offset=True,
                grid_path=args.grid,
            )
            plotted = mpl_plot(
                args.outputfile,
                outputdata,
                dt,
                rx,
                args.rx_component,
                show=show,
                time_offset=offset,
                output_dir=args.output_dir,
            )
        return plotted


if __name__ == "__main__":
    main()
