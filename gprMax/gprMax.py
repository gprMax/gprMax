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

import gprMax.config as config

from ._version import __version__, codename
from .contexts import Context
from .utilities.logging import logging_config

# Arguments (used for API) and their default values (used for API and CLI)
args_defaults = {
    "scenes": None,
    "inputfile": None,
    "outputfile": None,
    "n": 1,
    "i": None,
    "taskfarm": False,
    "mpi": None,
    "gpu": None,
    "opencl": None,
    "metal": None,
    "cpu_precision": "single",
    "gpu_precision": "single",
    "subgrid": False,
    "autotranslate": False,
    "geometry_only": False,
    "geometry_fixed": False,
    "allow_underresolved": False,
    "strict": False,
    "study": None,
    "write_processed": False,
    "show_progress_bars": False,
    "hide_progress_bars": False,
    "log_level": 20,  # Level DEBUG = 10; INFO = 20; BASIC = 25
    "log_file": False,
    "log_all_ranks": False,
}

# Argument help messages (used for CLI argparse)
help_msg = {
    "scenes": (
        "(list, req): Scenes to run the model. Multiple scene objects can given in order to run"
        " multiple simulation runs. Each scene must contain the essential simulation objects"
    ),
    "inputfile": "(str, req): Input file path. Can also run simulation by providing an input file.",
    "outputfile": "(str, opt): File path to the output data file.",
    "n": "(int, opt): Number of required simulation runs.",
    "i": (
        "(int, opt): Model number to start/restart simulation from. It would typically be used to"
        " restart a series of models from a specific model number. For ordinary runs n is a"
        " count, not the final model number: i=45, n=16 runs A-scans 45 through 60."
    ),
    "taskfarm": (
        "(bool, opt): Flag to use Message Passing Interface (MPI) task farm. This option is most"
        " usefully combined with n to allow individual models to be farmed out using a MPI task"
        " farm, e.g. to create a B-scan with 60 traces and use MPI to farm out each trace. For"
        " further details see the performance section of the User Guide."
    ),
    "mpi": (
        "(list, opt): Flag to use Message Passing Interface (MPI) to divide the model between MPI"
        " ranks. Three integers should be provided to define the number of MPI processes (min 1) in"
        " the x, y, and z dimensions."
    ),
    "gpu": (
        "(list/bool, opt): Flag to use NVIDIA GPU or list of NVIDIA GPU device ID(s) for specific"
        " GPU card(s)."
    ),
    "opencl": (
        "(list/bool, opt): Flag to use OpenCL or list of OpenCL device ID(s) for specific compute"
        " device(s)."
    ),
    "metal": "(list/bool, opt): Flag to use Apple Metal or list of Apple Metal GPU device ID(s) for specific GPU card(s).",
    "cpu_precision": (
        "(str, opt): Precision (single/double) for the CPU solver. Defaults to single to"
        " preserve memory. Ignored if a GPU solver is used. Refining Yee subgrids force"
        " double. Ratio-one regions and the Yee grid hosting DGTD inherit this setting."
        " CPU DGTD fields default to double precision."
    ),
    "gpu_precision": (
        "(str, opt): GPU precision (single by default). CUDA and OpenCL also support"
        " double for Yee fields. CUDA DGTD fields default to double precision."
        " Metal double uses software binary64 and OpenMP. Ignored on CPU."
    ),
    "subgrid": "(bool, opt): Enable HSG subgrids. Omit for a DGTD subgrid alone.",
    "autotranslate": (
        "(bool, opt): For sub-gridding - auto translate objects with main grid coordinates to their"
        " equivalent local grid coordinate within the subgrid. If this option is off users must"
        " specify sub-grid object point within the global subgrid space."
    ),
    "geometry_only": (
        "(bool, opt): Build a model and produce any geometry views but do not run the simulation."
    ),
    "geometry_fixed": (
        "(bool, opt): Run a series of models where the geometry does not change between models."
    ),
    "allow_underresolved": (
        "(bool, opt): Warn instead of stopping when the pre-solve wavelength-sampling check"
        " finds an under-resolved mesh. For intentional resolution experiments only;"
        " does not disable stability checks or output-validity limits."
    ),
    "write_processed": (
        "(bool, opt): Writes another input file after any Python code (#python blocks) and in the"
        " original input file has been processed."
    ),
    "show_progress_bars": (
        "(bool, opt): Forces progress bars to be displayed - by default, progress bars are"
        " displayed when the log level is info (20) or less."
    ),
    "hide_progress_bars": (
        "(bool, opt): Forces progress bars to be hidden - by default, progress bars are hidden when"
        " the log level is greater than info (20)."
    ),
    "log_level": "(int, opt): Level of logging to use.",
    "log_file": "(bool, opt): Write logging information to file.",
    "log_all_ranks": (
        "(bool, opt): Write logging information from all MPI ranks. Default behaviour only provides"
        " log output from rank 0. When used with --log-file, each rank will write to an individual"
        " file."
    ),
}


def _existing_input_file(value: str) -> Path:
    """Return an input path or raise an argparse-friendly error."""

    path = Path(value).expanduser()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"input file does not exist: {value}")
    return path


class _DefaultPrecision(str):
    """Distinguish an omitted precision from an explicit request for single."""


def run(
    scenes=args_defaults["scenes"],
    inputfile=args_defaults["inputfile"],
    outputfile=args_defaults["outputfile"],
    n=args_defaults["n"],
    i=args_defaults["i"],
    taskfarm=args_defaults["taskfarm"],
    mpi=args_defaults["mpi"],
    gpu=args_defaults["gpu"],
    opencl=args_defaults["opencl"],
    metal=args_defaults["metal"],
    cpu_precision=_DefaultPrecision(args_defaults["cpu_precision"]),
    gpu_precision=_DefaultPrecision(args_defaults["gpu_precision"]),
    subgrid=args_defaults["subgrid"],
    autotranslate=args_defaults["autotranslate"],
    geometry_only=args_defaults["geometry_only"],
    geometry_fixed=args_defaults["geometry_fixed"],
    study=args_defaults["study"],
    write_processed=args_defaults["write_processed"],
    show_progress_bars=args_defaults["show_progress_bars"],
    hide_progress_bars=args_defaults["hide_progress_bars"],
    log_level=args_defaults["log_level"],
    log_file=args_defaults["log_file"],
    log_all_ranks=args_defaults["log_all_ranks"],
    allow_underresolved=args_defaults["allow_underresolved"],
    strict=args_defaults["strict"],
):
    """Entry point for application programming interface (API).

    Runs the simulation for the given list of scenes.

    Args:
        strict: if True, reject inactive scene settings on the selected
            domain. Normally they produce a warning. Automatic numerical
            settings are reported in either mode.
        scenes: list of complete Scene definitions. A single entry is reused
            for all n runs, equivalently to [scene] * n; it is rebuilt unless
            geometry_fixed=True. A list with multiple entries supplies one
            definition per run and must contain at least n entries when
            rebuilding. Additional entries are ignored with a warning.
            Geometry reuse builds only the first Scene. Each Scene must
            contain the essential simulation objects.
        inputfile: optional string for input file path. Can also run
            simulation by providing an input file.
        outputfile: string for file path to the output data file
        n: optional positive int for number of required simulation runs
            (default 1; not inferred from the Scene-list length). Studies
            determine their own case count.
        i: optional int for model number to start/restart simulation
            from. For ordinary runs, n is the number of models to execute,
            not the final model number: i=45, n=16 runs A-scans 45 through
            60. Study-managed case counts follow the study's restart rules.
        taskfarm: optional boolean flag to use Message Passing Interface
            (MPI) task farm. This option is most usefully combined with
            n to allow individual models to be farmed out using a MPI
            task farm, e.g. to create a B-scan with 60 traces and use
            MPI to farm out each trace. For further details see the
            performance section of the User Guide.
        mpi: optional flag to use Message Passing Interface (MPI) to
            divide the model between MPI ranks. Three integers should be
            provided to define the number of MPI processes (min 1) in
            the x, y, and z dimensions.
        gpu: optional list/boolean to use NVIDIA GPU or list of NVIDIA
            GPU device ID(s) for specific GPU card(s).
        opencl: optional list/boolean to use OpenCL or list of OpenCL
            device ID(s) for specific compute device(s).
        metal: optional list/boolean to use Apple Metal or list of Apple
            Metal GPU device ID(s) for specific GPU card(s).
        cpu_precision: optional string, "single" or "double", precision
            for the CPU solver. Defaults to "single" to preserve memory -
            ignored if a GPU solver is used. Refining Yee subgrids force
            double. Ratio-one regions and the Yee grid hosting DGTD inherit
            this setting. CPU DGTD fields default to double precision.
            For standalone DGTD use DGTDSolver(precision="mixed") to store
            FP32 fields with FP64 operator arithmetic.
        gpu_precision: optional GPU precision, "single" by default.
            CUDA and OpenCL also support "double" for Yee fields.
            CUDA DGTD fields default to double precision. Standalone
            DGTDSolver(precision="mixed") uses FP32 fields with FP64
            operator arithmetic. Metal uses native single precision by default.
            Double precision selects software binary64 on Metal with OpenMP.
            Ignored if the CPU solver is used.
        subgrid: optional boolean to enable HSG subgrids. Omit for a
            DGTD subgrid alone.
        autotranslate: optional boolean for sub-gridding to auto
            translate objects with main grid coordinates to their
            equivalent local grid coordinate within the subgrid. If this
            option is off users must specify sub-grid object point
            within the global subgrid space.
        geometry_only: optional boolean to build a model and produce any
            geometry views but do not run the simulation.
        geometry_fixed: optional boolean to run a series of models where
            the geometry does not change between models.
        study: optional Study instance defining validated per-run object
            states while reusing one geometry.
        write_processed: optional boolean to write another input file
            after any #python blocks (which are deprecated) in the
            original input file has been processed.
        show_progress_bars: optional boolean to force progress bars to
            be displayed - by default, progress bars are displayed when
            the log level is info (20) or less.
        hide_progress_bars: optional boolean to force progress bars to
            be hidden - by default, progress bars are hidden when the
            log level is greater than info (20).
        log_level: optional int for level of logging to use.
        log_file: optional boolean to write logging information to file.
        log_all_ranks: optional boolean to write logging information
            from all MPI ranks. Default behaviour only provides log
            output from rank 0. When used with --log-file, each ran
            will write to an individual file.
        allow_underresolved: optional boolean, default False. Warn rather
            than stop when the pre-solve wavelength-sampling check finds
            insufficient spatial resolution. This research override does
            not change the mesh, timestep, material stability checks or
            frequency-domain output-validity limits.
    """

    args = argparse.Namespace(
        **{
            "scenes": scenes,
            "inputfile": inputfile,
            "outputfile": outputfile,
            "n": n,
            "i": i,
            "taskfarm": taskfarm,
            "mpi": mpi,
            "gpu": gpu,
            "opencl": opencl,
            "metal": metal,
            "cpu_precision": cpu_precision,
            "gpu_precision": gpu_precision,
            "subgrid": subgrid,
            "autotranslate": autotranslate,
            "geometry_only": geometry_only,
            "geometry_fixed": geometry_fixed,
            "study": study,
            "write_processed": write_processed,
            "show_progress_bars": show_progress_bars,
            "hide_progress_bars": hide_progress_bars,
            "log_level": log_level,
            "log_file": log_file,
            "log_all_ranks": log_all_ranks,
            "allow_underresolved": allow_underresolved,
            "strict": strict,
        }
    )

    args._explicit_precision = {}
    for key in ("cpu_precision", "gpu_precision"):
        value = getattr(args, key)
        if isinstance(value, _DefaultPrecision):
            setattr(args, key, str(value))
        else:
            args._explicit_precision[key] = value
    return run_main(args)


def cli():
    """Entry point for command line interface (CLI)."""

    # Parse command line arguments
    parser = argparse.ArgumentParser(
        prog="gprMax", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=f"gprMax {__version__} ({codename})",
    )
    parser.add_argument("inputfile", type=_existing_input_file, help=help_msg["inputfile"])
    parser.add_argument("-outputfile", "-o", help=help_msg["outputfile"])
    parser.add_argument("-n", default=args_defaults["n"], type=int, help=help_msg["n"])
    parser.add_argument("-i", type=int, help=help_msg["i"])
    parser.add_argument(
        "--taskfarm",
        "-t",
        action="store_true",
        default=args_defaults["taskfarm"],
        help=help_msg["taskfarm"],
    )
    parser.add_argument(
        "--mpi",
        type=int,
        action="store",
        nargs=3,
        default=args_defaults["mpi"],
        help=help_msg["mpi"],
    )
    parser.add_argument("-gpu", type=int, action="append", nargs="*", help=help_msg["gpu"])
    parser.add_argument("-opencl", type=int, action="append", nargs="*", help=help_msg["opencl"])
    parser.add_argument("-metal", type=int, action="append", nargs="*", help=help_msg["metal"])
    parser.add_argument(
        "-cpu_precision",
        choices=["single", "double"],
        default=args_defaults["cpu_precision"],
        help=help_msg["cpu_precision"],
    )
    parser.add_argument(
        "-gpu_precision",
        choices=["single", "double"],
        default=args_defaults["gpu_precision"],
        help=help_msg["gpu_precision"],
    )
    parser.add_argument(
        "--geometry-only",
        action="store_true",
        default=args_defaults["geometry_only"],
        help=help_msg["geometry_only"],
    )
    parser.add_argument(
        "--geometry-fixed",
        action="store_true",
        default=args_defaults["geometry_fixed"],
        help=help_msg["geometry_fixed"],
    )
    parser.add_argument(
        "--allow-underresolved",
        action="store_true",
        default=args_defaults["allow_underresolved"],
        help=help_msg["allow_underresolved"],
    )
    parser.add_argument(
        "--write-processed",
        action="store_true",
        default=args_defaults["write_processed"],
        help=help_msg["write_processed"],
    )
    parser.add_argument(
        "--show-progress-bars",
        action="store_true",
        default=args_defaults["show_progress_bars"],
        help=help_msg["show_progress_bars"],
    )
    parser.add_argument(
        "--hide-progress-bars",
        action="store_true",
        default=args_defaults["hide_progress_bars"],
        help=help_msg["hide_progress_bars"],
    )
    parser.add_argument(
        "--log-level", type=int, default=args_defaults["log_level"], help=help_msg["log_level"]
    )
    parser.add_argument(
        "--log-file",
        action="store_true",
        default=args_defaults["log_file"],
        help=help_msg["log_file"],
    )
    parser.add_argument(
        "--log-all-ranks",
        action="store_true",
        default=args_defaults["log_all_ranks"],
        help=help_msg["log_all_ranks"],
    )
    args = parser.parse_args()

    results = run_main(args)

    return results


def run_main(args):
    """Runs simulation contexts. Called by either API or CLI.

    Args:
        args: namespace with arguments from either API or CLI.

    Returns:
        results: dict that can contain useful results/data from
            simulation. Enables these to be propagated to calling
            script.
    """

    from gprMax.studies import preflight_study_args

    preflight_study_args(args)
    results = {}

    # Validate optional MPI support before MPI-aware logging or simulation
    # configuration can access the runtime.
    if args.taskfarm:
        from gprMax.mpi_support import require_mpi

        require_mpi("MPI task farming")
    elif args.mpi is not None:
        from gprMax.mpi_support import require_mpi

        require_mpi("MPI domain decomposition")

    logging_config(
        level=args.log_level,
        log_file=args.log_file,
        mpi_logger=args.mpi is not None,
        log_all_ranks=args.log_all_ranks,
    )
    config.sim_config = config.SimulationConfig(args)
    if getattr(args, "scenes", None):
        from .scene_settings import prepare_run

        prepare_run(config.sim_config)

    # MPI taskfarm running with (OpenMP/CUDA/OpenCL)
    if config.sim_config.args.taskfarm:
        from gprMax.contexts import TaskfarmContext

        context = TaskfarmContext()
    # MPI running to divide model between ranks
    elif config.sim_config.args.mpi is not None:
        from gprMax.contexts import MPIContext

        context = MPIContext()
    # Standard running (OpenMP/CUDA/OpenCL/Metal)
    else:
        context = Context()

    results = context.run()

    return results
