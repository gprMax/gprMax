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

"""List and copy the version-matched examples distributed with gprMax."""

from __future__ import annotations

import argparse
import shutil
from contextlib import ExitStack, contextmanager
from importlib import resources
from pathlib import Path
from typing import Iterator, Optional, Sequence

from gprMax._version import __version__

EXAMPLES_PACKAGE = "gprMax._examples"


def _is_example_file(path: Path) -> bool:
    """Return whether a path is a distributable example resource."""

    return (
        path.is_file()
        and "__pycache__" not in path.parts
        and path.suffix not in {".pyc", ".pyo"}
        and path.name != "__init__.py"
    )


@contextmanager
def _example_source() -> Iterator[Path]:
    """Yield the installed example resource directory.

    A source checkout can share a Python environment with another editable
    installation. Its import hook may redirect gprMax._examples to that
    installation, so use the examples next to the running source first.
    """

    root = Path(__file__).resolve().parents[1]
    if (root / "packaging_config.py").is_file() and (root / "examples" / "README.rst").is_file():
        yield root / "examples"
        return

    with ExitStack() as stack:
        try:
            files = getattr(resources, "files", None)
            if files is not None:
                root = files(EXAMPLES_PACKAGE)
                if isinstance(root, Path):
                    source = root
                else:
                    # Wheels are installed unpacked because gprMax is not zip safe.
                    # This fallback also supports other importers exposing Traversable
                    # resources without assuming that their directory is a real path.
                    source = stack.enter_context(
                        resources.as_file(root.joinpath("README.rst"))
                    ).parent
            else:
                source = stack.enter_context(resources.path(EXAMPLES_PACKAGE, "README.rst")).parent
        except (ModuleNotFoundError, FileNotFoundError) as exc:
            raise RuntimeError("The installed gprMax examples could not be located") from exc

        # Locate the examples before yielding so that errors raised by the caller are
        # not mistaken for a missing resource package.
        yield source


def default_destination() -> Path:
    """Return the default writable workspace for copied examples."""

    return Path.cwd() / f"gprMax-examples-{__version__}"


def copy_examples(destination: Optional[Path] = None, *, force: bool = False) -> Path:
    """Copy installed examples into ``destination/examples``.

    Parameters
    ----------
    destination
        Workspace directory. A versioned directory in the current working
        directory is used when omitted.
    force
        Permit files in an existing ``examples`` directory to be overwritten.
        Unrelated files are retained.
    """

    workspace = (
        (Path(destination) if destination is not None else default_destination())
        .expanduser()
        .resolve()
    )
    target = workspace / "examples"

    if target.exists() and not force:
        raise FileExistsError(
            f"{target} already exists; choose another destination or pass --force to update it"
        )

    workspace.mkdir(parents=True, exist_ok=True)
    with _example_source() as source:
        shutil.copytree(
            source,
            target,
            dirs_exist_ok=force,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )

    return workspace


def list_examples() -> list[tuple[str, int]]:
    """Return top-level example categories and their model/resource counts."""

    with _example_source() as source:
        return [
            (directory.name, sum(1 for path in directory.rglob("*") if _is_example_file(path)))
            for directory in sorted(source.iterdir())
            if directory.is_dir() and directory.name != "__pycache__"
        ]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m gprMax.examples",
        description="List or copy the examples matching this gprMax installation.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list", help="list the installed example categories")

    copy_parser = subparsers.add_parser("copy", help="copy examples to a writable workspace")
    copy_parser.add_argument(
        "destination",
        nargs="?",
        type=Path,
        help=f"workspace to create (default: ./gprMax-examples-{__version__})",
    )
    copy_parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite matching files if the destination already contains examples",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command-line entry point."""

    args = _build_parser().parse_args(argv)

    if args.command == "list":
        print(f"Examples distributed with gprMax {__version__}:")
        for category, count in list_examples():
            print(f"  {category:<20} {count:>3} files")
        return 0

    try:
        workspace = copy_examples(args.destination, force=args.force)
    except FileExistsError as error:
        raise SystemExit(str(error)) from None

    print(f"Copied gprMax {__version__} examples to {workspace / 'examples'}")
    print(f"Run them from {workspace}, for example:")
    print("  python -m gprMax examples/gpr/basic/cylinder_Ascan_2D.in")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
