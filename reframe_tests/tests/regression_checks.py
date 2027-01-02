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

from os import PathLike
from pathlib import Path
from shutil import copyfile
from typing import Literal, Optional, Union

import h5py
import numpy as np
import reframe.utility.sanity as sn
from reframe.core.exceptions import SanityError
from reframe.core.runtime import runtime
from reframe.utility import osext

from gprMax.toolboxes.Utilities.receiver_identity import match_receiver, receiver_catalogue, select_receiver


class RegressionCheck:
    """Compare two files using diff"""

    def __init__(
        self, output_file: Union[str, PathLike], reference_file: Union[str, PathLike]
    ) -> None:
        """Create a new regression check.

        Args:
            output_file: Path to output file generate by the test.
            reference_file: Path to reference file to run the regression
                check against.
        """
        self.output_file = Path(output_file)
        self.reference_file = Path(reference_file)
        self.cmd = "diff"
        self.options: list[str] = []
        self.objects: list[str] = []

    @property
    def error_msg(self) -> str:
        """Message to display if the regression check fails"""
        return "Failed regression check"

    def create_reference_file(self) -> bool:
        """Create reference file if it does not already exist.

        The reference file is created as a copy of the current output
        file.

        Returns:
            file_created: Returns True if a new file was created, False
                if the path already exists.
        """
        if not sn.path_exists(self.reference_file):
            self.reference_file.parent.mkdir(parents=True, exist_ok=True)
            copyfile(self.output_file, self.reference_file)
            return True
        else:
            return False

    def reference_file_exists(self) -> bool:
        """Check if the reference file exists.

        Returns:
            file_exists: Returns true if the reference filepath is a
                regular file, False otherwise.
        """
        return sn.path_isfile(self.reference_file)

    def _comparison_options(self):
        return self.options

    def run(self) -> Literal[True]:
        """Run the regression check.

        Returns:
            check_passed: Returns True if the output file matches the
                reference file (i.e. no output from diff). Otherwise,
                raises a SanityError.

        Raises:
            reframe.core.exceptions.SanityError: If the output file does
                not exist, or the regression check fails.
        """

        completed_process = osext.run_command(
            [
                self.cmd,
                *self._comparison_options(),
                str(self.output_file.absolute()),
                str(self.reference_file),
                *self.objects,
            ]
        )

        return (
            sn.assert_true(
                sn.path_isfile(self.output_file),
                f"Expected output file '{self.output_file}' does not exist",
            )
            and sn.assert_eq(
                completed_process.returncode,
                0,
                f"{self.error_msg}\n{completed_process.stdout}\n{completed_process.stderr}",
            )
            and sn.assert_false(
                completed_process.stdout,
                (
                    f"{self.error_msg}\n"
                    f"For more details run: '{' '.join(completed_process.args)}'\n"
                    f"To re-create regression file, delete '{self.reference_file}' and rerun the test."
                ),
            )
        )


class H5RegressionCheck(RegressionCheck):
    """Compare two hdf5 files using h5diff"""

    def __init__(
        self, output_file: Union[str, PathLike], reference_file: Union[str, PathLike]
    ) -> None:
        super().__init__(output_file, reference_file)
        if runtime().system.name == "archer2":
            self.cmd = "/opt/cray/pe/hdf5/default/bin/h5diff"
        else:
            self.cmd = "h5diff"

    @staticmethod
    def _stable_attributes(group):
        attrs = {group.name: dict(group.attrs)}
        attrs[group.name].pop("time_loop_seconds", None)
        # h5diff excludes attributes on descendants of a named group too.
        if group.name == "/dgtd":

            def collect(_, obj):
                if obj.attrs:
                    attrs[obj.name] = dict(obj.attrs)

            group.visititems(collect)
        return attrs

    def _comparison_options(self):
        """Ignore run durations without losing comparisons of other metadata."""
        if self.objects or not self.output_file.is_file() or not self.reference_file.is_file():
            return self.options
        options = list(self.options)
        with h5py.File(self.output_file) as output, h5py.File(self.reference_file) as reference:
            for path in ("/", "/dgtd"):
                if path not in output or path not in reference:
                    continue
                left, right = output[path], reference[path]
                if "time_loop_seconds" in left.attrs or "time_loop_seconds" in right.attrs:
                    try:
                        np.testing.assert_equal(
                            self._stable_attributes(left), self._stable_attributes(right)
                        )
                    except AssertionError as error:
                        raise SanityError(f"Different HDF5 metadata under {path}: {error}") from error
                    options.extend(["--exclude-attribute", path])
            traces = "/trace_metadata/time_loop_seconds"
            if traces in output or traces in reference:
                options.extend(["--exclude-path", traces])
        return options


class ReceiverRegressionCheck(H5RegressionCheck):
    """Run regression check on individual reveivers in output files.

    This can include arbitrary receivers in each file, or two receivers
    in the same file.
    """

    def __init__(
        self,
        output_file: Union[str, PathLike],
        reference_file: Union[str, PathLike],
        output_receiver: str,
        reference_receiver: Optional[str] = None,
    ) -> None:
        """Create a new receiver regression check.

        Args:
            output_file: Path to output file generate by the test.
            reference_file: Path to reference file to run the regression
                check against.
            output_receiver: Output receiver to check.
            reference_receiver: Optional receiver to check against in
                the reference file. If None, this will be the same as
                the output receiver.
        """
        super().__init__(output_file, reference_file)

        self.output_receiver = output_receiver
        self.reference_receiver = reference_receiver

    def run(self) -> Literal[True]:
        # Resolve only after the simulation has written the output. Explicit
        # reference selections still permit intentional different-point checks.
        with h5py.File(self.output_file) as output, h5py.File(self.reference_file) as reference:
            selected = select_receiver(receiver_catalogue(output), self.output_receiver)
            candidates = receiver_catalogue(reference)
            counterpart = (
                match_receiver(selected, candidates)
                if self.reference_receiver is None
                else select_receiver(candidates, self.reference_receiver)
            )
        original = self.objects
        self.objects = [selected.path, counterpart.path]
        try:
            return super().run()
        finally:
            self.objects = original

    @property
    def error_msg(self) -> str:
        return f"Receiver '{self.output_receiver}' failed regression check"


class SnapshotRegressionCheck(H5RegressionCheck):
    """Run regression check on a gprMax Snapshot."""

    @property
    def error_msg(self) -> str:
        return f"Snapshot '{self.output_file.name}' failed regression check"


class GeometryObjectRegressionCheck(H5RegressionCheck):
    """Run regression check on a GprMax GeometryObject."""

    def __init__(
        self, output_file: Union[str, PathLike], reference_file: Union[str, PathLike]
    ) -> None:
        super().__init__(output_file, reference_file)
        # Material-key names deliberately acquire a database namespace after
        # a geometry object is imported and written again. The compact arrays
        # and the companion JSON regression establish physical equivalence;
        # comparing this naming-only dataset would make the round-trip test
        # fail despite identical geometry and component IDs.
        self.options.extend(["--exclude-path", "/material_keys"])

    @property
    def error_msg(self) -> str:
        return f"GeometryObject '{self.output_file.name}' failed regression check"


class GeometryObjectMaterialsRegressionCheck(RegressionCheck):
    """Run regression check on materials output by a GeometryObject."""

    @property
    def error_msg(self) -> str:
        return f"GeometryObject materials file '{self.output_file}' failed regression check"


class GeometryViewRegressionCheck(H5RegressionCheck):
    """Run regression check on a GprMax GeometryView."""

    @property
    def error_msg(self) -> str:
        return f"GeometryView '{self.output_file.name}' failed regression check"
