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

"""Export gap-corrected voltage-port study results to Touchstone 2.0."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from gprMax.toolboxes.Utilities.output_paths import atomic_output_path, validate_output_path


@dataclass(frozen=True)
class TouchstoneExportSummary:
    """The written file and frequency counts for a Touchstone export."""

    outputfile: Path
    port_count: int
    frequency_count: int
    skipped_frequencies: int


def _read_port_study(filename):
    with h5py.File(filename, "r") as study:
        if study.attrs.get("StudyType") not in ("port", b"port"):
            raise ValueError("Touchstone export requires a voltage PortStudy aggregate (_study.h5)")
        if not study.attrs.get("Complete", True):
            raise ValueError("The PortStudy is incomplete; finish all port cases before exporting")
        required = ("frequency", "port_ids", "reference_impedance", "S", "valid_S")
        missing = [name for name in required if not isinstance(study.get(name), h5py.Dataset)]
        if missing:
            raise ValueError(f"PortStudy aggregate is missing datasets: {', '.join(missing)}")
        labels = study["port_ids"]
        if labels.ndim != 1 or labels.size == 0 or h5py.check_string_dtype(labels.dtype) is None:
            raise ValueError("port_ids must be a non-empty one-dimensional string dataset")
        ports = tuple(labels.asstr()[:])
        frequency = study["frequency"][:]
        reference = study["reference_impedance"][:]
        scattering = study["S"][:]
        valid = study["valid_S"][:]

    if (
        frequency.ndim != 1
        or frequency.size == 0
        or frequency.dtype.kind not in "iuf"
        or not np.isfinite(frequency).all()
        or np.any(frequency < 0)
        or np.any(frequency[1:] <= frequency[:-1])
    ):
        raise ValueError("frequency must be a non-empty, strictly increasing axis in finite Hz")
    if (
        reference.shape != (len(ports),)
        or reference.dtype.kind not in "iuf"
        or not np.isfinite(reference).all()
        or np.any(reference <= 0)
    ):
        raise ValueError("reference_impedance must contain one finite positive resistance per port")
    shape = (frequency.size, len(ports), len(ports))
    if scattering.shape != shape or scattering.dtype.kind not in "iufc":
        raise ValueError(f"S must be a numeric frequency-by-port-by-port matrix of shape {shape}")
    if valid.shape != shape or valid.dtype.kind not in "biuf" or not np.isin(valid, (0, 1)).all():
        raise ValueError(f"valid_S must be a boolean or 0/1 mask of shape {shape}")

    # A Touchstone frequency point requires a complete matrix. Keep the
    # study's validity mask authoritative and reject nonfinite pairs as well.
    usable = np.all(valid.astype(bool) & np.isfinite(scattering), axis=(1, 2))
    if not usable.any():
        raise ValueError("The PortStudy has no frequency points with a fully valid S matrix")
    return ports, frequency, reference, scattering, usable


def export_touchstone(
    inputfile: str | Path,
    outputfile: str | Path | None = None,
    *,
    overwrite: bool = False,
) -> TouchstoneExportSummary:
    """Write a PortStudy aggregate to a Touchstone 2.0 .sNp or .ts file.

    Keep the stored port order and per-port reference resistances. Omit any
    frequency point whose corrected S matrix has invalid or nonfinite data.
    """
    source = Path(inputfile)
    ports, frequency, reference, scattering, usable = _read_port_study(source)
    port_count = len(ports)
    extension = f".s{port_count}p"
    destination = validate_output_path(
        outputfile if outputfile is not None else source.with_suffix(extension),
        [source],
    )
    if destination.suffix.lower() not in (extension, ".ts"):
        raise ValueError(
            f"Use a {extension} or .ts extension for a {port_count}-port Touchstone file"
        )
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Output file already exists: {destination}; specify --overwrite")

    count = int(usable.sum())
    skipped = frequency.size - count
    with atomic_output_path(destination) as temporary, temporary.open(
        "w", encoding="ascii", newline="\n"
    ) as output:
        output.write(f"[Version] 2.0\n# Hz S RI R {reference[0]:.17g}\n")
        output.write(f"[Number of Ports] {port_count}\n")
        if port_count == 2:
            output.write("[Two-Port Data Order] 21_12\n")
        output.write(f"[Number of Frequencies] {count}\n")
        output.write("[Reference] " + " ".join(f"{value:.17g}" for value in reference) + "\n")
        output.write("[Matrix Format] Full\n")
        for index, label in enumerate(ports, start=1):
            escaped = label.encode("unicode_escape").decode("ascii")
            output.write(f"! Port[{index}] = {escaped}\n")
        if skipped:
            output.write(f"! Omitted {skipped} frequency point(s) with invalid S-parameters\n")
        output.write("[Network Data]\n")
        for index in np.flatnonzero(usable):
            matrix = scattering[index]
            # Touchstone's traditional two-port order is column-major.
            values = (matrix.T if port_count == 2 else matrix).ravel()
            pairs = " ".join(f"{value.real:.17g} {value.imag:.17g}" for value in values)
            output.write(f"{frequency[index]:.17g} {pairs}\n")
        output.write("[End]\n")
    return TouchstoneExportSummary(destination, port_count, count, skipped)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export a gprMax PortStudy as Touchstone 2.0.")
    parser.add_argument("inputfile", type=Path, help="voltage PortStudy aggregate (_study.h5)")
    parser.add_argument("-o", "--output-file", type=Path, help="destination .sNp or .ts file")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    args = parser.parse_args(argv)

    try:
        result = export_touchstone(args.inputfile, args.output_file, overwrite=args.overwrite)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(
        f"Written {result.port_count}-port data at {result.frequency_count} frequencies to {result.outputfile}"
    )
    if result.skipped_frequencies:
        print(f"Skipped {result.skipped_frequencies} frequencies with invalid S-parameters")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
