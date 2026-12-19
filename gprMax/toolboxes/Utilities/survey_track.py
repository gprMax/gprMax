"""Convert a WGS 84 GeoJSON survey line to a gprMax acquisition study."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from gprMax.toolboxes.Utilities.output_paths import atomic_output_path, validate_output_path


def _read_line(source):
    data = json.loads(source.read_text(encoding="utf-8"))
    if isinstance(data, dict) and data.get("type") == "FeatureCollection" and "crs" not in data:
        features = data.get("features")
        if not isinstance(features, list) or len(features) != 1:
            raise ValueError("A FeatureCollection must contain exactly one LineString feature")
        data = features[0]
    if isinstance(data, dict) and data.get("type") == "Feature" and "crs" not in data:
        data = data.get("geometry")
    if not isinstance(data, dict) or data.get("type") != "LineString" or "crs" in data:
        raise ValueError("Expected a WGS 84 GeoJSON LineString")
    coordinates = data.get("coordinates")
    if not isinstance(coordinates, list) or len(coordinates) < 2:
        raise ValueError("A survey LineString must contain at least two positions")

    horizontal = []
    for position in coordinates:
        if (
            not isinstance(position, list)
            or len(position) not in (2, 3)
            or any(type(value) not in (int, float) for value in position)
            or not np.all(np.isfinite(position))
        ):
            raise ValueError("Each position must contain longitude, latitude, and optional height")
        longitude, latitude = position[:2]
        if not -180 <= longitude <= 180 or not -90 <= latitude <= 90:
            raise ValueError("Longitude and latitude must be within WGS 84 bounds")
        horizontal.append((longitude, latitude))
    return np.asarray(horizontal)


def _east_north(longitude_latitude):
    """Project ellipsoid surface points onto the first point's ENU plane."""
    longitude, latitude = np.radians(longitude_latitude).T
    sin_lat, cos_lat = np.sin(latitude), np.cos(latitude)
    sin_lon, cos_lon = np.sin(longitude), np.cos(longitude)
    flattening = 1 / 298.257223563
    eccentricity_squared = flattening * (2 - flattening)
    radius = 6378137 / np.sqrt(1 - eccentricity_squared * sin_lat**2)
    ecef = radius[:, None] * np.column_stack(
        (cos_lat * cos_lon, cos_lat * sin_lon, (1 - eccentricity_squared) * sin_lat)
    )
    east = [-sin_lon[0], cos_lon[0], 0]
    north = [-sin_lat[0] * cos_lon[0], -sin_lat[0] * sin_lon[0], cos_lat[0]]
    return (ecef - ecef[0]) @ np.asarray([east, north]).T


def write_survey_study(
    inputfile,
    outputfile,
    *,
    source_id,
    receiver_id,
    anchor,
    receiver_offset=(0, 0, 0),
    overwrite=False,
):
    """Write one acquisition case per vertex and return the case count.

    The first antenna position maps to anchor. Local x and y point east and
    north. Model z is fixed at the anchor height for the transmitter.
    The receiver uses a constant model-coordinate offset from the transmitter.
    """
    source = Path(inputfile)
    destination = validate_output_path(
        outputfile, [source], message="Study output must not overwrite its GeoJSON input"
    )
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Study CSV already exists: {destination}")
    source_id, receiver_id = source_id.strip(), receiver_id.strip()
    if not source_id or not receiver_id or source_id == receiver_id:
        raise ValueError("Source and receiver IDs must be nonempty and distinct")
    anchor = np.asarray(anchor, dtype=float)
    receiver_offset = np.asarray(receiver_offset, dtype=float)
    if any(
        vector.shape != (3,) or not np.all(np.isfinite(vector))
        for vector in (anchor, receiver_offset)
    ):
        raise ValueError("Anchor and receiver offset must be finite XYZ vectors")

    horizontal = _east_north(_read_line(source))
    transmitters = np.broadcast_to(anchor, (len(horizontal), 3)).copy()
    transmitters[:, :2] += horizontal
    receivers = transmitters + receiver_offset
    if not np.isfinite(receivers).all() or not np.isfinite(transmitters).all():
        raise ValueError("Survey positions must be finite in model coordinates")
    with atomic_output_path(destination) as temporary, temporary.open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("case_id", "object_id", "x_m", "y_m", "z_m"))
        for case, (transmitter, receiver) in enumerate(
            zip(transmitters, receivers, strict=True), 1
        ):
            case_id = f"trace_{case:03d}"
            writer.writerow((case_id, source_id, *transmitter))
            writer.writerow((case_id, receiver_id, *receiver))
    return len(transmitters)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputfile", type=Path, help="survey GeoJSON LineString")
    parser.add_argument("outputfile", type=Path, help="destination GPR study CSV")
    parser.add_argument("--source-id", required=True, help="source ID declared in the model")
    parser.add_argument("--receiver-id", required=True, help="receiver ID declared in the model")
    parser.add_argument(
        "--anchor",
        type=float,
        nargs=3,
        required=True,
        metavar=("X", "Y", "Z"),
        help="model coordinates of the first survey vertex in metres",
    )
    parser.add_argument(
        "--receiver-offset",
        type=float,
        nargs=3,
        default=(0, 0, 0),
        metavar=("DX", "DY", "DZ"),
        help="receiver offset from the transmitter in model metres",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace an existing CSV")
    arguments = vars(parser.parse_args(argv))
    try:
        cases = write_survey_study(**arguments)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {cases} acquisition cases to {arguments['outputfile']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
