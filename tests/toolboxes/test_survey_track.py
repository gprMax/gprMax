"""Regression coverage for GeoJSON acquisition study conversion."""

import json

import numpy as np
import pytest

from gprMax import Study
from gprMax.toolboxes.Utilities.survey_track import main, write_survey_study


def _geojson(path, coordinates):
    path.write_text(
        json.dumps({"type": "LineString", "coordinates": coordinates}), encoding="utf-8"
    )
    return path


def test_geojson_cli_creates_cases_in_track_order(tmp_path):
    source = _geojson(tmp_path / "track.geojson", [[0, 0, 10], [1e-6, 0, 11], [0, 1e-6, 12]])
    destination = tmp_path / "survey.csv"
    assert (
        main(
            [
                str(source),
                str(destination),
                "--source-id",
                "tx",
                "--receiver-id",
                "rx",
                "--anchor",
                "0.2",
                "0.3",
                "0.1",
                "--receiver-offset",
                "0.04",
                "0",
                "0",
            ]
        )
        == 0
    )
    study = Study.from_csv("gpr", destination)

    assert [case.id for case in study.cases] == ["trace_001", "trace_002", "trace_003"]
    positions = [[state.parameters["position"] for state in case.states] for case in study.cases]
    expected = np.array([[0.2, 0.3, 0.1], [0.3113194908, 0.3, 0.1], [0.2, 0.4105742758, 0.1]])
    np.testing.assert_allclose(np.asarray(positions)[:, 0], expected, rtol=0, atol=1e-9)
    np.testing.assert_allclose(
        np.asarray(positions)[:, 1], expected + [0.04, 0, 0], rtol=0, atol=1e-9
    )


def test_single_feature_collection_crossing_longitude_boundary(tmp_path):
    source = tmp_path / "track.geojson"
    source.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [[179.999999, 0], [-179.999999, 0]],
                        },
                        "properties": {},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    destination = tmp_path / "survey.csv"
    assert (
        write_survey_study(source, destination, source_id="tx", receiver_id="rx", anchor=(1, 1, 0))
        == 2
    )
    state = Study.from_csv("gpr", destination).cases[1].states[0]
    assert state.parameters["position"] == pytest.approx((1.2226389816, 1, 0), abs=2e-8)


@pytest.mark.parametrize("coordinates", [[[181, 0], [0, 0]], [[0, True], [0, 0]], [[0, 0]]])
def test_invalid_track_preserves_existing_csv(tmp_path, coordinates):
    source = _geojson(tmp_path / "track.geojson", coordinates)
    destination = tmp_path / "survey.csv"
    destination.write_text("existing", encoding="utf-8")
    with pytest.raises(ValueError):
        write_survey_study(
            source, destination, source_id="tx", receiver_id="rx", anchor=(0, 0, 0), overwrite=True
        )
    assert destination.read_text(encoding="utf-8") == "existing"


def test_input_and_output_must_be_distinct(tmp_path):
    source = _geojson(tmp_path / "track.geojson", [[0, 0], [1e-6, 0]])
    with pytest.raises(ValueError, match="must not overwrite its GeoJSON input"):
        write_survey_study(
            source, source, source_id="tx", receiver_id="rx", anchor=(0, 0, 0), overwrite=True
        )
