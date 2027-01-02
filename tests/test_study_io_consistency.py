"""Portable study definitions and aggregate output readers."""

import h5py
import numpy as np
import pytest

import gprMax as g


@pytest.mark.parametrize(
    "kind, cls, columns, data, params",
    [
        ("gpr", g.GPRStudy, "record", "false", {"record": False}),
        ("source", g.SourceStudy, "scale", "-0.5", {"scale": -0.5}),
        ("port", g.PortStudy, "active", "yes", {"active": True}),
        ("eigenmode", g.EigenmodeStudy, "port,mode", "1,2", {"port": 1, "mode": 2}),
        ("plane_wave", g.PlaneWaveStudy, "m_x,m_y,m_z", "1,-2,0", {"m_vec": (1, -2, 0)}),
    ],
)
def test_csv_dispatch_and_source_metadata(tmp_path, kind, cls, columns, data, params):
    csv = tmp_path / "cases.csv"
    text = f"case_id,object_id,{columns}\nfirst,target,{data}\n"
    csv.write_text(text, encoding="utf-8-sig")

    for study in (
        g.Study.from_csv(type=kind.upper(), path=csv),
        cls.from_csv(kind, csv),
        cls.from_csv(csv),
        cls.from_csv(path=csv),
    ):
        assert type(study) is cls
        assert study.type == kind
        assert study.source_path == csv.resolve()
        assert study.source_text == text
        assert study.cases == [g.StudyCase("first", [g.ObjectState("target", **params)])]


def test_csv_class_mismatch_is_rejected_before_reading(tmp_path):
    path = tmp_path / "cases.csv"
    with pytest.raises(ValueError, match="GPRStudy.*port"):
        g.GPRStudy.from_csv("port", path)
    with pytest.raises(ValueError, match="is not supported"):
        g.Study.from_csv("typo", path)
    with pytest.raises(TypeError, match="study type"):
        g.Study.from_csv(path)
    with pytest.raises(TypeError, match="CSV path"):
        g.PortStudy.from_csv()


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_port_aggregate_round_trip_with_missing_column(tmp_path, dtype):
    # Restarting from the second case without an earlier aggregate leaves a
    # missing raw column and an invalid corrected matrix at every frequency.
    path = tmp_path / "array_study.h5"
    source = np.full((3, 2, 2), np.nan + 1j * np.nan, dtype=dtype)
    source[:, :, 1] = [[1j, 0.5], [-1j, 1], [0, 0]]
    study = g.PortStudy([g.StudyCase("first", []), g.StudyCase("second", [])])
    result = g.PortStudyResult(
        frequency=np.array([0.0, 1e9, 2e9]),
        port_ids=("tx", "rx"),
        source_ids=("v1", "v2"),
        case_ids=("", "second"),
        reference_impedance=np.array([50.0, 75.0]),
        gap_correction=np.arange(6, dtype=dtype).reshape(3, 2) * 1j,
        s_source=source,
        s=np.full_like(source, np.nan + 1j * np.nan),
        valid_s_source=np.isfinite(source),
        valid_s=np.zeros(source.shape, dtype=bool),
        output_file=path,
    )
    study.result = result
    study._write_aggregate_hdf5()
    loaded = g.PortStudyResult.from_hdf5(str(path))
    for key, value in vars(result).items():
        actual = getattr(loaded, key)
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(actual, value)
            assert actual.dtype == value.dtype
        else:
            assert actual == value

    with h5py.File(path, "r+") as output:
        del output["valid_S"]
        output["valid_S"] = [True]
    with pytest.raises(ValueError, match="shape.*valid_S"):
        g.PortStudyResult.from_hdf5(path)


def test_port_result_rejects_wrong_study_and_missing_data(tmp_path):
    path = tmp_path / "modal_study.h5"
    with h5py.File(path, "w") as output:
        output.attrs["StudyType"] = "eigenmode"
    with pytest.raises(ValueError, match="aggregate PortStudy"):
        g.PortStudyResult.from_hdf5(path)
    with h5py.File(path, "r+") as output:
        output.attrs["StudyType"] = "port"
    with pytest.raises(ValueError, match="missing dataset 'frequency'"):
        g.PortStudyResult.from_hdf5(path)


def test_codebook_file_and_text_round_trips(tmp_path):
    codebook = g.ArrayCodebook(
        [g.ArrayState("steered", [g.ModalWeight(1, 1, power=2, phase_deg=90, delay_s=1e-9)])],
        embedded_far_fields=[g.EmbeddedFarFieldSpec("transform", "pattern")],
        description="90° scan",
    )
    text = codebook.to_json(indent=None)
    path = codebook.write_json(tmp_path / "array.json", indent=None)
    assert path.read_text(encoding="utf-8") == text
    for obj, source_path in (
        (g.ArrayCodebook.from_json(path), path),
        (g.ArrayCodebook.from_json_text(text), None),
    ):
        assert obj.to_definition() == codebook.to_definition()
        assert obj.source_text == text
        assert obj.source_path == source_path


@pytest.mark.parametrize("text, error", [("{", "valid JSON"), ('{"extra": true}', "unknown key")])
def test_codebook_loaders_share_validation(tmp_path, text, error):
    path = tmp_path / "bad.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        g.ArrayCodebook.from_json(path)
    with pytest.raises(ValueError, match=error):
        g.ArrayCodebook.from_json_text(text)


def test_restart_rejects_unidentified_aggregate_and_does_not_publish_partial_file(tmp_path):
    from gprMax.study_identity import aggregate, require_match

    path = tmp_path / "legacy_study.h5"
    with h5py.File(path, "w") as h:
        h["S"] = np.eye(2)
    original = path.read_bytes()
    with h5py.File(path) as h, pytest.raises(ValueError, match="identity is missing"):
        require_match(h, "fresh")
    with pytest.raises(RuntimeError, match="interrupted"):
        with aggregate(path, "fresh") as staged:
            staged["S"] = np.zeros((2, 2))
            raise RuntimeError("interrupted write")
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
