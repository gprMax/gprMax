"""Regression tests for preserving converter-owned material databases safely.

The converters reuse a generated JSON database when a conversion is repeated,
so user-entered constitutive values are not discarded. That path previously
assumed every JSON root and every ``database``/``materials`` member was an
object. A hand-edited or truncated file such as ``[]`` or
``{"database": null}`` therefore raised ``AttributeError`` instead of a
diagnostic ``ValueError``. These tests cover the shared structural validation
and each converter entry point that relies on it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gprMax.toolboxes.GeometryImport.common import (
    load_existing_material_database,
    write_null_material_database,
)
from gprMax.toolboxes.STEPtoVoxel.converter import _Material, _write_material_database
from gprMax.toolboxes.STLtoVoxel import stltovoxel

DATABASE_ID = "materials"
MATERIAL_NAMES = ("soil", "air")
MATERIAL_KEYS = ("material_000_soil", "material_001_air")
STEP_MATERIALS = (
    _Material("soil", 4.0, 0.0, 1.0, 0.0),
    _Material("air", 1.0, 0.0, 1.0, 0.0),
)

ROOT_MESSAGE = "must contain a JSON object at its root"
DATABASE_MESSAGE = "is missing its 'database' metadata object"
MATERIALS_MESSAGE = "is missing its 'materials' mapping"
JSON_MESSAGE = "invalid JSON"
IDENTIFIER_MESSAGE = "has database ID"
KEYS_MESSAGE = "has material keys that do not match"


def _entry(name: str) -> dict:
    return {
        "name": name,
        "model": "constant",
        "base": {
            "relative_permittivity": None,
            "electric_conductivity_s_per_m": None,
            "relative_permeability": None,
            "magnetic_conductivity_s_per_m": None,
        },
        "metadata": {
            "original_id": name,
            "source": "test fixture",
        },
    }


def _materials() -> dict:
    return {
        key: _entry(name)
        for key, name in zip(MATERIAL_KEYS, MATERIAL_NAMES, strict=True)
    }


def _database_document() -> dict:
    return {
        "schema": "gprMax-material-database",
        "schema_version": 1,
        "database": {
            "id": DATABASE_ID,
            "name": "test material assignments",
            "description": "material database used by converter preservation tests",
        },
        "materials": _materials(),
    }


def _write_document(path: Path, document: dict) -> None:
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _stl_entries() -> dict:
    return _materials()


def _invoke_stl(path: Path) -> None:
    stltovoxel._write_or_preserve_database(
        path,
        DATABASE_ID,
        list(MATERIAL_KEYS),
        _stl_entries(),
    )


def _invoke_step(path: Path) -> list[str]:
    return _write_material_database(path, list(STEP_MATERIALS))


def _invoke_import(path: Path) -> tuple[str, ...]:
    return write_null_material_database(
        path,
        DATABASE_ID,
        list(MATERIAL_NAMES),
        source="test fixture",
    )


CONVERTERS = (
    pytest.param(
        ("stl", _invoke_stl, "STL inputs"),
        id="stl",
    ),
    pytest.param(
        ("step", _invoke_step, "STEP assignments"),
        id="step",
    ),
    pytest.param(
        ("import", _invoke_import, "import"),
        id="import",
    ),
)


def _assert_rejected(path: Path, invoke, message: str) -> None:
    original = path.read_bytes()
    with pytest.raises(ValueError, match=message):
        invoke(path)
    assert path.read_bytes() == original


def test_load_existing_database_returns_ordered_materials(tmp_path):
    path = tmp_path / "materials.json"
    document = _database_document()
    _write_document(path, document)

    materials = load_existing_material_database(
        path,
        database_id=DATABASE_ID,
        material_keys=MATERIAL_KEYS,
        assignment_source="STL inputs",
    )

    assert list(materials) == list(MATERIAL_KEYS)
    assert materials[MATERIAL_KEYS[0]]["name"] == "soil"
    assert materials[MATERIAL_KEYS[1]]["name"] == "air"


def test_load_existing_database_accepts_extra_root_keys(tmp_path):
    path = tmp_path / "materials.json"
    document = _database_document()
    document["future_root_metadata"] = {"producer": "test"}
    _write_document(path, document)

    materials = load_existing_material_database(
        path,
        database_id=DATABASE_ID,
        material_keys=MATERIAL_KEYS,
        assignment_source="STL inputs",
    )

    assert list(materials) == list(MATERIAL_KEYS)


def test_load_existing_database_accepts_extra_database_keys(tmp_path):
    path = tmp_path / "materials.json"
    document = _database_document()
    document["database"]["revision"] = 7
    document["database"]["notes"] = ["kept", "as", "metadata"]
    _write_document(path, document)

    materials = load_existing_material_database(
        path,
        database_id=DATABASE_ID,
        material_keys=MATERIAL_KEYS,
        assignment_source="STL inputs",
    )

    assert list(materials) == list(MATERIAL_KEYS)


def test_load_existing_database_accepts_empty_material_mapping(tmp_path):
    path = tmp_path / "materials.json"
    document = _database_document()
    document["materials"] = {}
    _write_document(path, document)

    materials = load_existing_material_database(
        path,
        database_id=DATABASE_ID,
        material_keys=(),
        assignment_source="import",
    )

    assert materials == {}


def test_load_existing_database_does_not_validate_assignment_names(tmp_path):
    path = tmp_path / "materials.json"
    document = _database_document()
    document["materials"][MATERIAL_KEYS[0]]["name"] = "soil+air"
    document["materials"][MATERIAL_KEYS[0]]["metadata"]["original_id"] = "soil+air"
    _write_document(path, document)

    materials = load_existing_material_database(
        path,
        database_id=DATABASE_ID,
        material_keys=MATERIAL_KEYS,
        assignment_source="STL inputs",
    )

    assert materials[MATERIAL_KEYS[0]]["name"] == "soil+air"


def test_load_existing_database_reports_recorded_and_expected_ids(tmp_path):
    path = tmp_path / "materials.json"
    document = _database_document()
    document["database"]["id"] = "another_database"
    _write_document(path, document)

    with pytest.raises(ValueError) as error:
        load_existing_material_database(
            path,
            database_id=DATABASE_ID,
            material_keys=MATERIAL_KEYS,
            assignment_source="STL inputs",
        )

    message = str(error.value)
    assert "another_database" in message
    assert DATABASE_ID in message
    assert "expected" in message


def test_load_existing_database_reports_assignment_source(tmp_path):
    path = tmp_path / "materials.json"
    document = _database_document()
    document["materials"] = {MATERIAL_KEYS[0]: _entry("soil")}
    _write_document(path, document)

    with pytest.raises(ValueError) as error:
        load_existing_material_database(
            path,
            database_id=DATABASE_ID,
            material_keys=MATERIAL_KEYS,
            assignment_source="STEP assignments",
        )

    assert "STEP assignments" in str(error.value)


def test_load_existing_database_reports_json_location_on_decode_error(tmp_path):
    path = tmp_path / "materials.json"
    _write_text(path, '{"database": {"id": "materials"},}')

    with pytest.raises(ValueError) as error:
        load_existing_material_database(
            path,
            database_id=DATABASE_ID,
            material_keys=MATERIAL_KEYS,
            assignment_source="STL inputs",
        )

    assert JSON_MESSAGE in str(error.value)
    assert "Expecting property name" in str(error.value)


@pytest.mark.parametrize(
    "label,text",
    (
        ("null", "null"),
        ("true", "true"),
        ("false", "false"),
        ("zero", "0"),
        ("integer", "7"),
        ("negative", "-3"),
        ("float", "1.25"),
        ("empty-string", '""'),
        ("text", '"material database"'),
        ("empty-list", "[]"),
        (
            "list-of-objects",
            '[{"database": {"id": "materials"}, "materials": {}}]',
        ),
        ("nested-list", "[[{}]]"),
        ("null-in-list", "[null]"),
    ),
)
def test_load_existing_database_rejects_non_object_roots(tmp_path, label, text):
    path = tmp_path / f"{label}.json"
    _write_text(path, text)

    with pytest.raises(ValueError, match=ROOT_MESSAGE):
        load_existing_material_database(
            path,
            database_id=DATABASE_ID,
            material_keys=MATERIAL_KEYS,
            assignment_source="STL inputs",
        )


@pytest.mark.parametrize(
    "label,database",
    (
        ("missing", ...),
        ("null", None),
        ("true", True),
        ("false", False),
        ("zero", 0),
        ("integer", 7),
        ("negative", -3),
        ("float", 1.25),
        ("empty-string", ""),
        ("text", "materials"),
        ("empty-list", []),
        ("list", [{"id": "materials"}]),
        ("nested-list", [[{"id": "materials"}]]),
    ),
)
def test_load_existing_database_rejects_invalid_database_members(
    tmp_path, label, database
):
    path = tmp_path / "materials.json"
    document = _database_document()
    if database is ...:
        del document["database"]
    else:
        document["database"] = database
    _write_document(path, document)

    with pytest.raises(ValueError, match=DATABASE_MESSAGE):
        load_existing_material_database(
            path,
            database_id=DATABASE_ID,
            material_keys=MATERIAL_KEYS,
            assignment_source="STL inputs",
        )


@pytest.mark.parametrize(
    "label,materials",
    (
        ("missing", ...),
        ("null", None),
        ("true", True),
        ("false", False),
        ("zero", 0),
        ("integer", 7),
        ("negative", -3),
        ("float", 1.25),
        ("empty-string", ""),
        ("text", "materials"),
        ("empty-list", []),
        ("list", [{"name": "soil"}]),
        ("nested-list", [[{"name": "soil"}]]),
    ),
)
def test_load_existing_database_rejects_invalid_materials_members(
    tmp_path, label, materials
):
    path = tmp_path / "materials.json"
    document = _database_document()
    if materials is ...:
        del document["materials"]
    else:
        document["materials"] = materials
    _write_document(path, document)

    with pytest.raises(ValueError, match=MATERIALS_MESSAGE):
        load_existing_material_database(
            path,
            database_id=DATABASE_ID,
            material_keys=MATERIAL_KEYS,
            assignment_source="STL inputs",
        )


@pytest.mark.parametrize(
    "label,text",
    (
        ("empty", ""),
        ("open-brace", "{"),
        ("database-open", '{"database":'),
        ("trailing-comma", '{"database": {"id": "materials"},}'),
        ("open-list", "["),
        ("plain-text", "not json"),
        ("missing-comma", '{"database": {"id": "materials"} "materials": {}}'),
        (
            "trailing-text",
            '{"database": {"id": "materials"}, "materials": {}} trailing',
        ),
        ("single-quotes", "{'database': {'id': 'materials'}, 'materials': {}}"),
    ),
)
def test_load_existing_database_rejects_invalid_json(tmp_path, label, text):
    path = tmp_path / "materials.json"
    _write_text(path, text)

    with pytest.raises(ValueError, match=JSON_MESSAGE):
        load_existing_material_database(
            path,
            database_id=DATABASE_ID,
            material_keys=MATERIAL_KEYS,
            assignment_source="STL inputs",
        )


@pytest.mark.parametrize("converter", CONVERTERS)
@pytest.mark.parametrize(
    "label,text",
    (
        ("null", "null"),
        ("true", "true"),
        ("false", "false"),
        ("zero", "0"),
        ("integer", "7"),
        ("negative", "-3"),
        ("float", "1.25"),
        ("empty-string", '""'),
        ("text", '"material database"'),
        ("empty-list", "[]"),
        (
            "list-of-objects",
            '[{"database": {"id": "materials"}, "materials": {}}]',
        ),
        ("nested-list", "[[{}]]"),
    ),
)
def test_converters_reject_non_object_roots_without_mutating_files(
    tmp_path, converter, label, text
):
    _, invoke, _ = converter
    path = tmp_path / "materials.json"
    _write_text(path, text)

    _assert_rejected(path, invoke, ROOT_MESSAGE)


@pytest.mark.parametrize("converter", CONVERTERS)
@pytest.mark.parametrize(
    "label,database",
    (
        ("missing", ...),
        ("null", None),
        ("true", True),
        ("false", False),
        ("zero", 0),
        ("integer", 7),
        ("negative", -3),
        ("float", 1.25),
        ("empty-string", ""),
        ("text", "materials"),
        ("empty-list", []),
        ("list", [{"id": "materials"}]),
    ),
)
def test_converters_reject_invalid_database_members_without_mutating_files(
    tmp_path, converter, label, database
):
    _, invoke, _ = converter
    path = tmp_path / "materials.json"
    document = _database_document()
    if database is ...:
        del document["database"]
    else:
        document["database"] = database
    _write_document(path, document)

    _assert_rejected(path, invoke, DATABASE_MESSAGE)


@pytest.mark.parametrize("converter", CONVERTERS)
@pytest.mark.parametrize(
    "label,materials",
    (
        ("missing", ...),
        ("null", None),
        ("true", True),
        ("false", False),
        ("zero", 0),
        ("integer", 7),
        ("negative", -3),
        ("float", 1.25),
        ("empty-string", ""),
        ("text", "materials"),
        ("empty-list", []),
        ("list", [{"name": "soil"}]),
    ),
)
def test_converters_reject_invalid_materials_members_without_mutating_files(
    tmp_path, converter, label, materials
):
    _, invoke, _ = converter
    path = tmp_path / "materials.json"
    document = _database_document()
    if materials is ...:
        del document["materials"]
    else:
        document["materials"] = materials
    _write_document(path, document)

    _assert_rejected(path, invoke, MATERIALS_MESSAGE)


@pytest.mark.parametrize("converter", CONVERTERS)
@pytest.mark.parametrize(
    "label,text",
    (
        ("empty", ""),
        ("open-brace", "{"),
        ("database-open", '{"database":'),
        ("trailing-comma", '{"database": {"id": "materials"},}'),
        ("open-list", "["),
        ("plain-text", "not json"),
        ("missing-comma", '{"database": {"id": "materials"} "materials": {}}'),
        (
            "trailing-text",
            '{"database": {"id": "materials"}, "materials": {}} trailing',
        ),
    ),
)
def test_converters_reject_invalid_json_without_mutating_files(
    tmp_path, converter, label, text
):
    _, invoke, _ = converter
    path = tmp_path / "materials.json"
    _write_text(path, text)

    _assert_rejected(path, invoke, JSON_MESSAGE)


@pytest.mark.parametrize("converter", CONVERTERS)
@pytest.mark.parametrize(
    "recorded_id",
    (None, "", "other", "Materials", 0, 1, [], {}),
)
def test_converters_reject_wrong_database_ids_without_mutating_files(
    tmp_path, converter, recorded_id
):
    _, invoke, _ = converter
    path = tmp_path / "materials.json"
    document = _database_document()
    document["database"]["id"] = recorded_id
    _write_document(path, document)

    _assert_rejected(path, invoke, IDENTIFIER_MESSAGE)


@pytest.mark.parametrize("converter", CONVERTERS)
@pytest.mark.parametrize(
    "keys",
    (
        (),
        (MATERIAL_KEYS[0],),
        (MATERIAL_KEYS[0], MATERIAL_KEYS[1], "material_002_extra"),
        (MATERIAL_KEYS[1], MATERIAL_KEYS[0]),
        ("material_000_other", "material_001_other"),
    ),
)
def test_converters_reject_material_key_mismatches_without_mutating_files(
    tmp_path, converter, keys
):
    _, invoke, _ = converter
    path = tmp_path / "materials.json"
    document = _database_document()
    document["materials"] = {
        key: _entry(key.rsplit("_", 1)[-1]) for key in keys
    }
    _write_document(path, document)

    _assert_rejected(path, invoke, KEYS_MESSAGE)


@pytest.mark.parametrize("converter", CONVERTERS)
def test_converters_report_the_assignment_source_in_key_mismatch(
    tmp_path, converter
):
    _, invoke, assignment_source = converter
    path = tmp_path / "materials.json"
    document = _database_document()
    document["materials"] = {MATERIAL_KEYS[0]: _entry("soil")}
    _write_document(path, document)

    with pytest.raises(ValueError) as error:
        invoke(path)

    assert assignment_source in str(error.value)


@pytest.mark.parametrize("converter", CONVERTERS)
def test_converters_report_the_expected_database_id(tmp_path, converter):
    _, invoke, _ = converter
    path = tmp_path / "materials.json"
    document = _database_document()
    document["database"]["id"] = "stale_database"
    _write_document(path, document)

    with pytest.raises(ValueError) as error:
        invoke(path)

    message = str(error.value)
    assert "stale_database" in message
    assert DATABASE_ID in message


@pytest.mark.parametrize("converter", CONVERTERS)
def test_converters_accept_valid_existing_database_without_rewriting(
    tmp_path, converter
):
    _, invoke, _ = converter
    path = tmp_path / "materials.json"
    document = _database_document()
    document["materials"][MATERIAL_KEYS[0]]["metadata"]["user_note"] = "preserve me"
    _write_document(path, document)
    original = path.read_bytes()

    result = invoke(path)

    assert path.read_bytes() == original
    if converter[0] == "stl":
        assert result is None
    elif converter[0] == "step":
        assert result == list(MATERIAL_KEYS)
    else:
        assert result == MATERIAL_KEYS


@pytest.mark.parametrize("converter", CONVERTERS)
def test_converters_accept_valid_database_with_extra_metadata(tmp_path, converter):
    _, invoke, _ = converter
    path = tmp_path / "materials.json"
    document = _database_document()
    document["database"]["revision"] = 7
    document["materials"][MATERIAL_KEYS[0]]["metadata"]["user_note"] = "preserve me"
    document["materials"][MATERIAL_KEYS[0]]["base"]["relative_permittivity"] = 4.0
    _write_document(path, document)
    original = path.read_bytes()

    invoke(path)

    assert path.read_bytes() == original


@pytest.mark.parametrize("converter", CONVERTERS)
def test_converters_accept_database_with_empty_optional_metadata(
    tmp_path, converter
):
    _, invoke, _ = converter
    path = tmp_path / "materials.json"
    document = _database_document()
    document["database"] = {"id": DATABASE_ID}
    for entry in document["materials"].values():
        entry["metadata"] = {}
    _write_document(path, document)
    original = path.read_bytes()

    invoke(path)

    assert path.read_bytes() == original


@pytest.mark.parametrize("converter", CONVERTERS)
def test_converters_reject_database_id_of_different_json_type(
    tmp_path, converter
):
    _, invoke, _ = converter
    path = tmp_path / "materials.json"
    document = _database_document()
    document["database"]["id"] = ["materials"]
    _write_document(path, document)

    _assert_rejected(path, invoke, IDENTIFIER_MESSAGE)


@pytest.mark.parametrize("converter", CONVERTERS)
def test_converters_reject_database_id_with_different_case(
    tmp_path, converter
):
    _, invoke, _ = converter
    path = tmp_path / "materials.json"
    document = _database_document()
    document["database"]["id"] = "Materials"
    _write_document(path, document)

    _assert_rejected(path, invoke, IDENTIFIER_MESSAGE)


@pytest.mark.parametrize("converter", CONVERTERS)
def test_converters_reject_keys_that_are_only_reordered(
    tmp_path, converter
):
    _, invoke, _ = converter
    path = tmp_path / "materials.json"
    document = _database_document()
    document["materials"] = {
        MATERIAL_KEYS[1]: _entry("air"),
        MATERIAL_KEYS[0]: _entry("soil"),
    }
    _write_document(path, document)

    _assert_rejected(path, invoke, KEYS_MESSAGE)


@pytest.mark.parametrize("converter", CONVERTERS)
def test_converters_reject_extra_material_keys(tmp_path, converter):
    _, invoke, _ = converter
    path = tmp_path / "materials.json"
    document = _database_document()
    document["materials"]["material_002_extra"] = _entry("extra")
    _write_document(path, document)

    _assert_rejected(path, invoke, KEYS_MESSAGE)


@pytest.mark.parametrize("converter", CONVERTERS)
def test_converters_reject_missing_material_keys(tmp_path, converter):
    _, invoke, _ = converter
    path = tmp_path / "materials.json"
    document = _database_document()
    del document["materials"][MATERIAL_KEYS[1]]
    _write_document(path, document)

    _assert_rejected(path, invoke, KEYS_MESSAGE)


@pytest.mark.parametrize("converter", CONVERTERS)
def test_converters_reject_empty_material_mapping_when_keys_expected(
    tmp_path, converter
):
    _, invoke, _ = converter
    path = tmp_path / "materials.json"
    document = _database_document()
    document["materials"] = {}
    _write_document(path, document)

    _assert_rejected(path, invoke, KEYS_MESSAGE)


def test_stl_preserved_database_rejects_reserved_material_names(tmp_path):
    path = tmp_path / "materials.json"
    _write_document(path, _database_document())
    document = json.loads(path.read_text(encoding="utf-8"))
    document["materials"][MATERIAL_KEYS[0]]["name"] = "soil+air"
    _write_document(path, document)
    original = path.read_bytes()

    with pytest.raises(ValueError, match="reserved for automatically averaged material"):
        _invoke_stl(path)

    assert path.read_bytes() == original


def test_stl_preserved_database_rejects_reserved_original_ids(tmp_path):
    path = tmp_path / "materials.json"
    _write_document(path, _database_document())
    document = json.loads(path.read_text(encoding="utf-8"))
    document["materials"][MATERIAL_KEYS[0]]["metadata"]["original_id"] = "soil+air"
    _write_document(path, document)
    original = path.read_bytes()

    with pytest.raises(ValueError, match="reserved for automatically averaged material"):
        _invoke_stl(path)

    assert path.read_bytes() == original


def test_step_preserved_database_rejects_reserved_material_names(tmp_path):
    path = tmp_path / "materials.json"
    _write_document(path, _database_document())
    document = json.loads(path.read_text(encoding="utf-8"))
    document["materials"][MATERIAL_KEYS[0]]["name"] = "soil+air"
    _write_document(path, document)
    original = path.read_bytes()

    with pytest.raises(ValueError, match="reserved for automatically averaged material"):
        _invoke_step(path)

    assert path.read_bytes() == original


def test_step_preserved_database_rejects_reserved_original_ids(tmp_path):
    path = tmp_path / "materials.json"
    _write_document(path, _database_document())
    document = json.loads(path.read_text(encoding="utf-8"))
    document["materials"][MATERIAL_KEYS[0]]["metadata"]["original_id"] = "soil+air"
    _write_document(path, document)
    original = path.read_bytes()

    with pytest.raises(ValueError, match="reserved for automatically averaged material"):
        _invoke_step(path)

    assert path.read_bytes() == original


def test_stl_preserved_database_keeps_user_properties(tmp_path):
    path = tmp_path / "materials.json"
    _write_document(path, _database_document())
    document = json.loads(path.read_text(encoding="utf-8"))
    document["materials"][MATERIAL_KEYS[0]]["base"]["relative_permittivity"] = 4.0
    document["materials"][MATERIAL_KEYS[0]]["metadata"]["user_note"] = "keep me"
    _write_document(path, document)
    original = path.read_bytes()

    _invoke_stl(path)

    preserved = json.loads(path.read_text(encoding="utf-8"))
    assert preserved["materials"][MATERIAL_KEYS[0]]["base"]["relative_permittivity"] == 4.0
    assert preserved["materials"][MATERIAL_KEYS[0]]["metadata"]["user_note"] == "keep me"
    assert path.read_bytes() == original


def test_step_preserved_database_keeps_user_properties(tmp_path):
    path = tmp_path / "materials.json"
    _write_document(path, _database_document())
    document = json.loads(path.read_text(encoding="utf-8"))
    document["materials"][MATERIAL_KEYS[0]]["base"]["relative_permittivity"] = 4.0
    document["materials"][MATERIAL_KEYS[0]]["metadata"]["user_note"] = "keep me"
    _write_document(path, document)
    original = path.read_bytes()

    _invoke_step(path)

    preserved = json.loads(path.read_text(encoding="utf-8"))
    assert preserved["materials"][MATERIAL_KEYS[0]]["base"]["relative_permittivity"] == 4.0
    assert preserved["materials"][MATERIAL_KEYS[0]]["metadata"]["user_note"] == "keep me"
    assert path.read_bytes() == original


def test_import_preserved_database_keeps_user_properties(tmp_path):
    path = tmp_path / "materials.json"
    _write_document(path, _database_document())
    document = json.loads(path.read_text(encoding="utf-8"))
    document["materials"][MATERIAL_KEYS[0]]["base"]["relative_permittivity"] = 4.0
    document["materials"][MATERIAL_KEYS[0]]["metadata"]["user_note"] = "keep me"
    _write_document(path, document)
    original = path.read_bytes()

    _invoke_import(path)

    preserved = json.loads(path.read_text(encoding="utf-8"))
    assert preserved["materials"][MATERIAL_KEYS[0]]["base"]["relative_permittivity"] == 4.0
    assert preserved["materials"][MATERIAL_KEYS[0]]["metadata"]["user_note"] == "keep me"
    assert path.read_bytes() == original


def test_stl_malformed_database_does_not_replace_existing_file(tmp_path):
    path = tmp_path / "materials.json"
    _write_text(path, "[]")
    original = path.read_bytes()

    with pytest.raises(ValueError, match=ROOT_MESSAGE):
        _invoke_stl(path)

    assert path.read_bytes() == original


def test_step_malformed_database_does_not_replace_existing_file(tmp_path):
    path = tmp_path / "materials.json"
    _write_text(path, "[]")
    original = path.read_bytes()

    with pytest.raises(ValueError, match=ROOT_MESSAGE):
        _invoke_step(path)

    assert path.read_bytes() == original


def test_import_malformed_database_does_not_replace_existing_file(tmp_path):
    path = tmp_path / "materials.json"
    _write_text(path, "[]")
    original = path.read_bytes()

    with pytest.raises(ValueError, match=ROOT_MESSAGE):
        _invoke_import(path)

    assert path.read_bytes() == original


def test_stl_database_with_null_root_is_not_an_attribute_error(tmp_path):
    path = tmp_path / "materials.json"
    _write_text(path, "null")

    with pytest.raises(ValueError, match=ROOT_MESSAGE) as error:
        _invoke_stl(path)

    assert not isinstance(error.value, AttributeError)


def test_step_database_with_null_root_is_not_an_attribute_error(tmp_path):
    path = tmp_path / "materials.json"
    _write_text(path, "null")

    with pytest.raises(ValueError, match=ROOT_MESSAGE) as error:
        _invoke_step(path)

    assert not isinstance(error.value, AttributeError)


def test_import_database_with_null_root_is_not_an_attribute_error(tmp_path):
    path = tmp_path / "materials.json"
    _write_text(path, "null")

    with pytest.raises(ValueError, match=ROOT_MESSAGE) as error:
        _invoke_import(path)

    assert not isinstance(error.value, AttributeError)


def test_stl_database_with_null_database_member_is_not_an_attribute_error(tmp_path):
    path = tmp_path / "materials.json"
    _write_text(path, '{"database": null, "materials": {}}')

    with pytest.raises(ValueError, match=DATABASE_MESSAGE) as error:
        _invoke_stl(path)

    assert not isinstance(error.value, AttributeError)


def test_step_database_with_null_database_member_is_not_an_attribute_error(tmp_path):
    path = tmp_path / "materials.json"
    _write_text(path, '{"database": null, "materials": {}}')

    with pytest.raises(ValueError, match=DATABASE_MESSAGE) as error:
        _invoke_step(path)

    assert not isinstance(error.value, AttributeError)


def test_import_database_with_null_database_member_is_not_an_attribute_error(tmp_path):
    path = tmp_path / "materials.json"
    _write_text(path, '{"database": null, "materials": {}}')

    with pytest.raises(ValueError, match=DATABASE_MESSAGE) as error:
        _invoke_import(path)

    assert not isinstance(error.value, AttributeError)


def test_stl_database_with_null_materials_member_is_not_an_attribute_error(tmp_path):
    path = tmp_path / "materials.json"
    _write_text(path, '{"database": {"id": "materials"}, "materials": null}')

    with pytest.raises(ValueError, match=MATERIALS_MESSAGE) as error:
        _invoke_stl(path)

    assert not isinstance(error.value, AttributeError)


def test_step_database_with_null_materials_member_is_not_an_attribute_error(tmp_path):
    path = tmp_path / "materials.json"
    _write_text(path, '{"database": {"id": "materials"}, "materials": null}')

    with pytest.raises(ValueError, match=MATERIALS_MESSAGE) as error:
        _invoke_step(path)

    assert not isinstance(error.value, AttributeError)


def test_import_database_with_null_materials_member_is_not_an_attribute_error(tmp_path):
    path = tmp_path / "materials.json"
    _write_text(path, '{"database": {"id": "materials"}, "materials": null}')

    with pytest.raises(ValueError, match=MATERIALS_MESSAGE) as error:
        _invoke_import(path)

    assert not isinstance(error.value, AttributeError)


def test_stl_database_with_list_root_reports_path(tmp_path):
    path = tmp_path / "materials.json"
    _write_text(path, "[]")

    with pytest.raises(ValueError) as error:
        _invoke_stl(path)

    assert str(path) in str(error.value)


def test_step_database_with_list_root_reports_path(tmp_path):
    path = tmp_path / "materials.json"
    _write_text(path, "[]")

    with pytest.raises(ValueError) as error:
        _invoke_step(path)

    assert str(path) in str(error.value)


def test_import_database_with_list_root_reports_path(tmp_path):
    path = tmp_path / "materials.json"
    _write_text(path, "[]")

    with pytest.raises(ValueError) as error:
        _invoke_import(path)

    assert str(path) in str(error.value)


def test_stl_database_with_invalid_json_reports_parse_message(tmp_path):
    path = tmp_path / "materials.json"
    _write_text(path, '{"database":')

    with pytest.raises(ValueError) as error:
        _invoke_stl(path)

    assert JSON_MESSAGE in str(error.value)


def test_step_database_with_invalid_json_reports_parse_message(tmp_path):
    path = tmp_path / "materials.json"
    _write_text(path, '{"database":')

    with pytest.raises(ValueError) as error:
        _invoke_step(path)

    assert JSON_MESSAGE in str(error.value)


def test_import_database_with_invalid_json_reports_parse_message(tmp_path):
    path = tmp_path / "materials.json"
    _write_text(path, '{"database":')

    with pytest.raises(ValueError) as error:
        _invoke_import(path)

    assert JSON_MESSAGE in str(error.value)
