"""Check accepted keywords and the published solver comparison against the API."""

import ast
import csv
import inspect
import re
from pathlib import Path

import pytest

import gprMax
from gprMax.user_objects.user_objects import GridUserObject, UserObject
from gprMax.toolboxes.GPRAntennaModels.GSSI import antenna_like_GSSI_400, antenna_like_GSSI_1500
from gprMax.toolboxes.GPRAntennaModels.MALA import antenna_like_MALA_1200

pytestmark = pytest.mark.unit
DOCS = Path(__file__).resolve().parents[1] / "docs/source"


COMMANDS = [
    cls
    for _, cls in inspect.getmembers(gprMax, inspect.isclass)
    if issubclass(cls, UserObject) and not inspect.isabstract(cls)
]


@pytest.fixture(scope="module")
def solver_comparison():
    table = DOCS / "_includes/solver_api.csv"
    with table.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len({row["Public name"] for row in rows}) == len(rows)
    return {row["Public name"]: row for row in rows}


def test_solver_comparison_covers_public_api(solver_comparison):
    public = {k: obj for k, obj in vars(gprMax).items() if callable(obj) and not k.startswith("_")}
    assert solver_comparison.keys() == public.keys()
    columns = ("FDTD", "Standalone 3D", "Standalone 2D", "Yee host", "Subgrid 3D", "Subgrid 2D")
    statuses = {"Accepted", "Restricted", "Ignored", "Rejected", "Nested", "N/A"}
    for name, row in solver_comparison.items():
        assert row["Notes"], name
        for column in columns:
            assert row[column] in statuses, (name, column)
        obj = public[name]
        signature = inspect.signature(obj)
        plain = signature.replace(
            parameters=[p.replace(annotation=p.empty) for p in signature.parameters.values()],
            return_annotation=signature.empty,
        )
        assert row["Call signature"] == f"{name}{plain}"
        allowed = {
            p.name for p in signature.parameters.values()
            if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        }
        if obj is gprMax.ObjectState:
            # Study-specific overrides are passed through **parameters.
            assert allowed <= set(row["Accepted keyword names"].split(", "))
        else:
            allowed.update(getattr(obj, "_allowed_kwargs", None) or ())
            assert row["Accepted keyword names"] == ", ".join(sorted(allowed)), name


def test_dgtd_reference_covers_solver_comparison(solver_comparison):
    """Keep the shorter on-page tables consistent with the downloadable map."""
    source = (DOCS / "DGTD_API_reference.rst").read_text(encoding="utf-8").split(".. _dgtd-api-reference:", 1)[1]
    columns = ("Standalone 3D", "Standalone 2D", "Yee host", "Subgrid 3D", "Subgrid 2D")
    labels = {
        "Accepted": "Yes", "Restricted": "Check", "Rejected": "No",
        "Ignored": "Ignored", "Nested": "Option", "N/A": "—",
    }
    published = {}
    for table in source.split(".. csv-table::")[1:]:
        options, data = table.split("\n\n", 2)[:2]
        assert ":header: Python name, 3D DG, 2D DG, Yee host, 3D subgrid, 2D subgrid" in options
        for link, *cells in csv.reader(data.splitlines(), skipinitialspace=True):
            # Shared commands link to the Python signature, DGTD controls to a section.
            name = link.split("`")[1].lstrip(".").split()[0]
            assert name not in published
            published[name] = cells
    for name, row in solver_comparison.items():
        if all(row[col] == "N/A" for col in columns):
            # Study inputs and result types are described outside the placement tables.
            assert f":py:obj:`.{name}`" in source
        else:
            assert published.pop(name) == [labels[row[col]] for col in columns], name
    assert not published


def test_dgtd_constructor_argument_tables(solver_comparison):
    """Check keyword coverage independently of the examples' chosen arguments."""
    reference = (DOCS / "DGTD_API_reference.rst").read_text(encoding="utf-8").split(".. _dgtd-api-reference:", 1)[1]
    for name, row in solver_comparison.items():
        if row["Area"] != "DGTD controls":
            continue
        # The hp policy table is shared with the worked refinement examples.
        source = (DOCS / "DGTD_refinement.rst").read_text(encoding="utf-8") if name == "DGTDHPRefinement" else reference
        section = re.split(rf"\n{name}\n[-^]{{3}}", source, maxsplit=1)[1]
        table = section.split(".. list-table::", 1)[1].split("\n\n", 2)[1]
        fields = re.findall(r"^   \* - (.+)$", table, re.MULTILINE)
        documented = set(re.findall(r"``(\w+)``", " ".join(fields)))
        assert documented == set(inspect.signature(getattr(gprMax, name)).parameters), name


@pytest.mark.parametrize("column", ["FDTD", "Yee host", "Standalone 3D", "Standalone 2D"])
@pytest.mark.parametrize(
    "name",
    [
        "DGTDMesh", "DGTDSolver", "DGTDMeshRefinement", "DGTDHPRefinement",
        "MagneticAveraging", "DispersiveAveraging",
    ],
)
def test_solver_comparison_matches_scene_preview(solver_comparison, column, name):
    scene = gprMax.Scene()
    domain = gprMax.DGTDDomain if column.startswith("Standalone") else gprMax.Domain
    scene.add(domain((0.04, 0.04, float("inf") if column == "Standalone 2D" else 0.04)))
    scene.add(gprMax.Discretisation((0.001,) * 3))
    scene.add(gprMax.TimeWindow(time=1e-9))
    scene.add(gprMax.PMLThickness(0))
    scene.add(gprMax.Waveform(wave_type="ricker", amp=1, freq=2e9, id="w"))
    if column == "Yee host":
        scene.add(gprMax.SubGridDGTD((0.01,) * 3, (0.02,) * 3, id="insert"))
    if solver_comparison[name][column] == "Nested":
        with pytest.raises(TypeError, match=name):
            scene.add(getattr(gprMax, name)())
        return
    scene.add(getattr(gprMax, name)())
    report = scene.validate()
    if any(item.startswith(name) for item in report.ignored):
        assert solver_comparison[name][column] == "Ignored"
        with pytest.raises(ValueError, match="strict=True"):
            scene.validate(strict=True)
    else:
        assert solver_comparison[name][column] in {"Accepted", "Restricted"}


def test_solver_comparison_matches_patch_commands(solver_comparison):
    from gprMax.dgtd.user_objects import _bulk_types, _host_types, _volume_radiation, native_objects
    from gprMax.user_objects.user_objects import GeometryUserObject

    # A frill can be parsed as a native source, but it cannot run with the
    # Verlet integrators required by the coupling.
    available = {*native_objects(), *_bulk_types(), *_host_types()} - {gprMax.MagneticFrillSource}
    for cls in COMMANDS:
        if issubclass(cls, GeometryUserObject):
            continue
        row = solver_comparison[cls.__name__]
        assert (row["Subgrid 3D"] in {"Accepted", "Restricted"}) == (cls in available), cls
    for cls in _volume_radiation():
        row = solver_comparison[cls.__name__]
        assert row["Subgrid 2D"] == row["Standalone 2D"] == "Rejected", cls


@pytest.mark.parametrize("command", COMMANDS, ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("value", [None, False, 0, ""])
def test_every_public_command_rejects_unknown_keywords(command, value):
    # Python's explicit signatures reject the extra keyword before evaluating
    # missing required arguments; legacy **kwargs constructors must do so too.
    with pytest.raises(TypeError, match="unexpected keyword.*misspelled_option"):
        command(misspelled_option=value)


@pytest.mark.parametrize(
    "command", [cls for cls in COMMANDS if cls._allowed_kwargs is not None], ids=lambda cls: cls.__name__
)
def test_declared_keyword_schema_covers_literal_keyword_reads(command):
    """Catch schema drift when a command gains an option in its implementation."""
    tree = ast.parse(inspect.getsource(command))
    used = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Subscript)
            and ast.unparse(node.value) in ("self.kwargs", "kwargs")
            and isinstance(node.slice, ast.Constant)
        ):
            used.add(node.slice.value)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and ast.unparse(node.func.value) in ("self.kwargs", "kwargs")
            and node.args
            and isinstance(node.args[0], ast.Constant)
        ):
            used.add(node.args[0].value)
    assert used <= command._allowed_kwargs


def test_optional_typo_reports_command_and_suggests_exact_spelling():
    with pytest.raises(TypeError, match=r"Box \(#box\).*averagin.*did you mean 'averaging'"):
        gprMax.Box(p1=(0, 0, 0), p2=(1, 1, 1), material_id="free_space", averagin=False)
    with pytest.raises(TypeError, match="averagin.*materialid"):
        gprMax.Box(averagin=None, materialid=0)


@pytest.mark.parametrize("key,value", [("material_id", "free_space"), ("material_ids", ["free_space"] * 3)])
def test_geometry_material_forms_and_optional_controls_are_retained(key, value):
    kwargs = dict(p1=(0, 0, 0), p2=(1, 1, 1), averaging=False, tag="target")
    kwargs[key] = value
    assert gprMax.Box(**kwargs).kwargs == kwargs


@pytest.mark.parametrize(
    "command", [gprMax.DiscretePlaneWaveAngles, gprMax.DiscretePlaneWaveVector, gprMax.DiscretePlaneWaveAxial]
)
def test_plane_wave_window_keywords_used_by_shared_helper_are_retained(command):
    obj = command(start=0, stop=1e-9)
    assert obj.kwargs == {"start": 0, "stop": 1e-9}


def test_geometry_import_legacy_keyword_still_gives_migration_error():
    with pytest.raises(ValueError, match="convert-geometry"):
        gprMax.GeometryObjectsRead(p1=(0, 0, 0), geofile="old.h5", matfile="old.txt")


@pytest.mark.parametrize("antenna", [antenna_like_GSSI_1500, antenna_like_GSSI_400, antenna_like_MALA_1200])
@pytest.mark.parametrize("complete", [True, False])
@pytest.mark.parametrize("value", [None, False, 0, ""])
def test_antenna_toolboxes_reject_unknown_optimisation_parameters(antenna, complete, value):
    kwargs = {}
    if complete:
        if antenna is antenna_like_GSSI_1500:
            kwargs = dict(
                absorber1Er=2,
                absorber1sig=0.1,
                absorber2Er=3,
                absorber2sig=0.2,
                pcbEr=4,
                pcbsig=0.01,
                hdpeEr=2.3,
                hdpesig=0,
            )
        else:
            kwargs = dict(excitationfreq=1e9, sourceresistance=100, absorberEr=2, absorbersig=0.1)
    with pytest.raises(TypeError, match="unexpected keyword.*sourceresistnce"):
        antenna(0.5, 0.5, 0.1, **kwargs, sourceresistnce=value)


def test_run_rejects_misspelled_execution_option():
    with pytest.raises(TypeError, match="unexpected keyword.*geometry_fxed"):
        gprMax.run(geometry_fxed=True)


def test_custom_user_objects_can_define_their_own_keyword_contract():
    class CustomObject(GridUserObject):
        order = 1
        hash = "#custom"

        def build(self, grid):
            pass

    assert CustomObject(custom_control=None).kwargs == {"custom_control": None}

    class CustomBox(gprMax.Box):
        _allowed_kwargs = gprMax.Box._allowed_kwargs | {"custom_control"}

    assert CustomBox(custom_control=False).kwargs == {"custom_control": False}
    with pytest.raises(TypeError, match="unexpected keyword.*custom_contol"):
        CustomBox(custom_contol=False)


@pytest.mark.parametrize("value", [None, False, 0, ""])
@pytest.mark.parametrize(
    "study_type",
    [gprMax.GPRStudy, gprMax.PortStudy, gprMax.SourceStudy, gprMax.PlaneWaveStudy, gprMax.EigenmodeStudy],
    ids=lambda cls: cls.__name__,
)
def test_study_overrides_reject_unknown_keywords_before_build(value, study_type):
    scene = gprMax.Scene()
    if study_type is gprMax.GPRStudy:
        obj = gprMax.Rx(p1=(0, 0, 0))
    elif study_type in (gprMax.PortStudy, gprMax.SourceStudy):
        command = gprMax.VoltageSource if study_type is gprMax.PortStudy else gprMax.TransmissionLine
        obj = command(p1=(0, 0, 0), polarisation="z", resistance=50, waveform_id="pulse")
    elif study_type is gprMax.PlaneWaveStudy:
        obj = gprMax.DiscretePlaneWaveAxial(p1=(0, 0, 0), p2=(1, 1, 1), axis="x", psi=0, waveform_id="pulse")
    else:
        obj = gprMax.EigenmodeExcitation(port=1, mode=1)
        scene.add(gprMax.EigenmodePort(port=1, p1=(0, 0, 0), p2=(0, 1, 1), direction="+", modes=1))
    scene.add(obj)
    study = study_type(cases=[gprMax.StudyCase("one", [gprMax.ObjectState(obj, positon=value)])])
    with pytest.raises(ValueError, match="positon"):
        study.bind_scene(scene)


def test_filename_collision_warning_is_shared_by_all_references():
    include = ".. include:: _includes/geometry_output_filenames.rstinc"
    for name in ("input_api.rst", "input_hash_cmds.rst", "output.rst"):
        assert include in (DOCS / name).read_text()
    assert "without confirmation" in (DOCS / "_includes/geometry_output_filenames.rstinc").read_text()
