"""Read placed STEP occurrences and write named XCAF assemblies."""

from pathlib import Path

import numpy as np

from ..assembly import Assembly
from ..geometry import CADGeometry


def read_step(path, materials=None, *, sheet_faces=None):
    """Read a .step or .stp into an assembly, preserving file placements.

    Lengths exposed to Python are metres. Transform the returned assembly
    before passing it to either solver.
    """
    from .. import occ
    from ..voxelization.markers import classify_marker_name
    from .step_parser import placed_parts

    path = Path(path).expanduser().resolve()
    if path.suffix.lower() not in (".step", ".stp") or not path.is_file():
        raise ValueError(f"Expected an existing .step or .stp file: {path}")
    assembly = Assembly(source=str(path))
    for part in placed_parts(str(path)):
        marker = classify_marker_name(part.name)
        construct = CADGeometry._reference if marker and occ.dimension(part.shape) < 2 else CADGeometry.from_shape
        assembly.add(construct(part.shape), name=part.name)
        loc = part.occurrence_location.Transformation()
        assembly.metadata[part.name].update(
            raw_name=part.raw_step_name,
            definition_name=part.definition_name,
            layers=part.layers,
            step_id=part.step_entity_id,
            source=part.name_source,
            confidence=part.name_confidence,
            color=part.color,
            occurrence_path=part.occurrence_path,
            marker=marker,
            occurrence_transform_mm=[[loc.Value(i, j) for j in range(1, 5)] for i in range(1, 4)],
        )
    if materials is not None:
        return assembly.assigned(materials, sheet_faces=sheet_faces)
    if sheet_faces:
        raise ValueError("Provide material assignments when using sheet_faces")
    return assembly


def write_assembly(assembly, path):
    """Write global geometry with named components, in the native mm frame."""
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPCAFControl import STEPCAFControl_Writer
    from OCP.STEPControl import STEPControl_AsIs
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TopLoc import TopLoc_Location

    from .step_parser import XCAFDoc_DocumentTool, create_xcaf_document

    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if not assembly.parts:
        raise ValueError("Cannot export an empty assembly")
    _, document = create_xcaf_document()
    shapes = XCAFDoc_DocumentTool.ShapeTool(document.Main())
    parent = shapes.NewShape()
    TDataStd_Name.Set_s(parent, TCollection_ExtendedString("Assembly"))
    for name, body in assembly.parts.items():
        shape = body.shape()
        if body.dimension == 0:
            # The XCAF writer creates an unnamed product for an isolated
            # vertex. A single-element compound keeps the product label.
            from OCP.BRep import BRep_Builder
            from OCP.TopoDS import TopoDS_Compound

            wrapper = TopoDS_Compound()
            builder = BRep_Builder()
            builder.MakeCompound(wrapper)
            builder.Add(wrapper, shape)
            shape = wrapper
        label = shapes.AddShape(shape, False)
        text = TCollection_ExtendedString(name)
        TDataStd_Name.Set_s(label, text)
        TDataStd_Name.Set_s(shapes.AddComponent(parent, label, TopLoc_Location()), text)
    shapes.UpdateAssemblies()
    writer = STEPCAFControl_Writer()
    writer.SetNameMode(True)
    if not writer.Transfer(document, STEPControl_AsIs) or writer.Write(str(path)) != IFSelect_RetDone:
        raise OSError(f"Could not write {path}")
    return path


def read_named_entities(path):
    """Group exact solids and sheets by their STEP entity labels in a flat file."""
    from collections import defaultdict

    from .. import occ

    # Check the optional dependency before accessing its STEP classes.
    # isort: split
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.StepShape import (
        StepShape_ManifoldSolidBrep,
        StepShape_ShellBasedSurfaceModel,
    )

    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise ValueError(f"Cannot read STEP file {path}")
    model = reader.StepModel()
    groups = defaultdict(list)
    items = (StepShape_ManifoldSolidBrep, StepShape_ShellBasedSurfaceModel)
    if reader.TransferRoots() != 1:
        raise ValueError("Expected a flat global STEP export. Use cad.read_step for assemblies.")
    root = reader.OneShape()
    for i in range(1, model.NbEntities() + 1):
        entity = model.Value(i)
        if not isinstance(entity, items):
            continue
        name = entity.Name().ToCString()
        if not reader.TransferOne(i):
            raise ValueError(f"Could not import STEP shape {name!r}")
        groups[name].append(reader.Shape(reader.NbShapes()))
    if not groups:
        raise ValueError("No named solids or sheets found in the STEP export.")
    # Reject assemblies, missing surfaces and unexpected placements instead
    # of guessing by file order, colour, nearest centroid or bounding box.
    combined = occ.compound(s for group in groups.values() for s in group)
    if not np.allclose(occ.bounds(root), occ.bounds(combined), atol=1e-6, rtol=1e-10) or any(
        sum(1 for _ in occ.parts(root, kind)) != sum(1 for _ in occ.parts(combined, kind)) for kind in ("Solid", "Face")
    ):
        raise ValueError("Expected a complete STEP export in global coordinates")
    for name, parts in groups.items():
        yield name, occ.compound(parts)


def write_named_entities(path, objects):
    """Label the STEP entities via OCCT's transfer map, independent of shape order."""
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPConstruct import STEPConstruct
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    from OCP.StepShape import StepShape_ShellBasedSurfaceModel
    from OCP.TCollection import TCollection_HAsciiString

    from .. import occ

    pieces = []
    for label, shape in objects.items():
        for item in (*occ.parts(shape, "Solid"), *occ.free_faces(shape)):
            pieces.append((item, label))
    writer = STEPControl_Writer()
    if writer.Transfer(occ.compound(s for s, _ in pieces), STEPControl_AsIs) != IFSelect_RetDone:
        raise ValueError("Failed to transfer named objects to STEP")
    process = writer.WS().TransferWriter().FinderProcess()
    for shape, label in pieces:
        item = STEPConstruct.FindEntity_s(process, shape)
        if item is None:
            raise ValueError(f"Cannot label STEP geometry for {label}")
        item.SetName(TCollection_HAsciiString(label))

    # Standalone faces are wrapped in a shell-based surface model.
    # Label the enclosing model as well as the individual faces.
    model = writer.Model()
    for i in range(1, model.NbEntities() + 1):
        entity = model.Value(i)
        if not isinstance(entity, StepShape_ShellBasedSurfaceModel):
            continue
        labels = set()
        for j in range(1, entity.NbSbsmBoundary() + 1):
            boundary = entity.SbsmBoundaryValue(j)
            shell = boundary.OpenShell() or boundary.ClosedShell()
            labels.update(shell.CfsFacesValue(k).Name().ToCString() for k in range(1, shell.NbCfsFaces() + 1))
        if len(labels) != 1 or "" in labels:
            raise ValueError("Cannot identify the owner of a STEP sheet")
        entity.SetName(TCollection_HAsciiString(labels.pop()))
    if writer.Write(str(path)) != IFSelect_RetDone:
        raise OSError(f"Could not write {path}")
