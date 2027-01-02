# Copyright (c) 2026 Mahdee Abir
# Copyright (C) 2026: The University of Edinburgh, United Kingdom
#
# Originally developed for STEP-to-gprMax and distributed under the MIT
# License. This adapted version is part of gprMax and is distributed under the
# GNU General Public License, version 3 or (at your option) any later version.
# See gprMax/cad/third_party/STEP-to-gprMax-LICENSE.txt.

"""Read named STEP occurrences in the native OpenCASCADE millimetre frame."""

import itertools
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ._occ import (
    Bnd_Box,
    BRep_Tool,
    BRepBuilderAPI_Transform,
    GProp_GProps,
    IFSelect_RetDone,
    OCCError,
    STEPCAFControl_Reader,
    TDF_Label,
    TDF_LabelSequence,
    TDocStd_Document,
    TopLoc_Location,
    TopologyExplorer,
    XCAFApp_Application,
    XCAFDoc_ColorType,
    XCAFDoc_DocumentTool,
    brepbndlib,
    brepgprop,
    label_fallback_name,
    label_name,
    step_entity_labeller,
)
from .step_metadata import (
    StepMetadata,
    is_generated_name,
    is_generic_cad_name,
    semantic_leaf_name,
)

_REPRESENTATION_NAME_RE = re.compile(
    r"(?:ADVANCED_BREP_SHAPE_REPRESENTATION|MANIFOLD_SURFACE_SHAPE_REPRESENTATION)" r"\s*\(\s*'((?:[^']|'')*)'",
    flags=re.IGNORECASE,
)


@dataclass
class Part:
    uid: int
    shape: Any
    loc: TopLoc_Location
    name: str
    orig_name: str
    color: Tuple[float, float, float]
    definition_name: str = ""
    layers: tuple[str, ...] = ()
    step_entity_id: Optional[int] = None
    name_source: str = "xcaf"
    name_confidence: str = "exact"
    raw_step_name: Optional[str] = None
    occurrence_path: tuple[str, ...] = ()
    occurrence_location: Optional[Any] = None


def sanitise_identifier(name: str) -> str:
    s = (name or "").strip()
    s = s.replace(" ", "_")
    s = re.sub(r"[^A-Za-z0-9_]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "Unnamed"


def _step_representation_names(step_path: str) -> List[str]:
    """Return shape-representation names as a fallback for weak STEP metadata.

    Some exporters, including the CST AP242 file used by the toolbox example,
    attach useful names to shape representations but not to the XCAF labels
    produced by OpenCascade. In that case the labels look like ``0:1:1:2``.
    The representation order is stable for these flat part files and recovers
    names such as ``PATCH`` and ``Ports|port1``. Proper XCAF names always take
    precedence, particularly for hierarchical assemblies.
    """
    try:
        with open(step_path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return []

    names = []
    for match in _REPRESENTATION_NAME_RE.finditer(text):
        name = match.group(1).replace("''", "'").strip()
        if "|" in name:
            name = name.rsplit("|", 1)[-1].strip()
        names.append(name)
    return names


def _is_generated_xcaf_name(name: str) -> bool:
    """Whether *name* is an OpenCascade label path rather than a CAD name."""
    return is_generated_name(name)


def _is_null_shape(shp: Any) -> bool:
    try:
        return shp is None or (hasattr(shp, "IsNull") and shp.IsNull())
    except Exception:
        return True


def _shape_topology_counts(shape: Any) -> Dict[str, int]:
    """Return rotation-independent topological counts for grouping hints."""
    topology = TopologyExplorer(shape)
    return {
        "solids": sum(1 for _ in topology.solids()),
        "shells": sum(1 for _ in topology.shells()),
        "faces": sum(1 for _ in topology.faces()),
        "edges": sum(1 for _ in topology.edges()),
        "vertices": sum(1 for _ in topology.vertices()),
    }


def _principal_moments(properties: GProp_GProps, volume: Optional[float]) -> Optional[Tuple[float, float, float]]:
    """Return sorted principal volume moments about the centre of mass."""
    if volume is None or volume <= 0:
        return None
    matrix = properties.MatrixOfInertia()
    values = np.asarray(
        [[float(matrix.Value(row, column)) for column in range(1, 4)] for row in range(1, 4)],
        dtype=np.float64,
    )
    # OpenCascade's matrix is symmetric; symmetrising suppresses insignificant
    # round-off before the Hermitian eigensolver is used.
    moments = np.linalg.eigvalsh(0.5 * (values + values.T))
    moments = np.maximum(moments, 0.0)
    return tuple(float(value) for value in moments)


def get_label_name(label: Any) -> str:
    """Human-readable label name via TDataStd_Name, else ''."""
    try:
        return label_name(label)
    except Exception:
        pass
    return ""


def create_xcaf_document() -> Tuple[Any, TDocStd_Document]:
    """Create and initialise an XCAF document."""
    app = XCAFApp_Application.GetApplication()
    doc = TDocStd_Document("MDTV-XCAF")
    app.InitDocument(doc)
    return app, doc


def topology_vertices(shape: Any) -> List[Tuple[float, float, float]]:
    """Return unique topological vertices for point and wire CAD markers."""
    if _is_null_shape(shape):
        return []
    points = []
    seen = set()
    for vertex in TopologyExplorer(shape).vertices():
        point = BRep_Tool.Pnt(vertex)
        value = (float(point.X()), float(point.Y()), float(point.Z()))
        key = tuple(round(coordinate, 15) for coordinate in value)
        if key not in seen:
            seen.add(key)
            points.append(value)
    return points


def get_best_color(color_tool: Any, labels_to_try: List[Any], default=(0.8, 0.8, 0.8)) -> Tuple[float, float, float]:
    """Colour inheritance: try Surf then Gen across labels in order."""
    for lbl in labels_to_try:
        if lbl is None:
            continue
        try:
            for ct in (XCAFDoc_ColorType.XCAFDoc_ColorSurf, XCAFDoc_ColorType.XCAFDoc_ColorGen):
                ok, c = color_tool.GetColor(lbl, ct)
                if ok:
                    return (c.Red(), c.Green(), c.Blue())
        except OCCError:
            continue
    return default


def shape_for_ops(p: Part) -> Any:
    """
    Return an operations-space (world-space) shape.

    In an XCAF assembly, part geometry is typically defined in local coordinates
    and the instance placement is stored as a TopLoc_Location on the occurrence.
    This function applies that placement exactly once.
    """
    shp = p.shape
    if _is_null_shape(shp):
        return shp

    if (p.loc is not None) and (not p.loc.IsIdentity()):
        shp = BRepBuilderAPI_Transform(shp, p.loc.Transformation(), True).Shape()

    return shp


def collect_shapes_recursive(
    shape_tool: Any,
    label: Any,
    out_list: List[Part],
    color_tool: Any,
    loc_accum: TopLoc_Location = TopLoc_Location(),
    name_accum: str = "",
    occ_label: Optional[Any] = None,
    parent_labels: Optional[List[Any]] = None,
) -> None:
    """
    Occurrence-aware traversal.

    Naming: occurrence label name wins (if present).
    Placement: accumulate reference locations.
    Colour: occurrence -> definition -> nearest parents.
    """
    if parent_labels is None:
        parent_labels = []

    # Reference / occurrence
    if shape_tool.IsReference(label):
        ref = TDF_Label()
        shape_tool.GetReferredShape(label, ref)

        occ_name = (get_label_name(label) or label_fallback_name(label) or "").strip()
        new_name = occ_name or name_accum
        new_loc = loc_accum.Multiplied(shape_tool.GetLocation(label))

        collect_shapes_recursive(
            shape_tool=shape_tool,
            label=ref,
            out_list=out_list,
            color_tool=color_tool,
            loc_accum=new_loc,
            name_accum=new_name,
            occ_label=label,
            parent_labels=parent_labels + [label],
        )
        return

    # Assembly
    if shape_tool.IsAssembly(label):
        children = TDF_LabelSequence()
        shape_tool.GetComponents(label, children)

        asm_name = (get_label_name(label) or label_fallback_name(label) or "").strip()
        if asm_name:
            name_accum = asm_name

        for i in range(children.Length()):
            child = children.Value(i + 1)
            collect_shapes_recursive(
                shape_tool=shape_tool,
                label=child,
                out_list=out_list,
                color_tool=color_tool,
                loc_accum=loc_accum,
                name_accum=name_accum,
                occ_label=occ_label,
                parent_labels=parent_labels + [label],
            )
        return

    # Leaf
    if shape_tool.IsSimpleShape(label):
        shape = shape_tool.GetShape(label)

        leaf_name = (get_label_name(label) or label_fallback_name(label) or "").strip()
        name = name_accum or leaf_name or f"Part_{len(out_list) + 1}"

        labels_to_try = []
        if occ_label is not None:
            labels_to_try.append(occ_label)
        labels_to_try.append(label)
        labels_to_try.extend(reversed(parent_labels[-6:]))

        color = get_best_color(color_tool, labels_to_try, default=(0.8, 0.8, 0.8))

        out_list.append(
            Part(
                uid=len(out_list) + 1,
                shape=shape,
                loc=loc_accum,
                name=name,
                orig_name=name,
                color=color,
                definition_name=get_label_name(label).strip(),
                occurrence_location=loc_accum,
                occurrence_path=tuple(get_label_name(t) or label_fallback_name(t) or "" for t in parent_labels),
            )
        )
        return

    # Rare fallback: still a shape
    if shape_tool.IsShape(label):
        shape = shape_tool.GetShape(label)
        nm = (
            name_accum or get_label_name(label) or label_fallback_name(label) or ""
        ).strip() or f"Part_{len(out_list)+1}"

        labels_to_try = []
        if occ_label is not None:
            labels_to_try.append(occ_label)
        labels_to_try.append(label)
        labels_to_try.extend(reversed(parent_labels[-6:]))

        color = get_best_color(color_tool, labels_to_try, default=(0.8, 0.8, 0.8))

        out_list.append(
            Part(
                uid=len(out_list) + 1,
                shape=shape,
                loc=loc_accum,
                name=nm,
                orig_name=nm,
                color=color,
                definition_name=get_label_name(label).strip(),
                occurrence_location=loc_accum,
                occurrence_path=tuple(get_label_name(t) or label_fallback_name(t) or "" for t in parent_labels),
            )
        )
        return


def load_step_with_hierarchy(step_path: str) -> List[Part]:
    """Load STEP into XCAF, return leaf occurrences with accumulated placement & names."""
    _, doc = create_xcaf_document()
    shape_tool = XCAFDoc_DocumentTool.ShapeTool(doc.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool(doc.Main())

    reader = STEPCAFControl_Reader()
    reader.SetColorMode(True)
    reader.SetNameMode(True)
    reader.SetLayerMode(True)

    # Stay in the kernel's native millimetres. Changing OCCT's global
    # unit to metres would also rescale subsequent reads and writes.
    if reader.ReadFile(step_path) != IFSelect_RetDone:
        raise RuntimeError("STEP read error.")
    if not reader.Transfer(doc):
        raise RuntimeError("Transfer to XCAF failed.")

    roots = TDF_LabelSequence()
    shape_tool.GetFreeShapes(roots)

    parts: List[Part] = []
    for i in range(roots.Length()):
        collect_shapes_recursive(
            shape_tool=shape_tool,
            label=roots.Value(i + 1),
            out_list=parts,
            color_tool=color_tool,
            loc_accum=TopLoc_Location(),
            name_accum="",
        )

    metadata = StepMetadata.from_file(step_path)
    transfer_reader = reader.Reader().WS().TransferReader()
    entity_label = step_entity_labeller(reader, metadata)

    for part in parts:
        resolved = None
        entity = None
        for mode in (1, 0):
            entity = transfer_reader.EntityFromShapeResult(part.shape, mode)
            if entity is not None:
                break
        if entity is not None:
            label_text = entity_label(entity)
            match = re.fullmatch(r"#(\d+)", label_text)
            if match:
                part.step_entity_id = int(match.group(1))
                resolved = metadata.resolve_name(part.step_entity_id)
                part.layers = tuple(
                    sorted(
                        {
                            layer.name
                            for ref in metadata.reverse_references.get(part.step_entity_id, ())
                            if (layer := metadata.entities[ref]).entity_type == "PRESENTATION_LAYER_ASSIGNMENT"
                            and layer.name
                        }
                    )
                )

        weak_xcaf_name = _is_generated_xcaf_name(part.name) or is_generic_cad_name(part.name)
        if not weak_xcaf_name:
            part.name_source = "xcaf"
            part.name_confidence = "exact"
            part.raw_step_name = part.name
        elif (
            part.definition_name
            and not _is_generated_xcaf_name(part.definition_name)
            and not is_generic_cad_name(part.definition_name)
            and (resolved is None or resolved.graph_distance or resolved.confidence == "low")
        ):
            # An unnamed occurrence can still refer to a named PRODUCT.
            # Copy the string while the XCAF document owns its labels.
            part.raw_step_name = part.definition_name
            part.name = part.orig_name = semantic_leaf_name(part.definition_name)
            part.name_source = "xcaf_definition"
            part.name_confidence = "exact"
        elif resolved is not None:
            part.name = resolved.name
            part.orig_name = resolved.name
            part.name_source = resolved.source_entity_type
            part.name_confidence = resolved.confidence
            part.raw_step_name = resolved.raw_name
        elif is_generic_cad_name(part.name) or _is_generated_xcaf_name(part.name):
            part.name_source = "xcaf_generic"
            part.name_confidence = "low"
            part.raw_step_name = part.name

    # Last-resort compatibility for flat files whose transferred shapes cannot
    # be linked back to STEP entities. This fallback is explicitly lower
    # confidence because it uses representation order.
    fallback_names = _step_representation_names(step_path)
    if len(fallback_names) == len(parts):
        for part, fallback_name in zip(parts, fallback_names):
            if fallback_name and _is_generated_xcaf_name(part.name):
                part.name = semantic_leaf_name(fallback_name)
                part.orig_name = part.name
                part.name_source = "representation_order_fallback"
                part.name_confidence = "low"
                part.raw_step_name = fallback_name
    return parts


def explode_to_solids(parts: List[Part], ops_shape: Dict[int, Any]) -> List[Part]:
    """Explode any leaf whose ops-shape contains >1 solid. Returns new Parts in ops space."""
    # Keep identifiers local to one import, including concurrent readers.
    new_uids = itertools.count(max((part.uid for part in parts), default=0) + 1)
    new_parts: List[Part] = []
    for p in parts:
        shp = ops_shape.get(p.uid)
        if _is_null_shape(shp):
            new_parts.append(p)
            continue

        solids = list(TopologyExplorer(shp).solids())
        if len(solids) <= 1:
            new_parts.append(p)
            continue

        base = (p.name or "Unnamed").strip()
        for i, s in enumerate(solids, 1):
            new_parts.append(
                Part(
                    uid=next(new_uids),
                    shape=s,  # already ops space
                    loc=TopLoc_Location(),  # identity
                    name=f"{base} #S{i}",
                    orig_name=p.orig_name,
                    color=p.color,
                    definition_name=p.definition_name,
                    layers=p.layers,
                    step_entity_id=p.step_entity_id,
                    name_source=p.name_source,
                    name_confidence=p.name_confidence,
                    raw_step_name=p.raw_step_name,
                    occurrence_path=p.occurrence_path,
                    occurrence_location=p.occurrence_location,
                )
            )
    return new_parts


def disambiguate_duplicate_names(parts: List[Part]) -> None:
    """Make names unique (stable, deterministic, identifier-safe)."""
    counts = defaultdict(int)
    reserved = {part.name for part in parts}
    for part in parts:
        base = part.name.strip() or "Unnamed"
        counts[base] += 1
        part.name = base
        if counts[base] > 1:
            while f"{base}_{counts[base]}" in reserved:
                counts[base] += 1
            part.name = f"{base}_{counts[base]}"
            reserved.add(part.name)


def placed_parts(step_path: str) -> List[Part]:
    """Read uniquely named leaf occurrences with placement baked in once, in mm."""
    parts = load_step_with_hierarchy(step_path)
    if not parts:
        raise ValueError(f"No components in {step_path}")
    for part in parts:
        part.shape = shape_for_ops(part)
        part.loc = TopLoc_Location()
        if _is_null_shape(part.shape):
            raise ValueError(f"Empty STEP shape for {part.name!r}")
    parts = explode_to_solids(parts, {p.uid: p.shape for p in parts})
    for part in parts:
        part.name = sanitise_identifier(part.name)
    disambiguate_duplicate_names(parts)
    return parts


def attach_metrics(part: Part) -> None:
    """Compute SI properties of a placed component for material grouping."""
    bb = Bnd_Box()
    brepbndlib.AddOptimal(part.shape, bb, False, False)
    if bb.IsVoid():
        raise ValueError(f"Empty STEP bounds for {part.name!r}")
    volume, area = GProp_GProps(), GProp_GProps()
    brepgprop.VolumeProperties(part.shape, volume, True)
    brepgprop.SurfaceProperties(part.shape, area)
    # The kernel stays in mm even for micron-scale conductors. Convert
    # measurements to SI here, never by rescaling the geometry for meshing.
    bounds = np.asarray(bb.Get()) * 1e-3
    moments = _principal_moments(volume, volume.Mass())
    part.cad = {
        "ok_bbox": True,
        "ok_props": True,
        "bbox_xyzxyz": tuple(bounds),
        "bbox_dims_xyz": tuple(bounds[3:] - bounds[:3]),
        "vol_m3": volume.Mass() * 1e-9,
        "area_m2": area.Mass() * 1e-6,
        "topology_counts": _shape_topology_counts(part.shape),
        "principal_moments_m5": None if moments is None else tuple(m * 1e-15 for m in moments),
    }
