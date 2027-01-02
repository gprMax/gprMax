"""Read saved parameters and model history without expanding files or executing VBA."""

import ast
import json
import math
import operator
import re
import struct
import zlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

_PARAMETERS = b"Model/Parameters.json"
_HISTORY = b"Model/3D/ModelHistory.json"
_LEGACY = b"Model/3D/Model.mod"
_LEGACY_PARAMETERS = b"Model/3D/Model.par"
_PICKS = b"Model/3D/Model.bwc"
_FACETS = b"Model/3D/Model.fct"
_INDEX = b"Model/3D/Model.alc"
_LIMIT = 32 * 1024**2

LENGTH_UNITS = {
    "nm": 1e-9,
    "um": 1e-6,
    "µm": 1e-6,
    "mm": 1e-3,
    "cm": 1e-2,
    "m": 1,
    "mil": 25.4e-6,
    "in": 0.0254,
    "ft": 0.3048,
}


def _record_data(stream, name, method, crc, size, raw):
    if max(size, raw) > _LIMIT or method not in (0, 8):
        raise ValueError(f"Oversized or unsupported CST record {name!r}")
    data = stream.read(size)
    if method == 8:
        decoder = zlib.decompressobj(-15)
        data = decoder.decompress(data, raw + 1)
        if not decoder.eof or decoder.unused_data:
            raise ValueError("Inconsistent compressed data")
    if len(data) != raw or zlib.crc32(data) != crc:
        raise ValueError(f"CST record integrity check failed for {name!r}")
    return data


def _model_history(data, params):
    """Decode the captioned Model.mod text in older CST archives."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252")
    if "\0" in text:
        raise ValueError("Expected a text CST Model.mod")
    general, frequency, history = {}, {}, []
    for line in text.splitlines():
        if line.startswith("'@"):
            history.append(dict(caption=line[2:].strip(), type="vba", code=[]))
        elif history:
            if line.startswith("'[VERSION]") and line.endswith("[/VERSION]"):
                history[-1]["version"] = line[10:-10]
            else:
                history[-1]["code"].append(line)
        elif match := re.match(r"'#\s+\w+ Version:\s+Version\s+(\S+)", line, re.I):
            general["version"] = match[1]
        elif match := re.fullmatch(r"'#\s+(length|frequency|time)\s*=\s*(\S+)\s*", line, re.I):
            key = match[1].lower()
            if key == "frequency":
                frequency["unit"] = match[2]
            else:
                general[key] = match[2]
        elif match := re.fullmatch(r"'#\s+frequency range:\s*fmin\s*=\s*(.+?)\s+fmax\s*=\s*(.+)", line, re.I):
            for key, expr in zip(("minimum", "maximum"), match.groups()):
                frequency[key] = evaluate(expr, params)
                frequency[key + "_expr"] = expr.strip()
        elif line.strip() and not line.lstrip().startswith("'"):
            raise ValueError("CST Model.mod contains commands outside a named history step")
    if "length" not in general or "version" not in general:
        raise ValueError("Missing CST Model.mod version or length unit")
    general["frequency"] = frequency
    for entry in history:
        code = entry["code"]
        while code and not code[-1].strip():
            code.pop()
        if code and not code[0].strip():
            del code[0]
    return dict(general=general, history=history)


@dataclass(frozen=True)
class EmbeddedSTEP:
    """Location of one STEP record. Decode only when a STEP.Read uses it."""

    project: Path
    offset: int
    header: tuple

    def read(self):
        with self.project.open("rb") as stream:
            stream.seek(self.offset)
            return _record_data(stream, *self.header)


def read_history(path, *, picks=None, saved_bodies=None, step_files=None):
    """Read stored/deflated CST DE records, checking lengths and CRC."""
    records = {}
    legacy = {}
    with Path(path).open("rb") as stream:
        while (signature := stream.read(4)) == b"DE\x03\x04":
            header = stream.read(30)
            if len(header) != 30:
                raise ValueError("Truncated CST header")
            flags, method, _, _, crc, size, raw, n, extra = struct.unpack("<2xHH5IHH", header)
            name = stream.read(n)
            stream.seek(extra, 1)
            if flags & 9:
                raise ValueError("Unsupported CST record flags")
            if step_files is not None and name.startswith(b"Model/3D/") and name.lower().endswith((b".stp", b".step")):
                key = name[len(b"Model/3D/"):].lower()
                if key in step_files:
                    raise ValueError(f"Duplicate CST STEP record {name!r}")
                step_files[key] = EmbeddedSTEP(Path(path), stream.tell(), (name, method, crc, size, raw))
                stream.seek(size, 1)
                continue
            if name in (_LEGACY, _LEGACY_PARAMETERS):
                # Current archives often store both formats. Only decode
                # the text if the primary JSON history is absent.
                if name in legacy:
                    raise ValueError(f"Duplicate CST record {name!r}")
                legacy[name] = stream.tell(), (name, method, crc, size, raw)
                stream.seek(size, 1)
                continue
            extra_record = (name == _PICKS and picks is not None) or (
                name in (_FACETS, _INDEX) and saved_bodies is not None
            )
            if name not in (_PARAMETERS, _HISTORY) and (not extra_record or max(size, raw) > _LIMIT):
                stream.seek(size, 1)
                continue
            if name in records:
                raise ValueError(f"Duplicate CST record {name!r}")
            data = _record_data(stream, name, method, crc, size, raw)
            records[name] = data if extra_record else json.loads(data)
        if signature != b"DE\x01\x02":
            raise ValueError("Expected a CST archive with a complete record directory")
        if _HISTORY not in records and _LEGACY in legacy:
            for key in (_LEGACY, _LEGACY_PARAMETERS):
                if key in legacy and (key == _LEGACY or _PARAMETERS not in records):
                    offset, values = legacy[key]
                    stream.seek(offset)
                    records[key] = _record_data(stream, *values)
            if _LEGACY_PARAMETERS in records:
                if records[_LEGACY_PARAMETERS].strip():
                    raise ValueError("Legacy CST Model.par parameters require resaving the project with Parameters.json")
                records[_PARAMETERS] = {"parameters": []}
    if _PARAMETERS not in records or not (_HISTORY in records or _LEGACY in records):
        raise ValueError("Expected a CST archive with saved parameters and a model history")
    params = {}
    for row in records[_PARAMETERS]["parameters"] or ():
        key = row["name"].casefold()
        value = float(row["value"])
        if key in params or not math.isfinite(value):
            raise ValueError(f"Invalid CST parameter {key}")
        params[key] = value
    history = records[_HISTORY] if _HISTORY in records else _model_history(records[_LEGACY], params)
    if _PICKS in records:
        from .saved_picks import read_picks

        unit = history.get("general", {}).get("length", "")
        picks.update(read_picks(records[_PICKS], model_length=LENGTH_UNITS.get(unit.lower())))
    if _FACETS in records and _INDEX in records:
        from .saved_bodies import read_boxes

        saved_bodies.update(read_boxes(records[_FACETS], records[_INDEX]))
    return params, history


_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: math.pow,
    ast.Mod: math.fmod,
}


_COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.Gt: operator.gt,
    ast.LtE: operator.le,
    ast.GtE: operator.ge,
}
_FUNCTIONS = {
    "abs": abs, "sqr": math.sqrt, "sqrt": math.sqrt,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan, "atn": math.atan,
    "atan2": math.atan2, "exp": math.exp, "log": math.log, "log10": math.log10,
    "int": math.floor, "fix": math.trunc, "sgn": lambda x: (x > 0) - (x < 0),
    "min": min, "max": max, "iif": lambda test, yes, no: yes if test else no,
}


@lru_cache(maxsize=128)
def _parsed(expression):
    """Reuse the syntax tree across samples of a curve or surface law."""
    if len(expression) > 16384:
        raise ValueError("Oversized CST expression")
    source = expression.strip().casefold().replace("^", "**").replace("<>", "!=")
    source = re.sub(r"(?<![<>=!])=(?!=)", "==", source)
    source = re.sub(r"\bmod\b", "%", source)
    # CST permits lambda as a wavelength parameter. Give it a temporary
    # identifier only while Python parses the restricted arithmetic grammar.
    if re.search(r"\blambda\b", source):
        alias = "_lambda"
        while alias in source:
            alias += "_"
        tree = ast.parse(re.sub(r"\blambda\b", alias, source), mode="eval").body
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == alias:
                node.id = "lambda"
        return tree
    return ast.parse(source, mode="eval").body


def evaluate(expression, parameters):
    """Evaluate a restricted scalar CST expression. No Python or VBA is executed."""
    def number(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            key = node.func.id.casefold()
            if key in _FUNCTIONS:
                return _FUNCTIONS[key](*(number(a) for a in node.args))
            if key in ("xp", "yp", "zp") and len(node.args) == 1:
                return parameters[f"{key}({number(node.args[0]):g})"]
        if isinstance(node, ast.Name):
            key = node.id.casefold()
            if key in parameters:
                return parameters[key]
            return {"pi": math.pi, "true": 1, "false": 0}[key]
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                return not number(node.operand)
            if isinstance(node.op, (ast.USub, ast.UAdd)):
                return number(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return _BINARY[type(node.op)](number(node.left), number(node.right))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
            return _COMPARE[type(node.ops[0])](number(node.left), number(node.comparators[0]))
        if isinstance(node, ast.BoolOp):
            return (all if isinstance(node.op, ast.And) else any)(number(v) for v in node.values)
        raise ValueError(f"Unsupported CST expression {expression!r}")

    try:
        value = float(number(_parsed(expression)))
    except (SyntaxError, KeyError, ArithmeticError, TypeError, RecursionError) as exc:
        raise ValueError(f"Cannot resolve CST expression {expression!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite CST expression {expression!r}")
    return value
