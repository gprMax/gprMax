"""Read saved parameters and model history without expanding files or executing VBA."""

import ast
import json
import math
import operator
import struct
import zlib
from pathlib import Path

_PARAMETERS = b"Model/Parameters.json"
_HISTORY = b"Model/3D/ModelHistory.json"
_LIMIT = 32 * 1024**2


def read_history(path):
    """Read ordinary stored/deflated CST 2024/2025 DE records, checking lengths and CRC."""
    records = {}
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
            if name not in (_PARAMETERS, _HISTORY):
                stream.seek(size, 1)
                continue
            if name in records or max(size, raw) > _LIMIT or method not in (0, 8):
                raise ValueError(f"Duplicate, oversized or unsupported CST record {name!r}")
            data = stream.read(size)
            if method == 8:
                decoder = zlib.decompressobj(-15)
                data = decoder.decompress(data, raw + 1)
                if not decoder.eof or decoder.unused_data:
                    raise ValueError("Inconsistent compressed data")
            if len(data) != raw or zlib.crc32(data) != crc:
                raise ValueError(f"CST record integrity check failed for {name!r}")
            records[name] = json.loads(data)
    if signature != b"DE\x01\x02" or not {_PARAMETERS, _HISTORY} <= records.keys():
        raise ValueError("Expected a CST archive with Parameters.json and ModelHistory.json")
    params = {}
    for row in records[_PARAMETERS]["parameters"] or ():
        key = row["name"].casefold()
        value = float(row["value"])
        if key in params or not math.isfinite(value):
            raise ValueError(f"Invalid CST parameter {key}")
        params[key] = value
    return params, records[_HISTORY]


_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: math.pow,
}


def evaluate(expression, parameters):
    """Evaluate scalar arithmetic in the saved project units. Names use CST's saved values."""

    def number(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id.lower() == "sqr"
            and len(node.args) == 1
            and not node.keywords
        ):
            return math.sqrt(number(node.args[0]))
        if isinstance(node, ast.Name):
            key = node.id.casefold()
            if key == "pi" and key not in parameters:
                return math.pi
            return parameters[key]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return number(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return _BINARY[type(node.op)](number(node.left), number(node.right))
        raise ValueError(f"Unsupported CST expression {expression!r}")

    try:
        value = number(ast.parse(expression.strip().replace("^", "**"), mode="eval").body)
    except (SyntaxError, KeyError, ArithmeticError, RecursionError) as exc:
        raise ValueError(f"Cannot resolve CST expression {expression!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite CST expression {expression!r}")
    return value
