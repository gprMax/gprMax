"""Local values and expression substitution in the supported CST history subset."""

import math
import re

from .archive import evaluate

_PARAMETER = re.compile(
    r'(makesureparameterexists|storeparameter|storedoubleparameter)\s*(\()?\s*"([^"]+)"\s*,\s*(.+)', re.I
)
_RESTORE = re.compile(r'restore(?:double)?parameter\(\s*"(\w+)"\s*\)', re.I)
_TOKENS = re.compile(r'"(?:[^"]|"")*"|\b[a-zA-Z_]\w*\b')
_STRING = re.compile(r'"(?:[^"]|"")*"')
_CONVERT = re.compile(r"(cstr|str\$?|trim\$?)\s*\((.*)\)", re.I)
_TEXT_TEST = re.compile(r'("(?:[^"]|"")*"|\w+)\s*(=|<>)\s*("(?:[^"]|"")*"|\w+)')
_ASSIGN = re.compile(r"(?:(?:const|let)\s+)?(\w+)(?:\s+as\s+(double|integer|long|boolean|string))?\s*=\s*(.+)", re.I)
_DIM = re.compile(r"(dim|redim)(\s+preserve)?\s+(.+)", re.I)
_DECLARATION = re.compile(
    r"(\w+)(?:\s*\((.*)\))?(?:\s+as\s+(double|single|integer|long|boolean|string|variant))?", re.I
)
_SUBSCRIPT = re.compile(r'"(?:[^"]|"")*"|(?<![\w.])([a-zA-Z_]\w*)\s*\(')
_GROUP = re.compile(r'"(?:[^"]|"")*"|[()]')
_ELEMENT = re.compile(r"(?:let\s+)?(\w+)\s*\(", re.I)
_ARRAY = re.compile(r"(?:vba\.)?array\s*\((.*)\)", re.I)


def split_fields(line, separator=","):
    """Split only outside quoted text and parenthesised expressions."""
    depth = start = 0
    for token in re.finditer(r'"(?:[^"]|"")*"|["(),:&]', line):
        char = token[0]
        if char == '"':
            raise ValueError("Unclosed CST string literal")
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("Unmatched parenthesis in CST statement")
        elif not depth and char == separator:
            yield line[start : token.start()].strip()
            start = token.end()
    if depth:
        raise ValueError("Unclosed parenthesis in CST statement")
    if line:
        yield line[start:].strip()


def _quote(value):
    if len(value) > 16384:
        raise ValueError("Oversized CST string")
    return '"' + value.replace('"', '""') + '"'


def _close(text, start):
    """Find the closing parenthesis following a possibly nested list of indices."""
    depth = 1
    for token in _GROUP.finditer(text, start):
        if token[0] == "(":
            depth += 1
        elif token[0] == ")":
            depth -= 1
            if not depth:
                return token.start()
    raise ValueError("Unclosed CST subscript")


class _Array:
    """Sparse local VBA array with inclusive bounds, stored as data literals."""

    def __init__(self, name, bounds, kind):
        self.name = name
        self.bounds = bounds
        self.kind = kind
        self.items = {}

    def key(self, indices):
        if not self.bounds or len(indices) != len(self.bounds):
            raise ValueError(f"Invalid CST array rank for {self.name}")
        if any(i < lo or i > hi for i, (lo, hi) in zip(indices, self.bounds)):
            raise ValueError(f"CST array subscript out of bounds for {self.name}{indices}")
        return indices

    def get(self, indices):
        return self.items.get(self.key(indices), '""' if self.kind == "string" else "0")

    def bound(self, dimension, upper):
        if not 1 <= dimension <= len(self.bounds):
            raise ValueError(f"Invalid CST array dimension for {self.name}")
        return str(self.bounds[dimension - 1][int(upper)])

    def preserve(self, old):
        if not old.bounds:
            return
        if (
            self.kind != old.kind
            or self.bounds[:-1] != old.bounds[:-1]
            or not self.bounds
            or self.bounds[-1][0] != old.bounds[-1][0]
        ):
            raise ValueError("CST ReDim Preserve may only change the last upper bound")
        self.items = {k: v for k, v in old.items.items() if k[-1] <= self.bounds[-1][1]}


def arguments(text):
    """Remove one Call-style wrapper, preserving individually grouped arguments."""
    text = text.strip()
    if text.startswith("(") and text.endswith(")"):
        depth = 0
        for token in re.finditer(r'"(?:[^"]|"")*"|[()]', text):
            if token[0] == "(":
                depth += 1
            elif token[0] == ")":
                depth -= 1
                if depth == 0:
                    return text[1:-1] if token.end() == len(text) else text
    return text


class Variables:
    """Scalar and array locals belonging to one CST history entry."""

    def __init__(self, parameters, limit):
        self.parameters = parameters
        self.limit = limit
        self.values = {}
        self.strings = {}
        self.arrays = {}
        self.base = self.allocated = self.literal_size = 0

    def number(self, text, depth=0):
        text = self.dereference(text, depth)
        return evaluate(_RESTORE.sub(r"\1", text), {**self.parameters, **self.values})

    def integer(self, text, depth=0):
        value = self.number(text, depth)
        if not value.is_integer():
            raise ValueError(f"Expected an integer CST array subscript, got {value}")
        return int(value)

    def dereference(self, text, depth=0):
        """Resolve array reads at issue time, without altering quoted CST formulas."""
        if not self.arrays or "(" not in text:
            return text
        if depth > 16:
            raise ValueError("CST array nesting limit exceeded")
        start = pos = size = 0
        chunks = []
        while token := _SUBSCRIPT.search(text, pos):
            pos = token.end()
            if not token[1]:
                continue
            name = token[1].casefold()
            if name not in self.arrays and name not in ("lbound", "ubound"):
                continue
            end = _close(text, pos)
            args = list(split_fields(text[pos:end]))
            if name in ("lbound", "ubound"):
                if len(args) not in (1, 2) or args[0].casefold() not in self.arrays:
                    raise ValueError(f"Expected a declared CST array for {name}")
                dimension = self.integer(args[1], depth + 1) if len(args) > 1 else 1
                literal = self.arrays[args[0].casefold()].bound(dimension, name == "ubound")
            else:
                literal = self.arrays[name].get(tuple(self.integer(x, depth + 1) for x in args))
            size += len(literal)
            if size > 16384:
                raise ValueError("Oversized CST array expression")
            if literal.startswith("-") and text[end + 1 :].lstrip().startswith(("^", "**")):
                literal = f"({literal})"
            chunks.extend((text[start : token.start()], literal))
            start = pos = end + 1
        return "".join((*chunks, text[start:]))

    def declare(self, name, bounds, kind, preserve=False):
        if len(bounds) > 8 or any(hi < lo for lo, hi in bounds):
            raise ValueError(f"Invalid CST array bounds for {name}")
        self.allocated += math.prod(hi - lo + 1 for lo, hi in bounds)
        if self.allocated > self.limit:
            raise ValueError("CST array expansion limit exceeded")
        array = _Array(name, bounds, kind)
        if preserve and name in self.arrays:
            array.preserve(self.arrays[name])
        self.arrays[name] = array
        self.values.pop(name, None)
        self.strings.pop(name, None)
        return array

    def assign(self, array, indices, expr):
        key = array.key(indices)
        expr = self.dereference(expr.strip())
        if array.kind == "string" or (
            array.kind == "variant"
            and (expr.startswith('"') or expr.casefold() in self.strings or _CONVERT.fullmatch(expr) or "&" in expr)
        ):
            literal = _quote(self.string(expr))
        else:
            val = self.number(expr[1:-1] if _STRING.fullmatch(expr) else expr)
            if array.kind in ("integer", "long"):
                val = round(val)
            literal = str(int(val)) if float(val).is_integer() else str(val)
        self.literal_size += len(literal)
        if self.literal_size > 8 * 1024 * 1024:
            raise ValueError("CST array data limit exceeded")
        array.items[key] = literal

    def condition(self, text):
        text = self.dereference(text)
        match = _TEXT_TEST.fullmatch(text)
        if match and any(v.startswith('"') or v.casefold() in self.strings for v in (match[1], match[3])):
            return (self.string(match[1]) == self.string(match[3])) == (match[2] == "=")
        return bool(self.number(text))

    def local(self, match):
        # Freeze loop variables in unquoted geometry arguments as they are issued.
        key = match[0].casefold()
        if key in self.strings:
            return _quote(self.strings[key])
        if key in self.values:
            return str(int(self.values[key])) if float(self.values[key]).is_integer() else str(self.values[key])
        return match[0]

    def string(self, text, depth=0):
        if depth > 12:
            raise ValueError("CST string nesting limit exceeded")
        fields = []
        size = 0
        for item in split_fields(self.dereference(text), "&"):
            if _STRING.fullmatch(item):
                value = item[1:-1].replace('""', '"')
            elif item.casefold() in self.strings:
                value = self.strings[item.casefold()]
            elif match := _CONVERT.fullmatch(item):
                value = self.string(match[2], depth + 1)
                if match[1].lower().startswith("trim"):
                    value = value.strip()
                elif match[1].lower().startswith("str") and not value.startswith("-"):
                    value = " " + value
            else:
                value = format(self.number(item), ".15g")
            size += len(value)
            if size > 16384:
                raise ValueError("Oversized CST string")
            fields.append(value)
        return "".join(fields)

    def expand(self, line):
        match = re.fullmatch(r"([.\w]+)\s*(.*)", line)
        if not match:
            return line
        command, args = match.groups()
        expanded = []
        for arg in split_fields(arguments(args)):
            arg = self.dereference(arg)
            if _CONVERT.fullmatch(arg) or len(list(split_fields(arg, "&"))) > 1:
                expanded.append(_quote(self.string(arg)))
            elif _RESTORE.search(arg) and not _STRING.fullmatch(arg):
                expanded.append(format(self.number(arg), ".15g"))
            else:
                expanded.append(_TOKENS.sub(self.local, arg))
        return command + " " + ", ".join(expanded) if expanded else command

    def array_literal(self, name, text, items):
        entries = list(split_fields(items))
        lo = 0 if text.casefold().startswith("vba.") else self.base
        array = self.declare(name, ((lo, lo + len(entries) - 1),), "variant")
        for index, value in enumerate(entries, lo):
            self.assign(array, (index,), value)
        return array

    def each(self, name, text):
        """Enumerate local one-dimensional lists without evaluating object collections."""
        if data := _ARRAY.fullmatch(text):
            array = self.array_literal("", text, data[1])
            del self.arrays[""]
        else:
            array = self.arrays.get(text.casefold())
        if array is None or len(array.bounds) != 1:
            raise ValueError("CST For Each requires a one-dimensional local array")
        lo, hi = array.bounds[0]
        for i in range(lo, hi + 1):
            literal = array.get((i,))
            if _STRING.fullmatch(literal):
                self.strings[name] = literal[1:-1].replace('""', '"')
                self.values.pop(name, None)
            else:
                self.values[name] = float(literal)
                self.strings.pop(name, None)
            yield True

    def statement(self, line):
        """Return an expanded command, or consume a local declaration or assignment."""
        lower = line.casefold()
        if match := _PARAMETER.fullmatch(line):
            method, parens, key, expr = match.groups()
            key = key.casefold()
            if method.casefold() == "makesureparameterexists" and key in self.parameters:
                return
            if parens:
                if not expr.endswith(")"):
                    raise ValueError(f"Unclosed CST parameter definition {key}")
                expr = expr[:-1]
            self.parameters[key] = self.number(expr.strip().strip('"'))
        elif lower in ("option base 0", "option base 1"):
            self.base = int(lower[-1])
        elif declaration := _DIM.fullmatch(line):
            resize = declaration[1].casefold() == "redim"
            preserve = bool(declaration[2])
            if preserve and not resize:
                raise ValueError("Expected CST ReDim Preserve")
            for field in split_fields(declaration[3]):
                match = _DECLARATION.fullmatch(field)
                if not match or (resize and not match[2]):
                    raise ValueError(f"Unsupported CST declaration {field}")
                name = match[1].casefold()
                kind = (
                    match[3] or (self.arrays[name].kind if resize and name in self.arrays else "variant")
                ).casefold()
                if match[2] is not None:
                    bounds = []
                    for dim in split_fields(match[2].strip()):
                        pair = re.split(r"\s+to\s+", dim, maxsplit=1, flags=re.I)
                        bounds.append((self.integer(pair[0]) if len(pair) == 2 else self.base, self.integer(pair[-1])))
                    self.declare(name, tuple(bounds), kind, preserve)
                elif kind == "string":
                    self.strings[name] = ""
                else:
                    self.values[name] = 0
        elif (match := _ELEMENT.match(line)) and match[1].casefold() in self.arrays:
            array = self.arrays[match[1].casefold()]
            end = _close(line, match.end())
            indices = tuple(self.integer(x) for x in split_fields(line[match.end() : end]))
            rhs = line[end + 1 :].lstrip()
            if not rhs.startswith("="):
                raise ValueError(f"Expected an assignment to CST array {array.name}")
            self.assign(array, indices, rhs[1:])
        elif match := _ASSIGN.fullmatch(line):
            name, expr = match[1].casefold(), match[3]
            if split := re.fullmatch(r"split\s*\((.*)\)", expr, re.I):
                fields = list(split_fields(split[1]))
                if len(fields) not in (1, 2):
                    raise ValueError("Expected CST Split(text[, delimiter])")
                text = self.string(fields[0])
                delimiter = self.string(fields[1]) if len(fields) == 2 else " "
                # VBA Split is zero-based even with Option Base 1.
                parts = text.split(delimiter) if delimiter else [text]
                if not text:
                    raise ValueError("Unsupported empty CST Split array")
                array = self.declare(name, ((0, len(parts) - 1),), "string")
                for i, part in enumerate(parts):
                    self.assign(array, (i,), _quote(part))
                return
            if data := _ARRAY.fullmatch(expr):
                self.array_literal(name, expr, data[1])
                return
            if name in self.arrays:
                raise ValueError(f"Expected a subscript for CST array {name}")
            expr = self.dereference(expr)
            if (
                name in self.strings
                or (match[2] or "").lower() == "string"
                or expr.startswith('"')
                or _CONVERT.fullmatch(expr)
            ):
                self.strings[name] = self.string(expr)
                self.values.pop(name, None)
            else:
                self.values[name] = self.number(expr)
        else:
            if (
                self.arrays
                or self.values
                or self.strings
                or "&" in line
                or _CONVERT.search(line)
                or _RESTORE.search(line)
            ):
                line = self.expand(line)
            return line
