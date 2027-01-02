"""Reduce parameter-dependent CST history to modelling statements.

Only local data, expressions, conditionals and bounded integer loops are interpreted.
Model commands are yielded in order so point picks can supply later expressions.
"""

import re

from .history_values import _TOKENS, Variables, split_fields

_IF = re.compile(r"(if|elseif)\b\s*(.+?)\s*\bthen$", re.I)
_FOR = re.compile(r"for\s+(\w+)\s*=\s*(.*?)\s+to\s+(.*?)(?:\s+step\s+(.+))?$", re.I)
_EACH = re.compile(r"for\s+each\s+(\w+)\s+in\s+(.+)", re.I)
_LIMIT = 200000


def _instructions(line):
    """Expand a one-line If through the end of its logical line, including colons."""
    inline = False
    for part in split_fields(line, ":"):
        if re.match(r"rem\b", part, re.I):
            break
        if re.match(r"if\b", part, re.I) and not _IF.fullmatch(part):
            then = next((m for m in _TOKENS.finditer(part) if m[0].casefold() == "then"), None)
            if not then or inline:
                raise ValueError("Invalid or nested single-line CST If")
            yield part[: then.end()]
            part = part[then.end() :].strip()
            inline = True
        if inline:
            alternative = next((m for m in _TOKENS.finditer(part) if m[0].casefold() == "else"), None)
            if alternative:
                before = part[: alternative.start()].strip()
                if before:
                    yield before
                yield "Else"
                part = part[alternative.end() :].strip()
        if part:
            yield part
    if inline:
        yield "End If"


def _lines(source):
    continued = ""
    for raw in source:
        # A single quote inside a double-quoted name is literal.
        line = re.sub(r""""(?:[^"]|"")*"|'.*$""", lambda m: "" if m[0][0] == "'" else m[0], raw).strip()
        if not line or line.casefold().startswith("rem "):
            continue
        line = continued + line
        continued = ""
        if line.endswith(" _"):
            continued = line[:-1]
            continue
        for statement in _instructions(line):
            yield re.sub(r"^call\s+", "", statement, flags=re.I)
    if continued:
        raise ValueError("Incomplete CST line continuation")


def _iterations(scope, match):
    """Yield once per active iteration. The command budget applies to every Next."""
    name = match[1].casefold()
    if match.re is _EACH:
        yield from scope.each(name, match[2])
        return
    start, stop, step = (scope.number(v) for v in (match[2], match[3], match[4] or "1"))
    if not step or not all(v.is_integer() for v in (start, stop, step)):
        raise ValueError("Expected an integer CST For loop with nonzero step")
    scope.values[name] = int(start)
    scope.strings.pop(name, None)
    while (stop - scope.values[name]) * step >= 0:
        yield True
        scope.values[name] += int(step)


def statements(source, parameters, length, frequency):
    """Expand one history entry, bounding total work even for nested empty loops."""
    scope = Variables(parameters, _LIMIT)
    units = {
        "geometryunittosi": length,
        "geometrysitounit": 1 / length,
        "frequencyunittosi": frequency,
        "frequencysitounit": 1 / frequency,
    }

    lines = list(_lines(source))
    loops = []
    branches = []
    active = True
    i = count = 0
    while i < len(lines):
        count += 1
        if count > _LIMIT or len(loops) + len(branches) > 64:
            raise ValueError("CST history expansion limit exceeded")
        line = re.sub(
            r"\bUnits\.Get((?:Geometry|Frequency)(?:UnitToSI|SIToUnit))\b(?:\(\))?",
            lambda m: str(units[m[1].casefold()]),
            lines[i],
            flags=re.I,
        )
        i += 1
        lower = line.casefold()
        if match := _IF.fullmatch(line):
            if match[1].casefold() == "if":
                branches.append([active, False, False])
            elif not branches or branches[-1][2]:
                raise ValueError(f"Unmatched CST {line}")
            parent, taken, _ = branches[-1]
            active = parent and not taken and scope.condition(match[2])
            branches[-1][1] |= active
        elif lower == "else":
            if not branches or branches[-1][2]:
                raise ValueError("Unmatched CST Else")
            parent, taken, _ = branches[-1]
            active = parent and not taken
            branches[-1][2] = True
        elif lower in ("end if", "endif"):
            if not branches:
                raise ValueError("Unmatched CST End If")
            active = branches.pop()[0]
        elif match := _FOR.fullmatch(line) or _EACH.fullmatch(line):
            name = match[1].casefold()
            iterations = _iterations(scope, match)
            loops.append((name, active, i, iterations, len(branches)))
            active = active and next(iterations, False)
        elif lower == "next" or lower.startswith("next "):
            if not loops:
                raise ValueError("Unmatched CST Next")
            name, parent, pos, iterations, depth = loops[-1]
            if (lower[4:].strip() or name) != name or depth != len(branches):
                raise ValueError("Mismatched CST loop")
            if active and next(iterations, False):
                i = pos
                continue
            active = parent
            loops.pop()
        elif not active:
            continue
        elif (command := scope.statement(line)) is not None:
            yield command
    if branches or loops:
        raise ValueError("Unclosed conditional or loop in CST history")
