"""Experimental CST 2025 single-run, complex 1D signal storage."""

import csv
import math
import sqlite3
import struct
from collections import defaultdict
from contextlib import closing
from pathlib import Path


def read_scattering(files):
    """Group one or more isolated-drive CSVs by destination and source channel."""
    series = defaultdict(list)
    omitted = 0
    for filename in files:
        with Path(filename).open(newline="", encoding="utf-8-sig") as fp:
            for row in csv.DictReader(fp):
                key = tuple(
                    int(row[field])
                    for field in (
                        "destination_port",
                        "destination_mode",
                        "source_port",
                        "source_mode",
                    )
                )
                if min(key) < 1:
                    raise ValueError("Port and mode numbers must start at one")
                if row["coefficient_valid"] != "1" or row["power_wave_valid"] != "1":
                    omitted += 1
                    continue
                values = (
                    float(row["frequency_hz"]) / 1e9,
                    float(row["S_real"]),
                    float(row["S_imag"]),
                )
                if not all(map(math.isfinite, values)) or values[0] <= 0:
                    raise ValueError("Invalid frequency or complex coefficient marked valid")
                series[key].append(values)
    if not series:
        raise ValueError("No valid power-wave S-parameters to export")
    for key, rows in series.items():
        rows.sort()
        if any(a[0] >= b[0] for a, b in zip(rows, rows[1:])):
            raise ValueError(f"Duplicate frequency for channel {key}")
    return series, omitted


def _text(value):
    data = value.encode("ascii")
    return struct.pack("<IQ", 5, len(data)) + data


def _metadata():
    # A generic complex curve. Do not imply 50 ohm renormalization.
    fields = {
        "Data/CoDom/LogFactor": struct.pack("<Id", 2, 20.0),
        "Data/CoDom/Unit": _text("&U:1^1"),
        "Data/Dom/Label": _text("Frequency"),
        "Data/Dom/Unit": _text("&UG:Hz^1"),
        "Data/Title": _text("gprMax modal S-parameters"),
    }
    return struct.pack("<Q", len(fields)) + b"".join(_text(k) + v for k, v in fields.items())


def _signal(rows):
    # Binary signal layout uses a contiguous GHz axis followed by (real, imag) pairs.
    x = b"".join(struct.pack("<d", f) for f, _, _ in rows)
    y = b"".join(struct.pack("<dd", re, im) for _, re, im in rows)
    return struct.pack("<3Q", len(rows), 8, 16) + x + y


def _initialize(db):
    db.executescript(
        """
        PRAGMA user_version=3;
        CREATE TABLE SigHeader (
            sig_id INTEGER PRIMARY KEY, name TEXT, choice INTEGER,
            domtype INTEGER, domdim INTEGER, codomtype INTEGER, codomdim INTEGER,
            table_id INTEGER);
        CREATE UNIQUE INDEX find_signal ON SigHeader(name,choice);
        CREATE TABLE DataTables (
            table_id INTEGER PRIMARY KEY, domtype INTEGER NOT NULL, domdim INTEGER NOT NULL,
            codomtype INTEGER NOT NULL, codomdim INTEGER NOT NULL,
            stability INTEGER DEFAULT 0, storage_type INTEGER DEFAULT 0);
        CREATE INDEX tables_name ON DataTables(domtype,domdim,codomtype,codomdim);
        CREATE INDEX tables_age ON DataTables(stability);
        CREATE TABLE SigMetaBlobData (sig_id INTEGER PRIMARY KEY, bData BLOB);
        CREATE TABLE MetaData (name TEXT, choice INTEGER, type INTEGER,
            d_text TEXT, d_int INTEGER, d_float1 FLOAT, d_float2 FLOAT);
        CREATE UNIQUE INDEX find_metadata ON MetaData(name,choice);
        CREATE TABLE SigData1 (sig_id INTEGER NOT NULL, bData BLOB);
        CREATE UNIQUE INDEX SigData1_sig_search ON SigData1(sig_id);
        INSERT INTO DataTables VALUES (1,2,1,4,1,1,1);
    """
    )


def write_curves(result, series, *, single_mode=False):
    entries = []
    with closing(sqlite3.connect(result / "Storage.sdb")) as db, db:
        _initialize(db)
        for i, (key, rows) in enumerate(sorted(series.items()), 1):
            out_port, out_mode, in_port, in_mode = key
            name = f"cS{out_port}({out_mode}){in_port}({in_mode}).sig"
            label = f"S{out_port}({out_mode}),{in_port}({in_mode})"
            if single_mode:
                label = f"S{out_port},{in_port}"
            db.execute("INSERT INTO SigHeader VALUES (?,?,0,2,1,4,1,1)", (i, name))
            db.execute("INSERT INTO SigMetaBlobData VALUES (?,?)", (i, _metadata()))
            db.execute("INSERT INTO SigData1 VALUES (?,?)", (i, _signal(rows)))
            entries.extend(
                [
                    "type=s:XYSIGNAL",
                    "subtype=s:complex",
                    "problemclass=s::8:1000",
                    "visibility=s:visible",
                    "creation=s:external",
                    "lifetime=s:rebuild",
                    "result=s:1",
                    rf"treepath=s:1D Results\S-Parameters\{label}",
                    f"files=s:{name}",
                    "",
                ]
            )
    return entries
