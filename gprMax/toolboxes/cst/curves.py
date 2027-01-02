"""Experimental CST 2024/2025 single-run, complex 1D signal storage."""

import csv
import math
import sqlite3
import struct
from collections import defaultdict
from contextlib import closing
from pathlib import Path


def read_scattering(files, *, active=False):
    """Keep valid amplitudes and identify traces without power-wave normalization."""
    series = defaultdict(list)
    modal = set()
    omitted = 0
    for filename in files:
        with Path(filename).open(newline="", encoding="utf-8-sig") as fp:
            for row in csv.DictReader(fp):
                if active:
                    key = int(row["port"]), int(row["mode"])
                else:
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
                if row["coefficient_valid"] != "1":
                    omitted += 1
                    continue
                if row["power_wave_valid"] != "1":
                    # Keep the entire trace in one basis across the sweep.
                    modal.add(key)
                values = (
                    float(row["frequency_hz"]) / 1e9,
                    float(row["active_S_real" if active else "S_real"]),
                    float(row["active_S_imag" if active else "S_imag"]),
                )
                if not all(map(math.isfinite, values)) or values[0] <= 0:
                    raise ValueError("Invalid frequency or complex coefficient marked valid")
                series[key].append(values)
    if not series and not omitted:
        raise ValueError("No scattering samples in the supplied files")
    for key, rows in series.items():
        rows.sort()
        if any(a[0] >= b[0] for a, b in zip(rows, rows[1:])):
            raise ValueError(f"Duplicate frequency for channel {key}")
    return series, omitted, modal


def _text(value):
    data = value.encode("ascii")
    return struct.pack("<IQ", 5, len(data)) + data


def _metadata(title, unit="1", *, efficiency=False):
    power = unit in ("W", "m^2") or efficiency
    fields = {
        "Data/CoDom/LogFactor": struct.pack("<Id", 2, 10.0 if power else 20.0),
        "Data/CoDom/Unit": _text("&U:" + unit + ("" if "^" in unit else "^1")),
        "Data/Dom/Label": _text("Frequency"),
        "Data/Dom/Unit": _text("&UG:Hz^1"),
        "Data/Title": _text(title),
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


def write_curves(
    result, series, *, single_mode=False, active=False, area=False, impedance=False, modal=()
):
    """Publish network columns, active reflections or scattering cross sections."""
    entries = []
    with closing(sqlite3.connect(result / "Storage.sdb")) as db, db:
        _initialize(db)
        for i, (key, rows) in enumerate(sorted(series.items()), 1):
            if impedance:
                name, folder, label = f"zin_{i}.sig", "Input Impedance", f"Zin{key}"
            elif area:
                name, folder, label = f"rcs_{i}.sig", "Radar Cross Section", key
            elif key in modal:
                name = f"modal_{i}.sig"
                folder = "DGTD Modal Coefficients"
                if active:
                    port, mode = key
                    label = f"Active b{port}({mode}) over a{port}({mode})"
                else:
                    out_port, out_mode, in_port, in_mode = key
                    label = f"b{out_port}({out_mode}) over a{in_port}({in_mode})"
            elif active:
                port, mode = key
                name = f"activeS{port}({mode}).sig"
                folder, label = "Active S-Parameters", f"Active S{port}({mode})"
            else:
                out_port, out_mode, in_port, in_mode = key
                name = f"cS{out_port}({out_mode}){in_port}({in_mode}).sig"
                folder = "S-Parameters"
                label = f"S{out_port}({out_mode}),{in_port}({in_mode})"
                if single_mode:
                    label = f"S{out_port},{in_port}"
            metadata = _metadata(label, "Ohm" if impedance else "m^2" if area else "1")
            entries.extend(_insert(db, i, name, folder, label, rows, metadata))
    return entries


def _insert(db, i, name, folder, label, rows, metadata):
    db.execute("INSERT INTO SigHeader VALUES (?,?,0,2,1,4,1,1)", (i, name))
    db.execute("INSERT INTO SigMetaBlobData VALUES (?,?)", (i, metadata))
    db.execute("INSERT INTO SigData1 VALUES (?,?)", (i, _signal(rows)))
    return [
        "type=s:XYSIGNAL",
        "subtype=s:complex",
        "problemclass=s::8:1000",
        "visibility=s:visible",
        "creation=s:external",
        "lifetime=s:rebuild",
        "result=s:1",
        rf"treepath=s:1D Results\{folder}\{label}",
        f"files=s:{name}",
        "",
    ]


def write_signals(result, signals):
    """Append diagnostics to the same database as the S-parameters and power curves."""
    if not signals:
        return []
    path = result / "Storage.sdb"
    create = not path.exists()
    blocks = []
    with closing(sqlite3.connect(path)) as db, db:
        if create:
            _initialize(db)
        i = db.execute("SELECT COALESCE(MAX(sig_id), 0) FROM SigHeader").fetchone()[0]
        for folder, label, freq, values, unit in signals:
            rows = [
                (f, v.real, v.imag)
                for f, v in zip(freq, values, strict=True)
                if math.isfinite(v.real) and math.isfinite(v.imag)
            ]
            if not rows:
                continue
            i += 1
            metadata = _metadata(label, unit, efficiency=folder == "Efficiencies")
            blocks.append(_insert(db, i, f"dgtd_{i}.sig", folder, label, rows, metadata))
    return blocks


def write_powers(result, excitation, frequencies, powers):
    """FarfieldPlot looks up these signal names for the selected .ffm excitation."""
    path = result / "Storage.sdb"
    create = not path.exists()
    entries = []
    with closing(sqlite3.connect(path)) as db, db:
        if create:
            _initialize(db)
        i = db.execute("SELECT COALESCE(MAX(sig_id), 0) FROM SigHeader").fetchone()[0]
        for kind, values in powers.items():
            i += 1
            name = f"{kind}Power_{excitation}.sig"
            folder = rf"Power\Excitation [{excitation}]"
            label = f"Power {kind}"
            rows = [(hz / 1e9, value, 0.0) for hz, value in zip(frequencies, values)]
            entries.extend(_insert(db, i, name, folder, label, rows, _metadata(label, "W")))
    return entries


def read_rcs(radiation):
    """Keep absolute cross sections separate from the normalised antenna viewer."""
    import numpy as np

    pattern = radiation["far_field/pattern"]
    valid = pattern["rcs_valid"][:].astype(bool)
    if not valid.any():
        raise ValueError("No valid incident spectrum for RCS")
    frequencies = radiation["frequencies"][:][valid] / 1e9
    angles = list(zip(pattern["theta"][:], pattern["phi"][:]))
    curves = {}
    for label, dataset in (
        ("Total", "fields/rcs"),
        ("Co", "rcs_co"),
        ("Cross", "rcs_cross"),
    ):
        values = pattern[dataset][:][valid]
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError("Invalid RCS at a frequency marked valid")
        for i, (theta, phi) in enumerate(angles):
            key = f"{label} theta={theta:g} phi={phi:g} (m^2)"
            curves[key] = [(hz, value, 0.0) for hz, value in zip(frequencies, values[:, i])]
    return curves
