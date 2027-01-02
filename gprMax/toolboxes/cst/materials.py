"""Translate the high-frequency material definitions in CST model history."""

import re

import numpy as np
from scipy.constants import epsilon_0, mu_0

import gprMax as g
from gprMax.materials import validate_drude_pole, validate_lorentz_pole

from .archive import evaluate
from .material_fit import fit_samples


def record(block, key, args):
    """Preserve ordered pole/table entries and separate HF and static definitions."""
    if key in ("frqtype", "setmaterialunit", "materialunit") and not args:
        raise ValueError(f"Missing CST material argument for {key}")
    if key == "reset":
        block.clear()
    elif key in ("name", "folder", "changecolour"):
        block[key] = args[0] if args else ""
    elif key == "frqtype":
        block["section"] = args[0].lower()
    else:
        props = block.setdefault(block.get("section", "all"), {})
        if key == "setmaterialunit":
            props["frequencyunit"] = args[0]
        elif key == "materialunit":
            if args[0].lower() == "frequency":
                if len(args) != 2:
                    raise ValueError("Expected a material frequency unit")
                props["frequencyunit"] = args[1]
        elif key.startswith(
            ("adddisp", "addgeneraldispersion", "addtabulatedsurfaceimpedance")
        ):
            props.setdefault(key, []).append(args)
        elif key == "ohmicsheetimpedance":
            props[key] = args
        else:
            props[key] = args[0] if args else ""


def _flag(props, name, default=False):
    if name not in props:
        return default
    value = props[name].lower()
    if value not in ("true", "false", "1", "0"):
        raise ValueError(f"Expected a boolean for {name}")
    return value in ("true", "1")


def _series(props, quantity, axis, number, unit, band):
    """Read measured data as real part and positive loss for the e^(+jwt) convention."""
    xyz = "xyz" if axis else ""
    names = [
        "add" + stem + xyz + quantity
        for stem in ("dispersionfittingvalue", "generaldispersionvalue")
    ]
    fmt = props.get("dispersivefittingformat" + quantity, "Real_Imag").lower()
    if fmt not in ("real_imag", "real_tand"):
        raise ValueError(f"Unsupported CST table format {fmt}")
    in_band = _flag(props, "useonlydatainsimfreqrangenthmodel" + quantity)
    samples = []
    for key in names:
        for row in props.get(key, ()):
            if len(row) not in ((7, 8) if axis else (3, 4)):
                raise ValueError(f"Invalid {key} row")
            i = 1 + 2 * ("xyz".index(axis) if axis else 0)
            real, loss = map(number, row[i : i + 2])
            if fmt == "real_tand":
                loss *= real
            weight = number(row[-1]) if len(row) in (4, 8) else 1.0
            freq = unit * number(row[0])
            if weight < 0 or freq <= 0 or loss < 0:
                raise ValueError(
                    "Expected positive frequency and nonnegative weight and loss"
                )
            if weight and (not in_band or band[0] <= freq <= band[1]):
                samples.append((freq, complex(real, -loss), weight))
    if not samples:
        raise ValueError(f"Missing {quantity} samples for CST material fitting")
    samples.sort(key=lambda v: v[0])
    freq, target, weight = zip(*samples)
    if freq[0] > band[0] or freq[-1] < band[1]:
        raise ValueError(f"Tabulated {quantity} data must cover the project band")
    return fit_samples(freq, target, weight, magnetic=quantity == "mu")


def _poles(props, axis, get, number, model, band):
    """Convert SI coefficients to the native DGTD pole conventions."""
    high = get("epsinfinity", default=1)
    if high < 1:
        raise ValueError("DGTD requires EpsInfinity >= 1")

    def coeff(i):
        return get(f"dispcoeff{i}eps")

    if model in ("debye1st", "debye2nd"):
        count = 1 if model == "debye1st" else 2
        strengths = [coeff(i + 1) - high for i in range(count)]
        times = [coeff(count + i + 1) for i in range(count)]
        if min(strengths) <= 0 or min(times) <= 0:
            raise ValueError(
                "Debye poles require positive strengths and relaxation times"
            )
        poles = dict(model="debye", er_delta=strengths, tau=times, poles=count)
    elif model == "lorentz":
        strength = coeff(1) - high
        frequency, damping = coeff(2) / (2 * np.pi), coeff(3) / 2
        if strength <= 0:
            raise ValueError("Lorentz static permittivity must exceed EpsInfinity")
        validate_lorentz_pole(frequency, damping, None)
        poles = dict(
            model="lorentz",
            er_delta=[strength],
            omega=[frequency],
            delta=[damping],
            poles=1,
        )
    elif model == "drude":
        plasma, collision = coeff(1) / (2 * np.pi), coeff(2)
        validate_drude_pole(plasma, collision, None)
        poles = dict(model="drude", omega=[plasma], alpha=[collision], poles=1)
    elif model in ("general", "general1st", "general2nd"):
        first = [
            tuple(map(number, row))
            for row in props.get("adddispepspole1storder" + axis, ())
        ]
        second = [
            tuple(map(number, row))
            for row in props.get("adddispepspole2ndorder" + axis, ())
        ]
        if model == "general1st":
            first.append((coeff(1), coeff(2)))
        if model == "general2nd":
            second.append(tuple(coeff(i) for i in range(1, 5)))
        if not first and not second:
            if axis and any(
                key.startswith("adddispepspole") and key[-1] in "xyz" for key in props
            ):
                return dict(er=high)
            raise ValueError("Missing CST general dispersion poles")
        if any(len(row) != 2 for row in first) or any(len(row) != 4 for row in second):
            raise ValueError("Invalid argument count for CST general dispersion pole")
        if any(a < 0 or b <= 0 for a, b in first) or any(
            a < 0 or d < 0 for a, d, _, _ in second
        ):
            raise ValueError("Invalid CST general dispersion pole")
        # A first-order term b/s represents a DC conductivity.
        sigma = epsilon_0 * sum(b for a, b in first if a == 0)
        first = [(a, b) for a, b in first if a]
        if not first and not second:
            return dict(er=high, se=sigma)
        if not second:
            poles = dict(
                model="debye",
                poles=len(first),
                tau=[1 / a for a, _ in first],
                er_delta=[b / a for a, b in first],
            )
        elif not first and all(a > 0 and b > 0 and u == 0 for a, _, b, u in second):
            poles = dict(
                model="lorentz", poles=len(second), omega=[], delta=[], er_delta=[]
            )
            for a, d, b, _ in second:
                frequency = float(np.sqrt(a) / (2 * np.pi))
                validate_lorentz_pole(frequency, d / 2, None)
                poles["omega"].append(frequency)
                poles["delta"].append(d / 2)
                poles["er_delta"].append(b / a)
        elif not first and all(a == 0 and b > 0 and u == 0 for a, _, b, u in second):
            poles = dict(model="drude", poles=len(second), omega=[], alpha=[])
            for _, d, b, _ in second:
                frequency = float(np.sqrt(b) / (2 * np.pi))
                validate_drude_pole(frequency, d, None)
                poles["omega"].append(frequency)
                poles["alpha"].append(d)
        else:
            # Native DGTD admits one family per axis. Check a mixed rational
            # response over the band before replacing it by a single family.
            f = np.geomspace(*band, 161)
            s = 2j * np.pi * f
            target = high + sum(b / (a + s) for a, b in first)
            target += sum((b + s * u) / (a + s * d + s**2) for a, d, b, u in second)
            result = fit_samples(f, target, np.ones_like(f), source="General")
            result["se"] += sigma
            return result
        return dict(er=high, dispersion=poles, se=sigma)
    else:
        raise ValueError(f"Unsupported CST electric dispersion {model!r}")
    return dict(er=high, dispersion=poles)


def _bulk(props, axis, number, unit, band):
    def get(*names, default=None):
        for suffix in (axis, "") if axis else ("",):
            for name in names:
                if name + suffix in props:
                    return number(props[name + suffix])
        if default is None:
            raise ValueError(f"Missing {names[0]}{axis}")
        return default

    result = {}
    for magnetic in (False, True):
        quantity, base, sigma, tangent, const = (
            ("mu", "mr", "sm", "tandm", mu_0)
            if magnetic
            else ("eps", "er", "se", "tand", epsilon_0)
        )
        suffix = "m" if magnetic else ""
        model = props.get(
            "dispmodel" + quantity,
            props.get("dispmodelmue", "none") if magnetic else "none",
        ).lower()
        table = _flag(props, "usegeneraldispersion" + quantity)
        if magnetic:
            table |= _flag(props, "usegeneraldispersionmue")
        if table:
            result.update(_series(props, quantity, axis, number, unit, band))
            continue
        given = tangent + "given"
        if given in props:
            use_tangent = _flag(props, given)
            loss = get(tangent, default=0.0) if use_tangent else 0.0
        else:
            loss = get(tangent, default=0.0)
            use_tangent = loss != 0
        conductivity = (
            0.0 if use_tangent else get("sigma" + suffix, "kappa" + suffix, default=0.0)
        )
        if conductivity < 0:
            raise ValueError("Negative conductivity")
        if model != "none":
            if magnetic:
                raise ValueError("DGTD has no magnetic pole dynamics")
            if loss:
                raise ValueError(
                    "A loss tangent combined with electric poles requires sampled data"
                )
            result.update(_poles(props, axis, get, number, model, band))
            result[sigma] = result.get(sigma, 0.0) + conductivity
            continue
        value = (
            get("mu", "mue", default=1.0) if magnetic else get("epsilon", default=1.0)
        )
        if value < 1:
            raise ValueError(
                "DGTD requires relative permittivity and permeability >= 1"
            )
        if loss:
            if loss < 0:
                raise ValueError("Negative loss tangent")
            strategy = props.get(tangent + "model", "ConstSigma").lower()
            if strategy in ("constkappa", "constsigma"):
                ref = unit * get(tangent + "freq")
                if ref <= 0:
                    raise ValueError(
                        "A loss tangent needs a positive reference frequency"
                    )
                result[base] = value
                result[sigma] = 2 * np.pi * const * value * ref * loss
            elif strategy == "consttand":
                if (
                    props.get("setconsttandstrategy" + quantity, "").lower()
                    == "djordjevicsarkar"
                ):
                    raise ValueError(
                        "Supply sampled data for a Djordjevic-Sarkar material"
                    )
                f = np.geomspace(*band, 81)
                target = np.full_like(f, value * (1 - 1j * loss), dtype=complex)
                result.update(
                    fit_samples(
                        f,
                        target,
                        np.ones_like(f),
                        magnetic=magnetic,
                        source="ConstTanD",
                    )
                )
            else:
                raise ValueError(f"Unsupported CST loss tangent model {strategy!r}")
        else:
            result[base] = value
            result[sigma] = conductivity
    return result


def _surface(props, number, unit, band):
    """Recover either a constant wall resistance or the skin-effect law."""
    if props.get("settabulatedsurfaceimpedancemodel", "").lower() != "opaque":
        raise ValueError("Only opaque surface impedance tables can be imported")
    rows = []
    for key in (
        "addtabulatedsurfaceimpedancefittingvalue",
        "addtabulatedsurfaceimpedancevalue",
    ):
        for row in props.get(key, ()):
            freq, r, x, *weight = map(number, row)
            if freq <= 0 or r <= 0 or len(weight) > 1 or (weight and weight[0] < 0):
                raise ValueError("Invalid opaque surface impedance table")
            if not weight or weight[0]:
                rows.append((freq * unit, r, x))
    if len(rows) < 2:
        raise ValueError("Missing opaque surface impedance samples")
    f, r, x = np.asarray(sorted(rows)).T
    if np.any(np.diff(f) <= 0) or f[0] > band[0] or f[-1] < band[1]:
        raise ValueError(
            "Surface data must cover the project band with distinct frequencies"
        )
    if np.all(x == 0) and np.allclose(r, r[0], atol=0, rtol=1e-10):
        return dict(resistance=float(r[0]))
    # Z = (1+j)*sqrt(pi*mu0*f/sigma). Both components must agree.
    coeff = np.mean((r + x) / (2 * np.sqrt(f)))
    if coeff <= 0 or max(abs((1 + 1j) * coeff * np.sqrt(f) / (r + 1j * x) - 1)) > 1e-6:
        raise ValueError(
            "Expected constant resistance or a good-conductor surface impedance table"
        )
    return dict(conductivity=float(np.pi * mu_0 / coeff**2))


def resolve(block, project, units):
    """Select high-frequency properties after the final solver band is known."""
    props = {**block.get("all", {}), **block.get("hf", {})}

    def number(expr):
        # Some material library exports use quoted decimal commas.
        if re.fullmatch(r"[+-]?\d+,\d+(?:[eE][+-]?\d+)?", expr.strip()):
            expr = expr.replace(",", ".")
        return evaluate(expr, project.parameters)

    for flag in (
        "useroughness",
        "usecoating",
        "setelparametricconductivity",
        "setmagparametricconductivity",
    ):
        if _flag(props, flag):
            raise ValueError(f"Unsupported CST option {flag}")
    if any(
        k.startswith(
            ("spacemapbasedoperator", "addcoatedmaterial", "addtabulatedcompact")
        )
        for k in props
    ):
        raise ValueError(
            "Spatially varying, coated and compact materials are unsupported"
        )
    unit = project.frequency_scale
    if "frequencyunit" in props:
        unit = units.get(props["frequencyunit"].lower())
        if unit is None:
            raise ValueError("Unsupported material frequency unit")
    kind = props.get("type", "").lower()
    if "settabulatedsurfaceimpedancemodel" in props:
        return _surface(props, number, unit, project.band)
    if kind in ("pec", "pmc"):
        return dict(boundary=kind)
    if kind == "lossy metal":
        sigma = number(props.get("sigma", props.get("kappa", "0")))
        mr = number(props.get("mu", props.get("mue", "1")))
        if sigma <= 0 or mr <= 0:
            raise ValueError(
                "Expected positive conductivity and permeability for a lossy metal"
            )
        if any(
            props.get("dispmodel" + q, "none").lower() != "none"
            or _flag(props, "usegeneraldispersion" + q)
            for q in ("eps", "mu", "mue")
        ) or any(
            _flag(props, k + "given", True) and number(props.get(k, "0"))
            for k in ("tand", "tandm")
        ):
            raise ValueError("Dispersive and loss tangent metals are unsupported")
        if number(props.get("lossymetalsiroughness", "0")) or number(
            props.get("sigmam", props.get("kappam", "0"))
        ):
            raise ValueError("Unsupported metal roughness or magnetic loss")
        # DGTD fits Zs=(1+j)*sqrt(pi*f*mu0/sigma_eff).
        return dict(conductivity=sigma / mr)
    if kind == "ohmic sheet":
        resistance, reactance = map(number, props["ohmicsheetimpedance"])
        if reactance or resistance <= 0:
            raise ValueError("DGTD requires positive purely resistive opaque walls")
        return dict(resistance=resistance)
    if kind not in ("normal", "anisotropic"):
        raise ValueError(f"Unsupported CST material type {kind!r}")
    if kind == "anisotropic":
        reference = props.get("referencecoordsystem", "global").lower()
        representation = props.get("coordsystemtype", "cartesian").lower()
        if reference not in ("global", "solid") or representation not in ("cartesian", "cylindrical", "spherical"):
            raise ValueError("Unknown CST anisotropic material coordinates")
        local = reference != "global" or representation != "cartesian"
        if local and project.solver != "HF Frequency Domain":
            raise ValueError("Local material coordinates require a known CST HF frequency-domain solver")
        axes = []
        for axis in "xyz":
            try:
                axes.append(_bulk(props, axis, number, unit, project.band))
            except ValueError as exc:
                raise ValueError(f"{axis} axis: {exc}") from exc
        params = dict(axes=axes)
        if local:
            # CST 2024.5 uses the local representation for low-frequency
            # tetrahedra. HF scattering follows the global diagonal even
            # when the selected solid frame exchanges the first two axes.
            params["coordinates"] = dict(reference=reference, representation=representation, applied="global Cartesian")
    else:
        params = _bulk(props, "", number, unit, project.band)
    density = number(props.get("rho", "0"))
    if density < 0:
        raise ValueError("Invalid material density")
    if density:
        params["density"] = density
    return params


def material_assignments(project):
    """Use the same material IDs for meshing and the returned CST mesh groups."""
    assignments = {}
    reserved = set(project.materials) | {"pec", "pmc", "free_space"}

    def unique(name):
        # CST folders use '/', and '+' has a special meaning to gprMax.
        key = name.replace("/", "_").replace("+", "_")
        while key in reserved:
            key += "_"
        reserved.add(key)
        return key

    for name, params in project.materials.items():
        if "boundary" in params:
            assignments[name] = dict(material_id=params["boundary"])
        elif "axes" in params:
            assignments[name] = dict(material_ids=[unique(f"{name}_{axis}") for axis in "xyz"])
        else:
            key = unique(name) if "/" in name or "+" in name or name in ("pec", "pmc", "free_space") else name
            assignments[name] = dict(material_id=key)
    return assignments


def add_materials(domain, project, *, wall_band=None):
    """Build each law once and return the keyword arguments for every solid."""
    assignments = material_assignments(project)

    def bulk(name, params):
        domain.add(
            g.Material(id=name, **{k: params[k] for k in ("er", "mr", "se", "sm")})
        )
        if "dispersion" in params:
            data = dict(params["dispersion"])
            command = {
                "debye": g.AddDebyeDispersion,
                "lorentz": g.AddLorentzDispersion,
                "drude": g.AddDrudeDispersion,
            }[data.pop("model")]
            domain.add(command(material_ids=[name], **data))

    for name, params in project.materials.items():
        if "axes" in params:
            for key, component in zip(assignments[name]["material_ids"], params["axes"]):
                bulk(key, component)
        elif "boundary" not in params:
            key = assignments[name]["material_id"]
            if "conductivity" in params:
                domain.add(
                    g.SurfaceImpedance(
                        id=key, **params, fit_frequency_range=wall_band or project.band
                    )
                )
            elif "resistance" in params:
                domain.add(g.SurfaceImpedance(id=key, **params))
            else:
                bulk(key, params)
        if "density" in params:
            assignment = assignments[name]
            names = (
                assignment["material_ids"]
                if "material_ids" in assignment
                else [assignment["material_id"]]
            )
            domain.add(g.MaterialDensity(density=params["density"], material_ids=names))
    return assignments
