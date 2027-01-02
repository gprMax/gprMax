"""Build the slotted board or trimmed pad directly with the gprMax CAD API.

Run with slotted_board.step or trimmed_pad.step to check the independent
CST export. Constructing the bodies needs only gprMax with the cad extra.
"""

import argparse
from pathlib import Path

import numpy as np

import gprMax as g


def material_id(cst_name):
    """Use the solver's built-in PEC wall and retain the other reference names."""
    return "pec" if cst_name == "PEC" else cst_name


def board():
    """Use the materials and SI dimensions of the slotted board reference."""
    cad = g.CADGeometry
    core = cad.box((-0.012, -0.009, -0.0016), (0.012, 0.009, 0), material_id="B")
    bottom = core.face_at((0, 0, -0.0016))
    ground = bottom.extrude(0.0004, wcs=bottom.workplane(), material_id="pec")

    plane = cad.WCS(origin=(0, 0, -0.00015)).rotated("w", 12)
    outline = [(-0.009, -0.005), (0.008, -0.005), (0.009, 0), (0.008, 0.005), (-0.009, 0.005)]
    profile = cad.polygon(outline, wcs=plane, material_id="Cu")
    patch = profile.extrude(0.0006, wcs=plane)
    left = cad.box((-0.006, -0.001, -0.0005), (-0.002, 0.001, 0.0011), wcs=plane)
    right = left.mirrored((1, 0, 0), wcs=plane)
    patch = patch.subtract(left).subtract(right)

    # The via uses global axes. Keep it for the union with the shield.
    via = cad.cylinder((0, 0, -0.0018), (0, 0, 0.00095), 0.001, material_id="pec")
    return {"part:core": core.subtract(via), "part:patch": patch, "part:shield": ground.add(via)}


def trimmed_pad():
    """Draw the long circular arc through the left-hand point and close its chord."""
    cad = g.CADGeometry
    local = cad.WCS((0.002, -0.003, 0)).rotated("w", 30)
    y = np.sqrt(0.005**2 - 0.001**2)
    arc = cad.Sketch((0.001, y)).arc_to((-0.005, 0), (0.001, -y))
    blank = arc.close(wcs=local, material_id="A").extrude(0.0012, wcs=local)
    pin = cad.cylinder((-0.002, 0, -0.001), (-0.002, 0, 0.002), 0.001, wcs=local, material_id="pec")
    return {"part:pad": blank.subtract(pin), "part:pin": pin}


def check(step):
    """Check the final material and occupied region for each named solid."""
    from gprMax.toolboxes.cst import read_step

    reference = read_step(step, step.with_suffix(".materials.json"))
    rebuilt = trimmed_pad() if step.stem == "trimmed_pad" else board()
    if reference.keys() != rebuilt.keys():
        raise ValueError(f"The STEP names do not match the reference for {step.stem}")
    for name, shape in rebuilt.items():
        expected = reference[name].cad()
        common = shape.intersect(expected).volume
        mismatch = max(abs(expected.volume - shape.volume), expected.volume + shape.volume - 2 * common)
        relative = mismatch / max(expected.volume, shape.volume)
        if material_id(reference[name].material) != shape.material_id or relative > 1e-8:
            raise ValueError(f"Different material or occupied region for {name}")
        np.testing.assert_allclose(shape.bounds, expected.bounds, atol=1e-10, rtol=0)
        np.testing.assert_allclose(shape.area, expected.area, atol=0, rtol=1e-8)
        print(f"{name}  {shape.material_id}  {shape.volume * 1e9:.8f} mm³  relative difference {relative:.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=Path, nargs="+")
    for path in parser.parse_args().step:
        check(path)
