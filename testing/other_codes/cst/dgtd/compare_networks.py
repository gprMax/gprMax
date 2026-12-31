"""Compare two closed CST projects with CST's Python reader, without interpolation."""

import argparse
import csv
import math
from pathlib import Path


def read_network(path):
    import cst.results

    results = cst.results.ProjectFile(str(path.resolve())).get_3d()
    prefix = "1D Results\\S-Parameters\\"
    samples = {}
    for key in results.get_tree_items():
        if not key.startswith(prefix):
            continue
        label = key[len(prefix) :]
        for frequency, value, *_ in results.get_result_item(key).get_data():
            # Both projects must use the same native frequency units.
            sample = label, float(f"{frequency:.12g}")
            if sample in samples:
                raise ValueError(f"Duplicate sample {sample} in {path}")
            if not math.isfinite(abs(value)) or not math.isfinite(frequency):
                raise ValueError(f"Invalid sample {sample} in {path}")
            samples[sample] = complex(value)
    if not samples:
        raise ValueError(f"No complex network curves in {path}")
    return samples


def compare(reference, candidate, output):
    """Record all common frequencies and identify missing curves or bins."""
    common = sorted(reference.keys() & candidate.keys())
    if not common:
        raise ValueError("No shared S-parameter labels and frequencies")
    errors = {}
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ("curve", "frequency", "CST_real", "CST_imag", "DGTD_real", "DGTD_imag", "abs_delta")
        )
        for key in common:
            a, b = reference[key], candidate[key]
            errors[key] = abs(a - b)
            writer.writerow((*key, a.real, a.imag, b.real, b.imag, errors[key]))
    worst = max(errors, key=errors.get)
    print(
        f"Compared {len(errors)} samples. Largest |delta S| = {errors[worst]:.6g} on {worst[0]} at {worst[1]:g}."
    )
    print(
        f"Only in CST {len(reference) - len(errors)}, only in DGTD {len(candidate) - len(errors)}."
    )
    return errors[worst]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--limit",
        type=float,
        help="Fail for incomplete coverage or a larger absolute complex difference",
    )
    args = parser.parse_args()
    if args.limit is not None and not (math.isfinite(args.limit) and args.limit >= 0):
        parser.error("Specify a nonnegative finite limit")
    ref = read_network(args.reference)
    dg = read_network(args.candidate)
    error = compare(ref, dg, args.output)
    if args.limit is not None and (error > args.limit or ref.keys() != dg.keys()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
