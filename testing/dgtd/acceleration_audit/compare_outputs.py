"""Compare two DGTD HDF5 outputs, including masks and complex phase."""

import json
import sys

import h5py
import numpy as np


def datasets(file):
    result = {}

    def collect(name, item):
        if isinstance(item, h5py.Dataset):
            result[name] = item

    file.visititems(collect)
    return result


def compare(before, after):
    with h5py.File(before) as old, h5py.File(after) as new:
        for attr in ("Iterations", "dt"):
            assert old.attrs[attr] == new.attrs[attr], attr
        for attr in ("mesh_sha256", "time_integrator", "integration_dt"):
            assert old["dgtd"].attrs[attr] == new["dgtd"].attrs[attr], attr
        assert new["dgtd"].attrs["field_precision"] == "double"
        left, right = datasets(old), datasets(new)
        assert left.keys() == right.keys(), left.keys() ^ right.keys()
        errors = {}
        for name, dset in left.items():
            other = right[name]
            assert dset.dtype == other.dtype and dset.shape == other.shape, name
            x, y = dset[()], other[()]
            if dset.dtype.kind not in "fc" or "valid" in name or "marked_centers" in name:
                np.testing.assert_array_equal(x, y, err_msg=name)
                continue
            finite = np.isfinite(x)
            np.testing.assert_array_equal(np.isfinite(y), finite, err_msg=name)
            np.testing.assert_array_equal(x[~finite], y[~finite], err_msg=name)
            peak = float(np.max(abs(x[finite]), initial=0))
            diff = float(np.max(abs(x[finite] - y[finite]), initial=0))
            if diff:
                errors[name] = diff / peak if peak else diff
        return {
            "mesh": new["dgtd"].attrs["mesh_sha256"],
            "samples": int(new.attrs["Iterations"]),
            "datasets": len(left),
            "errors": errors,
        }


if __name__ == "__main__":
    print(json.dumps(compare(*sys.argv[1:]), indent=2))
