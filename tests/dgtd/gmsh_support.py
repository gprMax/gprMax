"""Run actual Gmsh calls in the same kind of isolated process as the solver."""

from concurrent.futures import ProcessPoolExecutor
from importlib.util import find_spec
from multiprocessing import get_context

import pytest


def require_gmsh():
    """Check availability without loading a second OpenCASCADE build into pytest."""
    if find_spec("gmsh") is None:
        pytest.skip("Requires the dgtd extra")


def run_in_gmsh(function, *args):
    require_gmsh()
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker:
        return worker.submit(function, *args).result()
