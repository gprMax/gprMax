"""Opt-in pytest plugin for the parallel CPU integration jobs."""

import pytest


# Balance by elapsed time, not test count. Keep module fixtures and MPI
# launches together. Match directories or file names so expensive eigenmode
# and waveguide tests keep their assignment when moved into subdirectories.
SHARD_PREFIXES = {
    "boundaries": ("tests/grid/", "tests/impedance_surfaces/", "tests/pml/"),
    "modes": (
        "tests/cmds_multiuse/",
        "tests/fdfd_eigenmode_solver/",
        "tests/ntff/",
        "test_eigenmode",
    ),
    "coupling": (
        "tests/ports/",
        "tests/sources/",
        "tests/subgrids/",
        "test_virtual_waveguide",
        "tests/updates/",
    ),
}
SHARDS = (*SHARD_PREFIXES, "remaining")


def pytest_addoption(parser):
    parser.addoption("--cpu-shard", choices=SHARDS, required=True, help="Run one CPU CI partition")


def cpu_shard(nodeid: str) -> str:
    """Assign a pytest node ID to exactly one runner, regardless of parameters."""
    path = nodeid.partition("::")[0]
    filename = path.rsplit("/", 1)[-1]
    for shard, prefixes in SHARD_PREFIXES.items():
        if path.startswith(prefixes) or filename.startswith(prefixes):
            return shard
    return "remaining"


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """Partition the result of pytest's usual marker selection, preserving order."""
    shard = config.getoption("--cpu-shard")
    selected, deselected = [], []
    for item in items:
        if cpu_shard(item.nodeid) == shard:
            selected.append(item)
        else:
            deselected.append(item)
    config.hook.pytest_deselected(items=deselected)
    items[:] = selected
