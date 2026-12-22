"""Resident CUDA diagnostics and graph regression checks."""
from types import SimpleNamespace

import numpy as np
import pytest

from gprMax.dgtd.native_ports import _History


def test_wide_recording_offset():
    calls = []
    def kernel(name, count, signature, *fixed):
        assert (name, count, signature) == ("native_port_record", 3, "PPQ")
        return calls.append
    backend = SimpleNamespace(zeros=lambda n: object(), ab_kernel=kernel)
    history = _History(backend, np.zeros(3), 2**31)
    for i in (2**31 // 3, 2**31 // 3 + 1):
        history.save(np.int32(i))
    assert calls == [2**31-2, 2**31+1]
