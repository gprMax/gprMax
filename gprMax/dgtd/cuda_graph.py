"""Replay a PyCUDA kernel sequence on its usual default stream."""

import ctypes
import sys


class GraphDriver:
    """PyCUDA does not expose stream capture. Bind only the required driver calls."""

    def __init__(self):
        lib = (
            ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
        )
        handle = ctypes.c_void_p
        handle_out = ctypes.POINTER(handle)

        def bind(name, *args):
            function = getattr(lib, name)
            function.restype = ctypes.c_int
            function.argtypes = args
            return function

        self.begin = bind("cuStreamBeginCapture_v2", handle, ctypes.c_int)
        self.current = bind("cuCtxGetCurrent", handle_out)
        self.end = bind("cuStreamEndCapture", handle, handle_out)
        self.instantiate = bind(
            "cuGraphInstantiateWithFlags", handle_out, handle, ctypes.c_ulonglong
        )
        self.launch = bind("cuGraphLaunch", handle, handle)
        self.destroy = bind("cuGraphDestroy", handle)
        self.destroy_exec = bind("cuGraphExecDestroy", handle)

    @classmethod
    def available(cls):
        try:
            return cls()
        except (OSError, AttributeError):
            return None


def _check(code, operation):
    if code:
        raise RuntimeError(f"DGTD CUDA graph {operation} failed with driver error {code}")


class GraphLaunch:
    def __init__(self, api, handle, context):
        self.api = api
        self.handle = handle
        self.context = context

    def __call__(self):
        _check(self.api.launch(self.handle, None), "launch")

    def __del__(self):
        self.close()

    def close(self):
        # A standalone user may already have detached their PyCUDA context.
        # CUDA destroys that context's graphs; the old handle is then invalid.
        current = ctypes.c_void_p()
        if (
            self.handle
            and self.api.current(ctypes.byref(current)) == 0
            and current.value == self.context.value
        ):
            self.api.destroy_exec(self.handle)
            self.handle = None


def _capture_supported(backend, status, operation):
    if status in (800, 801, 900):  # NOT_PERMITTED, NOT_SUPPORTED, STREAM_CAPTURE_UNSUPPORTED.
        backend.graph_driver = None
        return False
    _check(status, operation)
    return True


def capture(backend, actions, *, min_actions=2):
    """Record immutable kernel arguments, then replay on the Yee default stream."""
    api = backend.graph_driver
    if api is None or len(actions) < min_actions:
        return None
    from pycuda import driver

    stream = driver.Stream(flags=1)  # CU_STREAM_NON_BLOCKING
    status = api.begin(stream.handle, 1)  # CU_STREAM_CAPTURE_MODE_THREAD_LOCAL
    if not _capture_supported(backend, status, "begin capture"):
        return None
    graph = ctypes.c_void_p()
    try:
        backend.capture_count = 0
        backend.capture_stream = stream
        try:
            for action in actions:
                action()
        finally:
            backend.capture_stream = None
            status = api.end(stream.handle, ctypes.byref(graph))
        if not _capture_supported(backend, status, "end capture"):
            return None
        if backend.capture_count > 8192:
            return None
        handle, context = ctypes.c_void_p(), ctypes.c_void_p()
        _check(api.current(ctypes.byref(context)), "context lookup")
        if not _capture_supported(
            backend, api.instantiate(ctypes.byref(handle), graph, 0), "instantiation"
        ):
            return None
        return GraphLaunch(api, handle, context)
    finally:
        if graph:
            api.destroy(graph)


class DriveTable:
    """Stream bounded rows of prescribed scalars, one row per graph launch.

    Only the two converted CUDA kernels consume slots. The cursor advances
    on the capture stream after all uses, never during graph construction.
    """

    def __init__(self, backend, values, total):
        import numpy as np

        self.values = values
        self.total = total
        self.width = len(values(0))
        self.capacity = min(total, 256, (1 << 18) // self.width)
        self.data = backend.zeros(self.capacity * self.width)
        self.cursor = backend.buffer(np.zeros(1, np.int32))
        self.next_row = backend.ab_kernel(
            "dg_next_drive", 1, "Pii", self.cursor, self.width, self.data.size
        )
        self.slots = self.index = 0

    def bind(self, count):
        position = self.slots
        self.slots += count
        return self.data.gpudata, self.cursor.gpudata, position

    def refill(self):
        import numpy as np

        if self.index % self.capacity == 0:
            stop = min(self.index + self.capacity, self.total)
            block = np.array([self.values(i) for i in range(self.index, stop)], dtype=np.float64)
            self.data[: block.size].set(block.ravel())
        self.index += 1


def driven(backend, action, values, total):
    """Capture a fixed schedule with changing drive values, or return None."""
    if backend.graph_driver is None or total < 2:
        return None
    if values is None:
        return capture(backend, [action], min_actions=1)
    if not 0 < len(values(0)) <= 16384:
        return None
    table = DriveTable(backend, values, total)
    backend.drive_table = table
    try:
        graph = capture(backend, [action, table.next_row])
    finally:
        backend.drive_table = None
    if graph is None:
        return None
    if table.slots != table.width:
        graph.close()
        raise RuntimeError("Inconsistent number of DGTD CUDA graph drive parameters")

    def replay():
        table.refill()
        graph()

    replay.close = graph.close
    return replay
