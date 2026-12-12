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
        # A standalone user may already have detached their PyCUDA context.
        # CUDA destroys that context's graphs; the old handle is then invalid.
        current = ctypes.c_void_p()
        if (
            self.handle
            and self.api.current(ctypes.byref(current)) == 0
            and current.value == self.context.value
        ):
            self.api.destroy_exec(self.handle)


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
        backend.capture_stream = stream
        try:
            for action in actions:
                action()
        finally:
            backend.capture_stream = None
            status = api.end(stream.handle, ctypes.byref(graph))
        if not _capture_supported(backend, status, "end capture"):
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
