"""Compact host-staged MPI trace exchange and rank-local GPU source loads."""

import numpy as np


class Transfers:
    """Keep the state on the device even when MPI accepts host buffers only."""

    def __init__(self, backend, traces, part, width):
        if traces.size > np.iinfo(np.int32).max:
            raise ValueError(
                "Local DGTD partition including ghost nodes exceeds GPU index range"
            )

        def bind(nodes, send, components=width):
            ids = nodes[:, None] * components + np.arange(components)
            buffer = backend.zeros(ids.size)
            name = "mpi_gather" if send else "mpi_scatter"
            args = (traces, buffer) if send else (buffer, traces)
            move = backend.ab_kernel(
                name, ids.size, "PPP", backend.buffer(ids.astype(np.int32)), *args
            )
            return buffer, move

        self.outgoing = {peer: bind(ids, True) for peer, ids in part.send.items()}
        self.incoming = {peer: bind(ids, False) for peer, ids in part.recv.items()}
        self.observed = np.empty(len(part.observed), traces.dtype)
        if self.observed.size:
            self.samples, self.collect = bind(part.observed, True, 1)

    @staticmethod
    def _read(buffer, host):
        if hasattr(buffer, "gpudata"):
            buffer.get(ary=host)
        else:
            # Reading Metal's shared buffer flushes the preceding gather.
            np.copyto(host, buffer.get())

    def pack(self, peer, host):
        buffer, gather = self.outgoing[peer]
        gather()
        self._read(buffer, host.ravel())

    def unpack(self, peer, host):
        buffer, scatter = self.incoming[peer]
        buffer.set(host.ravel())
        scatter()

    def observe(self):
        if self.observed.size:
            self.collect()
            self._read(self.samples, self.observed)
        return self.observed


def bind_sources(backend, part, rhs):
    """Upload sparse lifts and delays once. Pass only scalars at each stage."""
    from scipy import sparse

    from .native_ports import _lift, _row
    from .plane_wave import _metal_incident

    sheets = []
    for ids, ref, matrix, delay, field in part.sheets:
        if field is not None:
            # The three planar components share one amplitude and delay.
            polarisation = sparse.kron(
                sparse.eye(len(delay)), field[:, None], format="csr"
            )
            matrix = (
                sparse.diags(part.op.inverse[ids]) @ matrix @ polarisation
            ).tocsr()
        if hasattr(backend, "kernel"):
            sheets.append(_metal_incident(backend, ref, delay, matrix, ids, rhs))
            continue
        value = backend.zeros(len(delay))
        # The planar source kernels also apply to a tetrahedral sheet after
        # the coordinator has folded each polarisation into the sparse lift.
        incident = backend.ab_kernel(
            "tri2d_wave",
            len(delay),
            "PPidddPdd",
            backend.buffer(delay),
            backend.buffer(ref.table),
            len(ref.table),
            ref.dt,
            ref.start,
            ref.stop - ref.start,
            value,
        )
        add = backend.ab_kernel(
            "tri2d_lift",
            len(ids),
            "PPPPPP",
            backend.buffer(ids.astype(np.int32)),
            *backend.csr_buffers(matrix),
            value,
            rhs,
        )

        def stage(time, incident=incident, add=add):
            incident(time, 0.0)
            add()

        sheets.append(stage)

    loads = []
    for ids, weights, signal in part.loads:
        lift = _lift(backend, rhs, _row(ids, weights, part.op.size))
        loads.append((lift, signal))

    def inject(i, stage, time):
        for incident in sheets:
            incident(time)
        for lift, signal in loads:
            lift(signal[i, stage])

    return inject
