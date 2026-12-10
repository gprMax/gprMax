"""Cooperative CUDA time stepping for the two-rate linear Maxwell operator."""

import numpy as np

from .cuda_graph import capture
from .lts import ABStartup


def _tier_traces(op, strides):
    """Tag cross-tier neighbors and give each shared volume node one trace register."""
    neighbor = op.plus
    interior = neighbor >= 0
    other = interior & (strides[np.maximum(neighbor, 0) // op.n] != strides[:, None, None])
    if not other.any():
        return neighbor, None, 0
    # Six scalar DOFs per node and signed 32-bit kernel indices leave bit 30 free.
    boundary_nodes, compact = np.unique(neighbor[other], return_inverse=True)
    neighbor = neighbor.copy()
    neighbor[other] = compact.astype(np.int32) | (1 << 30)
    register = np.full(op.k * op.n, -1, dtype=np.int32)
    register[boundary_nodes] = np.arange(len(boundary_nodes), dtype=np.int32)
    return neighbor, register, 6 * len(boundary_nodes)


class CudaABStepper(ABStartup):
    """Ping-pong interval means; a warp advances all fields on one active tet."""

    def __init__(self, backend, op, link, plan, state, rhs, trace, forcing, wall_storage):
        super().__init__(plan)
        bind = backend.ab_kernel
        past1, past2 = (backend.zeros(state.size) for _ in range(2))
        means = [backend.zeros(state.size) for _ in range(2)]
        cpu_neighbors, register, count = _tier_traces(op, plan.strides)
        register = 0 if register is None else backend.buffer(register)
        cross0, cross1 = (backend.zeros(count) if count else 0 for _ in range(2))
        tables = backend.tile_tables(op)
        neighbors = backend.buffer(cpu_neighbors) if count else tables["plus"]
        self.seed = self.seed_kernel = bind(
            "ab_seed",
            state.size,
            "i" + "P" * 7,
            op.size,
            register,
            state,
            past1,
            past2,
            means[0],
            cross0,
            cross1,
        )
        self.bank = 0
        self.backend = backend
        self.sequences = {}
        self.updates = {}
        self.edges_slow = plan.edges_slow
        if state.size > op.size:
            self.edge_history = (past1[op.size :], past2[op.size :])
            self.edge_means = [mean[op.size :] for mean in means]
        for stride in (1, 2):
            cells = np.flatnonzero(plan.strides == stride).astype(np.int32)
            if not cells.size:
                continue
            elems = backend.buffer(cells)
            bulk = 6 * op.n * len(cells)
            owns_edges = (stride == 2) == plan.edges_slow and state.size > op.size
            edge_count = state.size - op.size if owns_edges else 0
            save = bind(
                "ab_save_tier",
                bulk + edge_count,
                "iiiPPPP",
                6 * op.n,
                bulk,
                op.size,
                elems,
                state,
                past1,
                past2,
            )
            self.save_history[stride] = save
            dt = stride * self.dt
            coeff = backend.buffer(op.ab_wall_coefficients(dt))
            if owns_edges:
                feedback = backend.csr_buffers(link.feedback)
            for bank in (0, 1):
                source, target = means[bank], means[1 - bank]
                # Fast stages always begin a two-tick pair in bank 0. A slow
                # stage or a uniform stage can start in either bank.
                mode = 0
                if count:
                    mode = 1 + bank if stride == 1 else 3
                tile = bind(
                    "ab_tile_" + str(op.n),
                    32 * len(cells),
                    "P" * 23 + "iidi",
                    elems,
                    tables["nodes"],
                    neighbors,
                    tables["geometry"],
                    tables["weights"],
                    tables["medium"],
                    tables["wall"],
                    coeff,
                    tables["diff"],
                    tables["lift"],
                    tables["inverse"],
                    source,
                    trace,
                    state,
                    rhs,
                    past1,
                    past2,
                    target,
                    register,
                    cross0,
                    cross1,
                    *wall_storage,
                    mode,
                    6,
                    dt,
                    int(bool(op.history_size)),
                )
                actions = [tile]
                if owns_edges:
                    actions.insert(0, backend.matrix(link.drive, source[op.size :], trace))
                    actions.append(
                        bind(
                            "ab_yee_edges",
                            edge_count,
                            "P" * 9 + "d",
                            *feedback,
                            source,
                            forcing,
                            state[op.size :],
                            *self.edge_history,
                            target[op.size :],
                            dt,
                        )
                    )
                self.updates[stride, bank] = actions

    def restart(self):
        super().restart()
        self.bank = 0
        self.seed = self.seed_kernel

    def edge_reader(self, grid, ids, edges):
        read = self.backend.ab_edge_reader(grid, ids, edges, *self.edge_history)

        def refresh():
            # Fast elements finish each two-rate cycle in bank zero. Uniform and
            # slow elements swap banks once per own step. Seeding follows RK startup.
            bank = self.bank if self.edges_slow or not self.has_slow else 0
            read(self.edge_means[bank].gpudata if self.seed is None else 0)

        return refresh

    def half_step(self, rk_tick):
        remaining = self.startup(rk_tick)
        if not remaining:
            return
        if self.seed is not None:
            self.seed()
            self.seed = None
        stride = 2 if self.has_slow else 1
        units = remaining // stride
        while units:
            # Bound the size of a captured graph even for a mesh with a sliver.
            length = min(units, 16)
            key = self.bank, length
            if key not in self.sequences:
                actions = []
                bank = self.bank
                for _ in range(length):
                    if self.has_slow:
                        actions.extend(self.updates.get((1, 0), ()))
                        actions.extend(self.updates.get((1, 1), ()))
                    actions.extend(self.updates[stride, bank])
                    bank ^= 1
                graph = capture(self.backend, actions)
                self.sequences[key] = (graph,) if graph is not None else actions
            for launch in self.sequences[key]:
                launch()
            self.bank ^= length % 2
            units -= length
