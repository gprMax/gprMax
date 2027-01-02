"""Binary64 Verlet updates on Metal for DG regions coupled to a CPU Yee grid."""

from gprMax import config

from .metal import Metal
from .metal_mixed import HybridMetal, _scalar64


class CoupledMetal(HybridMetal):
    """Share doubles with the host for fluxes, sources and the Yee interface.

    Each update completes before the host can read a changed field or reuse
    the rate array. Both regular and nested updates retain their own clocks.
    """

    @classmethod
    def for_grid(cls, grid):
        model = config.get_model_config()
        return cls(Metal.standalone(grid.dgtd_geometry.op, model.device["dev"]), model.ompthreads)

    def verlet_stage(self, state, rhs, volume_size):
        dispatch = self.metal.kernel(
            "verlet_stage64", state.size, self.view(state), self.view(rhs), volume_size
        )

        def advance(magnetic, step):
            dispatch(int(magnetic), _scalar64(step))
            self.sync()

        return advance

    def add_edge_impulse(self, edges, impulse):
        dispatch = self.metal.kernel(
            "edge_impulse64", edges.size, self.view(edges), self.view(impulse)
        )

        def add():
            dispatch()
            self.sync()

        return add

    def ab_kernel(self, name, count, signature, *fixed, block_size=128):
        if name == "verlet_restrict":
            width, ids, state, restricted = fixed
            dispatch = self.metal.kernel(
                "verlet_restrict64", count, width, self.metal.buffer(ids),
                self.view(state), self.view(restricted),
            )
        elif name == "verlet_indexed":
            _, ids, state, rhs, offset, step = fixed
            dispatch = self.metal.kernel(
                "verlet_indexed64", count, self.metal.buffer(ids),
                self.view(state), self.view(rhs), offset, _scalar64(step),
            )
        elif name == "verlet_backing":
            _, ids, loss, state, rhs, saved = fixed
            dispatch = self.metal.kernel(
                "verlet_backing64", count, self.metal.buffer(ids), self.table(loss),
                self.view(state), self.view(rhs), self.view(saved),
            )

            def swap(magnetic, step):
                dispatch(int(magnetic), _scalar64(step))
                self.sync()

            return swap
        else:
            return super().ab_kernel(name, count, signature, *fixed, block_size=block_size)

        def update():
            dispatch()
            self.sync()

        return update
