"""Reproduce the fixed-order-map and P2 selector benchmarks independently of remeshing."""

from dataclasses import dataclass

from gprMax.dgtd.user_objects import DGTDSolver, _DegreePolicy


@dataclass(frozen=True)
class OrderSolver(DGTDSolver):
    """Test harness for the original polynomial space comparisons."""

    hp_refinement: bool | _DegreePolicy | None = None

    def __post_init__(self):
        super().__post_init__()
        hp = self.hp_refinement
        if isinstance(hp, bool):
            hp = _DegreePolicy() if hp else None
            object.__setattr__(self, "hp_refinement", hp)
        if hp is not None:
            if not isinstance(hp, _DegreePolicy):
                raise TypeError("DGTDSolver hp_refinement requires a bool or _DegreePolicy")
            if hp.minimum(self.field_order) > self.field_order:
                raise ValueError("DGTD hp min_order cannot exceed field_order")
            if hp.orders is not None and not callable(hp.orders):
                if max(hp.orders) > self.field_order:
                    raise ValueError("DGTD hp orders cannot exceed field_order")
                if self.mesh_refinement:
                    raise ValueError("Use a callable hp order map when remeshing")


def with_orders(solver, **options):
    return OrderSolver(**{**vars(solver), **options})
