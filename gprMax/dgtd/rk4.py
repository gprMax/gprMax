"""Five-stage, fourth-order Carpenter–Kennedy integration for both DGTD domains."""

RK_A = (
    0.0,
    -567301805773 / 1357537059087,
    -2404267990393 / 2016746695238,
    -3550918686646 / 2091501179385,
    -1275806237668 / 842570457699,
)
RK_B = (
    1432997174477 / 9575080441755,
    5161836677717 / 13612068292357,
    1720146321549 / 2090206949498,
    3134564353537 / 4481467310338,
    2277821191437 / 14882151754819,
)
RK_C = (
    0.0,
    1432997174477 / 9575080441755,
    2526269341429 / 6820363962896,
    2006345519317 / 3224310063776,
    2802321613138 / 2924317926251,
)


class RK4Stepper:
    """Advance fields, pole histories, wall models and devices on one clock.

    The DGTD subgrid supplies a boundary trace before Maxwell and three
    sparse curl/feedback operations afterwards. Adjacent Yee H samples have their
    own low-storage residual and share every RK stage with the DG volume.
    """

    def __init__(
        self,
        maxwell,
        field_updates,
        ports,
        incident,
        bulk,
        *,
        dynamic_wall,
        pml=None,
        drive=None,
        exchange=(),
    ):
        self.maxwell = maxwell
        self.field_updates = field_updates
        self.ports = ports
        self.incident = incident
        self.bulk = bulk
        self.dynamic_wall = dynamic_wall
        self.pml = pml
        self.drive = drive
        self.exchange = exchange

    def rhs(self, time, stage=0, a=0.0, b=0.0, dt=0.0):
        """A zero-duration stage also supplies the final constrained port current."""
        if self.ports is not None:
            self.ports.pre_stage(time)
        if self.drive is not None:
            self.drive()
        self.maxwell(stage)
        for action in self.exchange:
            action()
        if self.ports is not None:
            for absorb in self.ports.backing_stages:
                absorb(a, b, dt)
        if self.pml is not None:
            self.pml(a, b, dt)
        if self.bulk is not None:
            self.bulk.stage(a, b, dt)
        for wave in self.incident:
            wave.stage(time)
        if self.ports is not None:
            self.ports.stage(time, a, b, dt)

    def step(self, time, dt):
        for stage, (a, b, c) in enumerate(zip(RK_A, RK_B, RK_C)):
            self.rhs(time + c * dt, stage, a, b, dt)
            for update in self.field_updates:
                update(a, b, dt)
        if self.dynamic_wall:
            self.maxwell(len(RK_C))
