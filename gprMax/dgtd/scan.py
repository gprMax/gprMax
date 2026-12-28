"""Predict Yee source clearance on one fixed DGTD mesh before stepping fields."""

import json
import logging

import numpy as np

from gprMax.terminal_geometry import terminal_edges

logger = logging.getLogger(__name__)


def yee_sources(grid):
    """Yield the point and terminal indices excluded by a DGTD stencil.

    Only the two dipole collections follow the host SrcSteps command.
    A frill's additional drive edges are checked with the fixed geometry.
    """
    for collection, stepped in (
        (grid.voltagesources, False),
        (grid.hertziandipoles, True),
        (grid.magneticdipoles, True),
        (grid.transmissionlines, False),
        (grid.magneticfrillsources, False),
        (grid.networkterminals, False),
    ):
        for index, item in enumerate(collection, 1):
            for coord in terminal_edges(item):
                yield item, index, stepped, coord


def clear_rows(lo, hi, coord):
    """Count whole stencil rows strictly between a closed box and a Yee source."""
    gap = int(np.maximum(lo - coord, coord - hi).max())
    return max(0, gap - 1)


def source_label(item, index, coord):
    """Identify the source independently of auto-generated, shot-local names."""
    name = getattr(item, "study_id", None) or f"{type(item).__name__} #{index}"
    return f"{name} at Yee index {np.asarray(coord).tolist()}"


class MatchingScan:
    """One preview or common profile for a run over a fixed, reusable mesh.

    Source indices are absolute, including a restart offset. Each candidate
    needs one static geometry check. Projected source checks use the same
    inclusive box as live ownership checks and never move a runtime source.
    """

    @classmethod
    def prepare(cls, grid, sim, model):
        """Limit forecasting to fixed geometry previews and opt-in common runs."""
        models = range(sim.model_start, sim.model_end)
        common = grid.dgtd.interface_matching == "auto-scan"
        if len(models) < 2:
            return None
        if not sim.geometry_fixed:
            if common:
                raise ValueError("DGTD interface_matching='auto-scan' requires geometry_fixed=True")
            return None
        if not sim.geometry_only and not common:
            return None
        path = None
        if sim.geometry_only:
            output = model.output_file_path
            base = output.name.removesuffix(model.appendmodelnumber)
            from .patches import suffix

            path = output.with_name(base + ".dgtd" + suffix(grid) + ".scan.json")
        return cls(models, sim.study, path)

    def __init__(self, models, study, path):
        self.models = models
        self.study = study
        self.path = path
        self.shots = []

    def _shot(self, grid, link, number):
        case = self.study.cases[number] if self.study is not None else None
        positions = None
        if case is not None and self.study.type == "gpr":
            # Absolute study states override linear stepping, including
            # objects omitted from this case which revert to their origins.
            positions = {
                state.object: state.parameters["position"]
                for state in case.states
                if "position" in state.parameters
            }
        clearance, nearest = None, None
        for item, index, stepped, coord in yee_sources(grid):
            if stepped:
                if positions is None:
                    coord = item.coordorigin + number * grid.srcsteps
                elif item.study_id in positions:
                    coord = self.study.resolve_position(
                        grid, item, item.study_id, positions[item.study_id]
                    )
                else:
                    coord = item.coordorigin
            rows = clear_rows(link.lo, link.hi, coord)
            if clearance is None or rows < clearance:
                clearance = rows
                nearest = source_label(item, index, coord)
        return dict(
            shot=number + 1,
            case_id=case.id if case is not None else None,
            nearest_source=nearest,
            clear_rows=clearance,
            profile=None,
            rows=None,
        )

    def resolve(self, grid, link, candidates, basis, check_fixed):
        """Apply the normal candidate priority to every projected source position."""
        shots = [self._shot(grid, link, i) for i in self.models]
        for shot in shots:
            shot["reason"] = basis
        for profile in candidates:
            failure = check_fixed(profile)
            for shot in shots:
                if shot["profile"] is not None:
                    continue
                reason = failure
                rows = shot["clear_rows"]
                if not reason and rows is not None and rows < profile.halo:
                    reason = f"{shot['nearest_source']} leaves {rows} clear rows"
                if reason:
                    shot["reason"] += f". {profile.name} unavailable: {reason}"
                else:
                    shot.update(profile=profile.name, rows=profile.halo)
            # If this profile fits the closest source, it fits every
            # other shot too. The wider candidates have already failed.
            if all(s["profile"] is not None for s in shots):
                break

        self.shots = shots
        limiting = min(shots, key=lambda s: s["clear_rows"] or 0)
        self.limiting_shot = limiting["shot"]
        self.common = limiting["profile"]
        self.reason = f"scan limited by shot {self.limiting_shot}. {limiting['reason']}"
        if self.path is not None:
            for shot in shots:
                shot["selected_profile"] = (
                    self.common if link.requested_profile == "auto-scan" else shot["profile"]
                )
            report = dict(
                interface_matching_requested=link.requested_profile,
                common_profile=self.common,
                limiting_shot=self.limiting_shot,
                clearance_changes=[
                    b["shot"]
                    for a, b in zip(shots, shots[1:])
                    if a["clear_rows"] != b["clear_rows"]
                ],
                profile_changes=[
                    b["shot"] for a, b in zip(shots, shots[1:]) if a["profile"] != b["profile"]
                ],
                shots=shots,
            )
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            logger.info("Written DGTD scan preview: %s", self.path)
        if self.common is None and link.requested_profile == "auto-scan":
            raise ValueError(f"No common DGTD interface profile. {self.reason}")

    def record(self, geometry, model_number):
        """Refresh shot-specific HDF5 metadata even when the operator is reused."""
        if geometry.link.requested_profile != "auto-scan":
            return
        shot = self.shots[model_number - self.models.start]
        geometry.metadata.update(
            interface_matching_limiting_shot=self.limiting_shot,
            interface_matching_per_shot=shot["profile"],
        )
        if shot["nearest_source"] is not None:
            geometry.metadata.update(
                interface_matching_nearest_source=shot["nearest_source"],
                interface_matching_clear_rows=shot["clear_rows"],
            )
