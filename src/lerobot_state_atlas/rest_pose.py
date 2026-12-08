"""Episode start and end pose audit against a rest pose.

A policy trained on demonstrations that do not begin at the robot's rest pose
can stall when it is deployed from rest: it has seen few or no frames there.
This module measures, for every episode, how far its first and last recorded
states are from a reference rest pose, and how many recorded frames lie near
that pose at all.

Everything here works on joint-space state vectors, so it applies to any
LeRobot dataset whose ``observation.state`` holds joint positions. Tool-point
distances are added when the caller supplies forward-kinematics positions.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from lerobot_state_atlas.urdf import RobotModel


DEFAULT_JOINT_TOLERANCE_RAD = math.radians(10.0)
DEFAULT_TOOL_TOLERANCE_M = 0.03

REFERENCE_PROVIDED = "provided"
REFERENCE_ESTIMATED = "estimated-median-of-episode-starts"

_ARM_PREFIXES = ("left_", "right_")


@dataclass(frozen=True)
class ComponentGroup:
    """State components that belong to one arm."""

    name: str
    joint_indices: tuple[int, ...]
    joint_names: tuple[str, ...]
    gripper_indices: tuple[int, ...]


def group_state_components(
    component_names: Sequence[str],
) -> tuple[ComponentGroup, ...]:
    """Split state components into arms, separating grippers from joints.

    Components prefixed ``left_`` or ``right_`` form two arms. Otherwise every
    component belongs to a single group named ``arm``. Components whose name
    contains ``gripper`` are kept apart because their units differ from joint
    angles.
    """
    names = tuple(component_names)
    if not names:
        raise ValueError("At least one state component name is required.")
    if len(set(names)) != len(names):
        raise ValueError("State component names must be unique.")

    bimanual = any(name.startswith(_ARM_PREFIXES) for name in names)
    group_names = ("left", "right") if bimanual else ("arm",)

    groups: list[ComponentGroup] = []
    for group_name in group_names:
        joints: list[int] = []
        grippers: list[int] = []
        for index, name in enumerate(names):
            if bimanual and not name.startswith(f"{group_name}_"):
                continue
            if "gripper" in name.lower():
                grippers.append(index)
            else:
                joints.append(index)
        if not joints:
            raise ValueError(f"No joint components found for {group_name!r}.")
        groups.append(
            ComponentGroup(
                name=group_name,
                joint_indices=tuple(joints),
                joint_names=tuple(names[index] for index in joints),
                gripper_indices=tuple(grippers),
            )
        )
    return tuple(groups)


@dataclass(frozen=True)
class EpisodeEndpoints:
    """First and last recorded state of one episode."""

    episode_index: int
    num_frames: int
    first_state: Tensor
    last_state: Tensor


class EndpointCollector:
    """Collect episode endpoints from state batches in recording order.

    Batches may split an episode; the first frame seen for an episode is its
    start and the last frame seen is its end.
    """

    def __init__(self) -> None:
        self._first: dict[int, Tensor] = {}
        self._last: dict[int, Tensor] = {}
        self._counts: dict[int, int] = {}
        self._state_dimension: int | None = None

    def update(self, episode_indices: Tensor, states: Tensor) -> None:
        """Add one batch of frames."""
        if states.ndim != 2:
            raise ValueError("States must have shape (num_frames, state_dimension).")
        if episode_indices.ndim != 1 or episode_indices.shape[0] != states.shape[0]:
            raise ValueError("Episode indices must match the number of state frames.")
        if states.shape[0] == 0:
            return
        if self._state_dimension is None:
            self._state_dimension = int(states.shape[1])
        elif self._state_dimension != int(states.shape[1]):
            raise ValueError("State dimension changed between batches.")

        values = states.detach().to(device="cpu", dtype=torch.float64)
        if not torch.isfinite(values).all().item():
            raise ValueError("States must contain only finite values.")
        indices = episode_indices.detach().to(device="cpu", dtype=torch.int64)

        unique, counts = torch.unique_consecutive(indices, return_counts=True)
        stops = torch.cumsum(counts, dim=0)
        starts = stops - counts
        for episode, start, stop in zip(
            unique.tolist(), starts.tolist(), stops.tolist(), strict=True
        ):
            if episode not in self._first:
                self._first[episode] = values[start].clone()
            self._last[episode] = values[stop - 1].clone()
            self._counts[episode] = self._counts.get(episode, 0) + (stop - start)

    def finalize(self) -> tuple[EpisodeEndpoints, ...]:
        """Return endpoints ordered by episode index."""
        if not self._first:
            raise ValueError("No frames were collected.")
        return tuple(
            EpisodeEndpoints(
                episode_index=episode,
                num_frames=self._counts[episode],
                first_state=self._first[episode],
                last_state=self._last[episode],
            )
            for episode in sorted(self._first)
        )


def estimate_rest_pose(endpoints: Sequence[EpisodeEndpoints]) -> Tensor:
    """Estimate the rest pose as the per-component median of episode starts.

    This is a robust consensus: if most episodes begin at rest, the median
    lands on it even when a minority of episodes start elsewhere.
    """
    if not endpoints:
        raise ValueError("At least one episode is required.")
    starts = torch.stack([endpoint.first_state for endpoint in endpoints])
    return starts.median(dim=0).values


@dataclass(frozen=True)
class ArmDeviation:
    """How far one arm is from its rest pose at one episode endpoint."""

    arm: str
    max_joint_deviation_rad: float
    worst_joint: str
    tool_distance_m: float | None

    def exceeds(self, joint_tolerance_rad: float, tool_tolerance_m: float) -> bool:
        """Return whether either tolerance is exceeded."""
        if self.max_joint_deviation_rad > joint_tolerance_rad:
            return True
        return self.tool_distance_m is not None and self.tool_distance_m > (
            tool_tolerance_m
        )


@dataclass(frozen=True)
class EpisodeAudit:
    """Start and end deviations for one episode."""

    episode_index: int
    num_frames: int
    start: tuple[ArmDeviation, ...]
    end: tuple[ArmDeviation, ...]
    start_flagged: bool
    end_flagged: bool

    @property
    def worst_start_joint_deviation_rad(self) -> float:
        """Return the largest joint deviation of any arm at the start."""
        return max(arm.max_joint_deviation_rad for arm in self.start)

    @property
    def worst_end_joint_deviation_rad(self) -> float:
        """Return the largest joint deviation of any arm at the end."""
        return max(arm.max_joint_deviation_rad for arm in self.end)


@dataclass(frozen=True)
class NearRestCount:
    """Frames whose every arm is within tolerance of the rest pose."""

    frames_near_rest: int
    total_frames: int
    episodes_visiting_rest: int

    @property
    def fraction_near_rest(self) -> float:
        """Return the share of frames near rest."""
        if self.total_frames == 0:
            return 0.0
        return self.frames_near_rest / self.total_frames


@dataclass(frozen=True)
class RestPoseAudit:
    """Complete audit result."""

    component_names: tuple[str, ...]
    groups: tuple[ComponentGroup, ...]
    reference: Tensor
    reference_source: str
    joint_tolerance_rad: float
    tool_tolerance_m: float
    episodes: tuple[EpisodeAudit, ...]
    near_rest: NearRestCount | None = None
    tool_distances_available: bool = False
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def num_episodes(self) -> int:
        """Return the number of audited episodes."""
        return len(self.episodes)

    @property
    def flagged_start_episodes(self) -> tuple[EpisodeAudit, ...]:
        """Return episodes whose start is away from rest, worst first."""
        return tuple(
            sorted(
                (episode for episode in self.episodes if episode.start_flagged),
                key=lambda e: (-e.worst_start_joint_deviation_rad, e.episode_index),
            )
        )

    @property
    def flagged_end_episodes(self) -> tuple[EpisodeAudit, ...]:
        """Return episodes whose end is away from rest, worst first."""
        return tuple(
            sorted(
                (episode for episode in self.episodes if episode.end_flagged),
                key=lambda e: (-e.worst_end_joint_deviation_rad, e.episode_index),
            )
        )


def _validate_tolerances(joint_tolerance_rad: float, tool_tolerance_m: float) -> None:
    if not math.isfinite(joint_tolerance_rad) or joint_tolerance_rad <= 0.0:
        raise ValueError("Joint tolerance must be finite and greater than zero.")
    if not math.isfinite(tool_tolerance_m) or tool_tolerance_m <= 0.0:
        raise ValueError("Tool tolerance must be finite and greater than zero.")


def _validate_reference(reference: Tensor, state_dimension: int) -> Tensor:
    values = reference.detach().to(device="cpu", dtype=torch.float64)
    if values.ndim != 1 or values.shape[0] != state_dimension:
        raise ValueError(
            f"Rest pose must have {state_dimension} components, "
            f"got shape {tuple(values.shape)}."
        )
    if not torch.isfinite(values).all().item():
        raise ValueError("Rest pose must contain only finite values.")
    return values


def _arm_deviation(
    state: Tensor,
    reference: Tensor,
    group: ComponentGroup,
    tool_distance_m: float | None,
) -> ArmDeviation:
    index = torch.tensor(group.joint_indices, dtype=torch.int64)
    deviation = (state[index] - reference[index]).abs()
    worst = int(torch.argmax(deviation).item())
    return ArmDeviation(
        arm=group.name,
        max_joint_deviation_rad=float(deviation[worst].item()),
        worst_joint=group.joint_names[worst],
        tool_distance_m=tool_distance_m,
    )


def audit_rest_pose(
    endpoints: Sequence[EpisodeEndpoints],
    component_names: Sequence[str],
    *,
    reference: Tensor | None = None,
    joint_tolerance_rad: float = DEFAULT_JOINT_TOLERANCE_RAD,
    tool_tolerance_m: float = DEFAULT_TOOL_TOLERANCE_M,
    tool_distances: Mapping[str, tuple[Tensor, Tensor]] | None = None,
    near_rest: NearRestCount | None = None,
) -> RestPoseAudit:
    """Audit episode endpoints against a rest pose.

    ``tool_distances`` optionally maps an arm name to two tensors with one
    value per endpoint, in ``endpoints`` order: the start and end tool-point
    distances from the rest tool point, in metres.
    """
    _validate_tolerances(joint_tolerance_rad, tool_tolerance_m)
    if not endpoints:
        raise ValueError("At least one episode is required.")
    names = tuple(component_names)
    groups = group_state_components(names)
    dimension = len(names)
    for endpoint in endpoints:
        if endpoint.first_state.shape != (dimension,):
            raise ValueError("Episode states must match the component names.")

    if reference is None:
        reference_values = estimate_rest_pose(endpoints)
        source = REFERENCE_ESTIMATED
    else:
        reference_values = _validate_reference(reference, dimension)
        source = REFERENCE_PROVIDED

    distances = dict(tool_distances or {})
    for arm, (start_distances, end_distances) in distances.items():
        if arm not in {group.name for group in groups}:
            raise ValueError(f"Unknown arm in tool distances: {arm!r}")
        if start_distances.shape != (len(endpoints),) or end_distances.shape != (
            len(endpoints),
        ):
            raise ValueError("Tool distances must have one value per episode.")

    audits: list[EpisodeAudit] = []
    for position, endpoint in enumerate(endpoints):
        start: list[ArmDeviation] = []
        end: list[ArmDeviation] = []
        for group in groups:
            start_tool = end_tool = None
            if group.name in distances:
                start_tool = float(distances[group.name][0][position].item())
                end_tool = float(distances[group.name][1][position].item())
            start.append(
                _arm_deviation(
                    endpoint.first_state, reference_values, group, start_tool
                )
            )
            end.append(
                _arm_deviation(endpoint.last_state, reference_values, group, end_tool)
            )
        audits.append(
            EpisodeAudit(
                episode_index=endpoint.episode_index,
                num_frames=endpoint.num_frames,
                start=tuple(start),
                end=tuple(end),
                start_flagged=any(
                    arm.exceeds(joint_tolerance_rad, tool_tolerance_m) for arm in start
                ),
                end_flagged=any(
                    arm.exceeds(joint_tolerance_rad, tool_tolerance_m) for arm in end
                ),
            )
        )

    notes: list[str] = []
    if source == REFERENCE_ESTIMATED:
        notes.append(
            "The rest pose was estimated as the median of episode start states. "
            "Supply the robot's real rest pose for an authoritative audit."
        )

    return RestPoseAudit(
        component_names=names,
        groups=groups,
        reference=reference_values,
        reference_source=source,
        joint_tolerance_rad=joint_tolerance_rad,
        tool_tolerance_m=tool_tolerance_m,
        episodes=tuple(audits),
        near_rest=near_rest,
        tool_distances_available=bool(distances),
        notes=tuple(notes),
    )


def endpoint_tool_distances(
    endpoints: Sequence[EpisodeEndpoints],
    reference: Tensor,
    component_names: Sequence[str],
    model: "RobotModel",
    joint_component_maps: Mapping[str, Mapping[str, str]],
    *,
    link_name: str = "tool0",
) -> dict[str, tuple[Tensor, Tensor]]:
    """Return start and end tool-point distances from the rest tool point.

    Distances are measured in each arm's own base frame, so they do not
    depend on how the arms are placed relative to each other.
    """
    from lerobot_state_atlas.trajectory import compute_tool_trajectory

    names = tuple(component_names)
    reference_values = _validate_reference(reference, len(names))
    starts = torch.stack([endpoint.first_state for endpoint in endpoints])
    ends = torch.stack([endpoint.last_state for endpoint in endpoints])
    stacked = torch.cat([reference_values.unsqueeze(0), starts, ends], dim=0)
    count = len(endpoints)

    distances: dict[str, tuple[Tensor, Tensor]] = {}
    for arm, joint_map in joint_component_maps.items():
        trajectory = compute_tool_trajectory(
            stacked,
            names,
            model,
            joint_map,
            arm=arm,
            link_name=link_name,
        )
        rest_point = trajectory.positions[0]
        start_points = trajectory.positions[1 : 1 + count]
        end_points = trajectory.positions[1 + count :]
        distances[arm] = (
            torch.linalg.vector_norm(start_points - rest_point, dim=1),
            torch.linalg.vector_norm(end_points - rest_point, dim=1),
        )
    return distances


def count_frames_near_rest(
    batches: Iterable[tuple[Tensor, Tensor]],
    component_names: Sequence[str],
    reference: Tensor,
    *,
    joint_tolerance_rad: float = DEFAULT_JOINT_TOLERANCE_RAD,
) -> NearRestCount:
    """Count frames where every arm's joints are within tolerance of rest.

    ``batches`` yields ``(episode_indices, states)`` pairs. Grippers are
    ignored, so an open or closed gripper does not take a frame away from rest.
    """
    _validate_tolerances(joint_tolerance_rad, DEFAULT_TOOL_TOLERANCE_M)
    names = tuple(component_names)
    groups = group_state_components(names)
    reference_values = _validate_reference(reference, len(names))
    joint_index = torch.tensor(
        sorted(index for group in groups for index in group.joint_indices),
        dtype=torch.int64,
    )

    near = 0
    total = 0
    visiting: set[int] = set()
    for episode_indices, states in batches:
        values = states.detach().to(device="cpu", dtype=torch.float64)
        if values.ndim != 2 or values.shape[1] != len(names):
            raise ValueError("States must match the component names.")
        deviation = (values[:, joint_index] - reference_values[joint_index]).abs()
        mask = (deviation <= joint_tolerance_rad).all(dim=1)
        near += int(mask.sum().item())
        total += int(values.shape[0])
        if mask.any().item():
            visiting.update(
                int(episode)
                for episode in torch.unique(episode_indices[mask.to("cpu")]).tolist()
            )
    return NearRestCount(
        frames_near_rest=near,
        total_frames=total,
        episodes_visiting_rest=len(visiting),
    )


def parse_rest_pose(text: str, component_names: Sequence[str]) -> Tensor:
    """Parse a rest pose from comma-separated values or ``name=value`` pairs.

    Positional values must cover every component. Named pairs may omit
    components, which then default to zero; this suits grippers, which the
    audit ignores for flagging.
    """
    names = tuple(component_names)
    items = [item.strip() for item in text.split(",") if item.strip()]
    if not items:
        raise ValueError("Rest pose must not be empty.")
    if all("=" in item for item in items):
        values = [0.0] * len(names)
        seen: set[str] = set()
        for item in items:
            key, raw = (part.strip() for part in item.split("=", 1))
            if key not in names:
                raise ValueError(f"Unknown state component in rest pose: {key!r}")
            if key in seen:
                raise ValueError(f"Duplicate state component in rest pose: {key!r}")
            seen.add(key)
            values[names.index(key)] = float(raw)
        missing = [
            name
            for group in group_state_components(names)
            for name in group.joint_names
            if name not in seen
        ]
        if missing:
            raise ValueError(
                "Rest pose is missing joint components: " + ", ".join(missing)
            )
    elif any("=" in item for item in items):
        raise ValueError("Use either positional values or name=value pairs, not both.")
    else:
        if len(items) != len(names):
            raise ValueError(f"Rest pose needs {len(names)} values, got {len(items)}.")
        values = [float(item) for item in items]
    return _validate_reference(torch.tensor(values, dtype=torch.float64), len(names))
