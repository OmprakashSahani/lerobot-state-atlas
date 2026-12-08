"""Find stretches of motion that resemble a chosen query segment.

A query is a short window of one episode, for example the three seconds in
which a gripper lets go of a part. Every episode is cut into overlapping
windows of the same duration, each window is resampled to a fixed number of
samples, and windows are ranked by their distance to the query.

Distances are computed on state components scaled by their dataset-wide
standard deviation, so joints with small ranges and grippers with 0-1 values
weigh comparably. The reported distance is the root-mean-square difference in
those standard-deviation units: 0 is identical, and 1 means the two windows
differ by one dataset standard deviation on average.
"""

from collections.abc import Sequence
from dataclasses import dataclass
import math

import torch
from torch import Tensor


MODE_ABSOLUTE = "absolute"
MODE_SHAPE = "shape"
_MODES = (MODE_ABSOLUTE, MODE_SHAPE)


@dataclass(frozen=True)
class EpisodeStates:
    """Recorded states of every episode, concatenated in recording order."""

    episode_indices: Tensor
    states: Tensor
    fps: float

    def __post_init__(self) -> None:
        if self.states.ndim != 2:
            raise ValueError("States must have shape (num_frames, state_dimension).")
        if self.episode_indices.ndim != 1 or (
            self.episode_indices.shape[0] != self.states.shape[0]
        ):
            raise ValueError("Episode indices must match the number of state frames.")
        if self.states.shape[0] == 0:
            raise ValueError("At least one frame is required.")
        if not math.isfinite(self.fps) or self.fps <= 0.0:
            raise ValueError("FPS must be finite and greater than zero.")
        values = self.states.detach().to(device="cpu", dtype=torch.float32)
        if not torch.isfinite(values).all().item():
            raise ValueError("States must contain only finite values.")
        indices = self.episode_indices.detach().to(device="cpu", dtype=torch.int64)
        unique = torch.unique_consecutive(indices)
        if unique.numel() != torch.unique(indices).numel():
            raise ValueError("Each episode's frames must be contiguous.")
        object.__setattr__(self, "states", values)
        object.__setattr__(self, "episode_indices", indices)

    def episode_ranges(self) -> dict[int, tuple[int, int]]:
        """Return each episode's ``[start, stop)`` frame offsets."""
        unique, counts = torch.unique_consecutive(
            self.episode_indices, return_counts=True
        )
        stops = torch.cumsum(counts, dim=0)
        starts = stops - counts
        return {
            int(episode): (int(start), int(stop))
            for episode, start, stop in zip(
                unique.tolist(), starts.tolist(), stops.tolist(), strict=True
            )
        }


@dataclass(frozen=True)
class SearchSettings:
    """How windows are cut, compared and weighted."""

    window_frames: int
    stride_frames: int
    samples: int = 32
    mode: str = MODE_ABSOLUTE
    component_indices: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.window_frames < 2:
            raise ValueError("A window must span at least two frames.")
        if self.stride_frames < 1:
            raise ValueError("Stride must be at least one frame.")
        if self.samples < 2:
            raise ValueError("At least two samples per window are required.")
        if self.mode not in _MODES:
            raise ValueError(f"Mode must be one of {', '.join(_MODES)}.")
        if self.component_indices is not None and not self.component_indices:
            raise ValueError("At least one state component must be compared.")

    @classmethod
    def from_seconds(
        cls,
        fps: float,
        *,
        duration_s: float,
        stride_s: float,
        samples: int = 32,
        mode: str = MODE_ABSOLUTE,
        component_indices: tuple[int, ...] | None = None,
    ) -> "SearchSettings":
        """Build settings from durations in seconds."""
        if not math.isfinite(duration_s) or duration_s <= 0.0:
            raise ValueError("Duration must be finite and greater than zero.")
        if not math.isfinite(stride_s) or stride_s <= 0.0:
            raise ValueError("Stride must be finite and greater than zero.")
        return cls(
            window_frames=max(2, round(duration_s * fps)),
            stride_frames=max(1, round(stride_s * fps)),
            samples=samples,
            mode=mode,
            component_indices=component_indices,
        )


@dataclass(frozen=True)
class SegmentIndex:
    """Resampled, scaled windows ready for nearest-neighbour search."""

    settings: SearchSettings
    fps: float
    component_indices: tuple[int, ...]
    scale: Tensor
    episode_indices: Tensor
    start_frames: Tensor
    features: Tensor

    @property
    def num_windows(self) -> int:
        """Return the number of indexed windows."""
        return int(self.features.shape[0])


@dataclass(frozen=True)
class SegmentMatch:
    """One window that resembles the query."""

    episode_index: int
    start_frame: int
    end_frame: int
    distance: float

    def start_s(self, fps: float) -> float:
        """Return the window start in seconds from the episode start."""
        return self.start_frame / fps

    def end_s(self, fps: float) -> float:
        """Return the window end in seconds from the episode start."""
        return self.end_frame / fps


def _sample_offsets(settings: SearchSettings) -> Tensor:
    return (
        torch.linspace(0, settings.window_frames - 1, settings.samples).round().long()
    )


def _component_scale(states: Tensor, component_indices: tuple[int, ...]) -> Tensor:
    std = states[:, list(component_indices)].std(dim=0, correction=0)
    # Components that never move would divide by zero; leave them unscaled.
    return torch.where(std > 1e-9, std, torch.ones_like(std))


def _window_features(
    windows: Tensor, scale: Tensor, settings: SearchSettings
) -> Tensor:
    """Turn ``(n, samples, components)`` windows into flat feature rows."""
    scaled = windows / scale
    if settings.mode == MODE_SHAPE:
        scaled = scaled - scaled.mean(dim=1, keepdim=True)
    return scaled.reshape(scaled.shape[0], -1)


def build_segment_index(data: EpisodeStates, settings: SearchSettings) -> SegmentIndex:
    """Cut every episode into windows and resample them."""
    dimension = int(data.states.shape[1])
    components = (
        tuple(range(dimension))
        if settings.component_indices is None
        else tuple(settings.component_indices)
    )
    if any(index < 0 or index >= dimension for index in components):
        raise ValueError("Component index is out of range.")
    if len(set(components)) != len(components):
        raise ValueError("Component indices must be unique.")

    scale = _component_scale(data.states, components)
    offsets = _sample_offsets(settings)
    selected = data.states[:, list(components)]

    episode_rows: list[Tensor] = []
    start_rows: list[Tensor] = []
    feature_rows: list[Tensor] = []
    for episode, (start, stop) in data.episode_ranges().items():
        length = stop - start
        if length < settings.window_frames:
            continue
        local_starts = torch.arange(
            0, length - settings.window_frames + 1, settings.stride_frames
        )
        frame_positions = start + local_starts.unsqueeze(1) + offsets.unsqueeze(0)
        windows = selected[frame_positions]
        feature_rows.append(_window_features(windows, scale, settings))
        start_rows.append(local_starts)
        episode_rows.append(torch.full_like(local_starts, episode))

    if not feature_rows:
        raise ValueError("No episode is long enough for the requested window.")

    return SegmentIndex(
        settings=settings,
        fps=data.fps,
        component_indices=components,
        scale=scale,
        episode_indices=torch.cat(episode_rows),
        start_frames=torch.cat(start_rows),
        features=torch.cat(feature_rows),
    )


def query_features(
    data: EpisodeStates, index: SegmentIndex, episode: int, start_frame: int
) -> Tensor:
    """Return the feature row for a query window at any start frame."""
    ranges = data.episode_ranges()
    if episode not in ranges:
        raise ValueError(f"Episode {episode} is not in the loaded data.")
    start, stop = ranges[episode]
    window = index.settings.window_frames
    if start_frame < 0 or start_frame + window > stop - start:
        length_s = (stop - start) / data.fps
        raise ValueError(
            f"The query window must lie inside episode {episode} "
            f"(0 to {length_s:.2f} s)."
        )
    positions = start + start_frame + _sample_offsets(index.settings)
    windows = data.states[positions][:, list(index.component_indices)].unsqueeze(0)
    return _window_features(windows, index.scale, index.settings)[0]


def search_segments(
    index: SegmentIndex,
    query: Tensor,
    *,
    top_k: int = 20,
    exclude: tuple[int, int] | None = None,
    one_per_episode: bool = False,
) -> tuple[SegmentMatch, ...]:
    """Return the closest non-overlapping windows, nearest first.

    ``exclude`` is an ``(episode, start_frame)`` query window; matches that
    overlap it are skipped so the query does not find itself.
    """
    if top_k < 1:
        raise ValueError("top_k must be at least one.")
    if query.shape != (index.features.shape[1],):
        raise ValueError("Query features do not match the index.")

    width = index.features.shape[1]
    distances = torch.linalg.vector_norm(index.features - query, dim=1) / math.sqrt(
        width
    )
    order = torch.argsort(distances, stable=True)
    window = index.settings.window_frames

    accepted: list[SegmentMatch] = []
    taken: dict[int, list[int]] = {}
    if exclude is not None:
        taken[exclude[0]] = [exclude[1]]
    for position in order.tolist():
        episode = int(index.episode_indices[position].item())
        start = int(index.start_frames[position].item())
        previous = taken.get(episode, [])
        if one_per_episode and episode in {m.episode_index for m in accepted}:
            continue
        if any(abs(start - other) < window for other in previous):
            continue
        accepted.append(
            SegmentMatch(
                episode_index=episode,
                start_frame=start,
                end_frame=start + window,
                distance=float(distances[position].item()),
            )
        )
        taken.setdefault(episode, []).append(start)
        if len(accepted) == top_k:
            break
    return tuple(accepted)


def select_components(
    component_names: Sequence[str], include: Sequence[str] | None
) -> tuple[int, ...] | None:
    """Resolve component name patterns to indices.

    Each pattern selects every component whose name contains it, for example
    ``left_`` for the whole left arm or ``gripper`` for both grippers.
    """
    if not include:
        return None
    names = tuple(component_names)
    chosen = sorted(
        {
            index
            for pattern in include
            for index, name in enumerate(names)
            if pattern in name
        }
    )
    unmatched = [
        pattern for pattern in include if not any(pattern in name for name in names)
    ]
    if unmatched:
        raise ValueError("No state component matches: " + ", ".join(unmatched))
    return tuple(chosen)
