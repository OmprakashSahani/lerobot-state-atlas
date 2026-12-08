import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from click import unstyle
from typer.testing import CliRunner

from lerobot_state_atlas.cli import app
from lerobot_state_atlas.schema import DatasetSummary, FeatureSummary
from lerobot_state_atlas.segment_search import (
    MODE_SHAPE,
    EpisodeStates,
    SearchSettings,
    build_segment_index,
    query_features,
    search_segments,
    select_components,
)


FPS = 10.0
LENGTH = 200
MOTIF = 30


def random_walk(generator: torch.Generator, frames: int, dims: int) -> torch.Tensor:
    steps = torch.randn((frames, dims), generator=generator) * 0.05
    return torch.cumsum(steps, dim=0)


def planted_dataset(offset: float = 0.0):
    """Six episodes; episodes 1, 3 and 4 contain the same motif."""
    generator = torch.Generator().manual_seed(7)
    motif = torch.stack(
        [
            torch.sin(torch.linspace(0, 6.28, MOTIF)) * 2.0,
            torch.linspace(-1.5, 1.5, MOTIF),
            torch.cos(torch.linspace(0, 3.14, MOTIF)),
        ],
        dim=1,
    )
    placements = {1: 40, 3: 120, 4: 10}
    episodes, states = [], []
    for episode in range(6):
        values = random_walk(generator, LENGTH, 3)
        if episode in placements:
            start = placements[episode]
            shift = offset if episode == 4 else 0.0
            values[start : start + MOTIF] = motif + shift
        episodes.append(torch.full((LENGTH,), episode))
        states.append(values)
    data = EpisodeStates(
        episode_indices=torch.cat(episodes), states=torch.cat(states), fps=FPS
    )
    return data, placements


def test_search_recovers_planted_motion() -> None:
    data, placements = planted_dataset()
    settings = SearchSettings(window_frames=MOTIF, stride_frames=1, samples=16)
    index = build_segment_index(data, settings)
    query = query_features(data, index, 1, placements[1])

    matches = search_segments(index, query, top_k=3, exclude=(1, placements[1]))

    found = {(m.episode_index, m.start_frame) for m in matches[:2]}
    assert found == {(3, placements[3]), (4, placements[4])}
    assert matches[0].distance == pytest.approx(0.0, abs=1e-5)
    assert matches[2].distance > 0.1


def test_search_without_exclusion_finds_the_query_itself_first() -> None:
    data, placements = planted_dataset()
    index = build_segment_index(
        data, SearchSettings(window_frames=MOTIF, stride_frames=1, samples=16)
    )
    query = query_features(data, index, 1, placements[1])

    first = search_segments(index, query, top_k=1)[0]

    assert (first.episode_index, first.start_frame) == (1, placements[1])


def test_shape_mode_ignores_where_the_motion_happened() -> None:
    data, placements = planted_dataset(offset=3.0)
    absolute = SearchSettings(window_frames=MOTIF, stride_frames=1, samples=16)
    shape = SearchSettings(
        window_frames=MOTIF, stride_frames=1, samples=16, mode=MODE_SHAPE
    )

    def rank_of_shifted(settings: SearchSettings) -> int:
        index = build_segment_index(data, settings)
        query = query_features(data, index, 1, placements[1])
        matches = search_segments(index, query, top_k=10, exclude=(1, placements[1]))
        hits = [
            rank
            for rank, m in enumerate(matches)
            if (m.episode_index, m.start_frame) == (4, placements[4])
        ]
        return hits[0] if hits else 99

    assert rank_of_shifted(shape) <= 1
    assert rank_of_shifted(absolute) > 1


def test_matches_do_not_overlap_and_respect_one_per_episode() -> None:
    data, _ = planted_dataset()
    index = build_segment_index(
        data, SearchSettings(window_frames=MOTIF, stride_frames=2, samples=8)
    )
    query = query_features(data, index, 0, 0)

    matches = search_segments(index, query, top_k=30)
    for a in matches:
        for b in matches:
            if a is not b and a.episode_index == b.episode_index:
                assert abs(a.start_frame - b.start_frame) >= MOTIF

    per_episode = search_segments(index, query, top_k=30, one_per_episode=True)
    assert len({m.episode_index for m in per_episode}) == len(per_episode) == 6
    assert [m.distance for m in per_episode] == sorted(m.distance for m in per_episode)


def test_component_selection_restricts_the_comparison() -> None:
    data, placements = planted_dataset()
    settings = SearchSettings(
        window_frames=MOTIF, stride_frames=1, samples=16, component_indices=(0,)
    )
    index = build_segment_index(data, settings)

    assert index.features.shape[1] == 16
    assert index.component_indices == (0,)
    query = query_features(data, index, 1, placements[1])
    assert search_segments(index, query, top_k=1, exclude=(1, 40))[0].distance < 1e-5


def test_short_episodes_are_skipped() -> None:
    data = EpisodeStates(
        episode_indices=torch.tensor([0] * 5 + [1] * 50),
        states=torch.randn(55, 2),
        fps=FPS,
    )
    index = build_segment_index(
        data, SearchSettings(window_frames=10, stride_frames=5, samples=4)
    )

    assert set(index.episode_indices.tolist()) == {1}
    assert index.num_windows == 9


def test_settings_from_seconds() -> None:
    settings = SearchSettings.from_seconds(50.0, duration_s=3.0, stride_s=0.2)

    assert settings.window_frames == 150
    assert settings.stride_frames == 10


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"window_frames": 1, "stride_frames": 1}, "two frames"),
        ({"window_frames": 5, "stride_frames": 0}, "Stride"),
        ({"window_frames": 5, "stride_frames": 1, "samples": 1}, "two samples"),
        ({"window_frames": 5, "stride_frames": 1, "mode": "x"}, "Mode"),
        ({"window_frames": 5, "stride_frames": 1, "component_indices": ()}, "one"),
    ],
)
def test_settings_validation(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        SearchSettings(**kwargs)


def test_episode_states_validation() -> None:
    with pytest.raises(ValueError, match="contiguous"):
        EpisodeStates(
            episode_indices=torch.tensor([0, 1, 0]), states=torch.zeros(3, 2), fps=1.0
        )
    with pytest.raises(ValueError, match="finite"):
        EpisodeStates(
            episode_indices=torch.tensor([0]),
            states=torch.tensor([[float("nan")]]),
            fps=1.0,
        )


def test_query_must_lie_inside_the_episode() -> None:
    data, _ = planted_dataset()
    index = build_segment_index(
        data, SearchSettings(window_frames=MOTIF, stride_frames=5, samples=8)
    )

    with pytest.raises(ValueError, match="inside episode 2"):
        query_features(data, index, 2, LENGTH - 5)
    with pytest.raises(ValueError, match="not in the loaded data"):
        query_features(data, index, 99, 0)


def test_select_components_by_name_fragment() -> None:
    names = ("left_joint_1.pos", "left_gripper.pos", "right_gripper.pos")

    assert select_components(names, ["gripper"]) == (1, 2)
    assert select_components(names, ["left_"]) == (0, 1)
    assert select_components(names, []) is None
    with pytest.raises(ValueError, match="No state component matches: elbow"):
        select_components(names, ["elbow"])


def make_summary() -> DatasetSummary:
    return DatasetSummary(
        repo_id="DreamMachines/example",
        requested_revision="v3.0",
        resolved_revision="b" * 40,
        lerobot_codebase_version="v3.0",
        robot_type="bi_dk1_follower",
        fps=FPS,
        total_episodes=6,
        total_frames=6 * LENGTH,
        total_tasks=1,
        total_duration_seconds=120.0,
        features=(
            FeatureSummary(
                name="observation.state",
                dtype="float32",
                shape=(3,),
                component_names=("left_joint_1.pos", "left_joint_2.pos", "gripper.pos"),
            ),
        ),
    )


def test_search_segments_command(monkeypatch, tmp_path: Path) -> None:
    data, placements = planted_dataset()

    def fake_batches(repo_id, episodes, *, episode_batch_size, revision):
        assert revision == "b" * 40
        assert tuple(episodes) == tuple(range(6))
        yield SimpleNamespace(episode_indices=data.episode_indices, states=data.states)

    monkeypatch.setattr(
        "lerobot_state_atlas.cli.load_dataset_summary",
        lambda repo_id, requested_revision=None: make_summary(),
    )
    monkeypatch.setattr(
        "lerobot_state_atlas.state.iter_coverage_state_batches", fake_batches
    )

    result = CliRunner().invoke(
        app,
        [
            "search-segments",
            "DreamMachines/example",
            "--episode",
            "1",
            "--start-s",
            str(placements[1] / FPS),
            "--duration-s",
            str(MOTIF / FPS),
            "--stride-s",
            "0.1",
            "--top-k",
            "2",
            "--output-json",
            str(tmp_path / "m.json"),
            "--output-csv",
            str(tmp_path / "m.csv"),
        ],
    )

    assert result.exit_code == 0, unstyle(result.stdout)
    payload = json.loads((tmp_path / "m.json").read_text())
    found = {(m["episodeIndex"], m["startS"]) for m in payload["matches"]}
    assert found == {(3, placements[3] / FPS), (4, placements[4] / FPS)}
    assert payload["query"] == {"episodeIndex": 1, "startS": 4.0, "endS": 7.0}
    csv = (tmp_path / "m.csv").read_text().splitlines()
    assert csv[0] == "episode_index,start_s,end_s,distance"
    assert len(csv) == 3


def test_search_segments_command_rejects_unknown_episode(monkeypatch) -> None:
    monkeypatch.setattr(
        "lerobot_state_atlas.cli.load_dataset_summary",
        lambda repo_id, requested_revision=None: make_summary(),
    )

    result = CliRunner().invoke(
        app,
        [
            "search-segments",
            "DreamMachines/example",
            "--episode",
            "9",
            "--start-s",
            "0",
        ],
    )

    assert result.exit_code == 1
    assert "between 0 and 5" in unstyle(result.stdout)
