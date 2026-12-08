import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from click import unstyle
from typer.testing import CliRunner

from lerobot_state_atlas.cli import app
from lerobot_state_atlas.rest_pose import (
    REFERENCE_ESTIMATED,
    REFERENCE_PROVIDED,
    EndpointCollector,
    EpisodeEndpoints,
    audit_rest_pose,
    count_frames_near_rest,
    endpoint_tool_distances,
    estimate_rest_pose,
    group_state_components,
    parse_rest_pose,
)
from lerobot_state_atlas.rest_pose_report import (
    DatasetIdentity,
    audit_to_dict,
    save_audit_html,
    save_audit_json,
)
from lerobot_state_atlas.schema import DatasetSummary, FeatureSummary
from lerobot_state_atlas.urdf import JointDefinition, RobotModel


BIMANUAL = (
    "left_joint_1.pos",
    "left_joint_2.pos",
    "left_gripper.pos",
    "right_joint_1.pos",
    "right_joint_2.pos",
    "right_gripper.pos",
)
DEG = math.radians(1.0)


def pose(left: tuple[float, float], right: tuple[float, float], grip=0.0):
    return torch.tensor(
        [left[0], left[1], grip, right[0], right[1], grip], dtype=torch.float64
    )


def endpoint(index: int, first: torch.Tensor, last: torch.Tensor, frames=10):
    return EpisodeEndpoints(
        episode_index=index, num_frames=frames, first_state=first, last_state=last
    )


REST = pose((0.0, 0.0), (0.0, 0.0))


def test_group_state_components_bimanual_separates_grippers() -> None:
    left, right = group_state_components(BIMANUAL)

    assert left.name == "left"
    assert left.joint_indices == (0, 1)
    assert left.gripper_indices == (2,)
    assert right.joint_names == ("right_joint_1.pos", "right_joint_2.pos")
    assert right.gripper_indices == (5,)


def test_group_state_components_single_arm() -> None:
    (arm,) = group_state_components(("shoulder_pan.pos", "elbow.pos", "gripper.pos"))

    assert arm.name == "arm"
    assert arm.joint_indices == (0, 1)
    assert arm.gripper_indices == (2,)


def test_group_state_components_rejects_gripper_only_arm() -> None:
    with pytest.raises(ValueError, match="No joint components"):
        group_state_components(("left_gripper.pos", "right_joint_1.pos"))


def test_endpoint_collector_handles_episodes_split_across_batches() -> None:
    collector = EndpointCollector()
    states = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    collector.update(torch.tensor([3, 3, 3, 4]), states[:4])
    collector.update(torch.tensor([4, 4]), states[4:])

    first, second = collector.finalize()

    assert first.episode_index == 3
    assert first.num_frames == 3
    assert first.first_state.tolist() == [0.0, 1.0]
    assert first.last_state.tolist() == [4.0, 5.0]
    assert second.episode_index == 4
    assert second.num_frames == 3
    assert second.first_state.tolist() == [6.0, 7.0]
    assert second.last_state.tolist() == [10.0, 11.0]


def test_endpoint_collector_rejects_non_finite_states() -> None:
    collector = EndpointCollector()
    with pytest.raises(ValueError, match="finite"):
        collector.update(torch.tensor([0]), torch.tensor([[math.nan, 0.0]]))


def test_endpoint_collector_requires_frames() -> None:
    with pytest.raises(ValueError, match="No frames"):
        EndpointCollector().finalize()


def test_estimate_rest_pose_is_robust_to_minority_outliers() -> None:
    endpoints = [endpoint(i, REST.clone(), REST.clone()) for i in range(4)]
    endpoints.append(endpoint(4, pose((1.0, 1.0), (1.0, 1.0)), REST.clone()))

    assert estimate_rest_pose(endpoints).tolist() == REST.tolist()


def test_audit_flags_starts_and_ends_away_from_rest() -> None:
    endpoints = [
        endpoint(0, REST.clone(), REST.clone()),
        endpoint(1, pose((0.0, 30 * DEG), (0.0, 0.0)), REST.clone()),
        endpoint(2, REST.clone(), pose((0.0, 0.0), (15 * DEG, 0.0))),
        endpoint(3, pose((5 * DEG, 0.0), (0.0, 0.0), grip=1.0), REST.clone()),
    ]

    audit = audit_rest_pose(endpoints, BIMANUAL, reference=REST)

    assert audit.reference_source == REFERENCE_PROVIDED
    assert [e.episode_index for e in audit.flagged_start_episodes] == [1]
    assert [e.episode_index for e in audit.flagged_end_episodes] == [2]
    start_left = audit.episodes[1].start[0]
    assert start_left.worst_joint == "left_joint_2.pos"
    assert start_left.max_joint_deviation_rad == pytest.approx(30 * DEG)
    # Gripper changes do not count as leaving rest.
    assert audit.episodes[3].start_flagged is False


def test_audit_orders_flagged_episodes_worst_first() -> None:
    endpoints = [
        endpoint(0, pose((20 * DEG, 0.0), (0.0, 0.0)), REST.clone()),
        endpoint(1, pose((40 * DEG, 0.0), (0.0, 0.0)), REST.clone()),
    ]

    audit = audit_rest_pose(endpoints, BIMANUAL, reference=REST)

    assert [e.episode_index for e in audit.flagged_start_episodes] == [1, 0]


def test_audit_estimates_reference_when_missing() -> None:
    endpoints = [endpoint(i, REST.clone(), REST.clone()) for i in range(3)]

    audit = audit_rest_pose(endpoints, BIMANUAL)

    assert audit.reference_source == REFERENCE_ESTIMATED
    assert audit.notes


def test_audit_uses_tool_distance_tolerance() -> None:
    endpoints = [endpoint(0, REST.clone(), REST.clone())]
    distances = {
        "left": (torch.tensor([0.05]), torch.tensor([0.0])),
        "right": (torch.tensor([0.0]), torch.tensor([0.0])),
    }

    audit = audit_rest_pose(
        endpoints, BIMANUAL, reference=REST, tool_distances=distances
    )

    assert audit.episodes[0].start_flagged is True
    assert audit.episodes[0].end_flagged is False
    assert audit.tool_distances_available is True


def test_audit_rejects_bad_inputs() -> None:
    endpoints = [endpoint(0, REST.clone(), REST.clone())]
    with pytest.raises(ValueError, match="Joint tolerance"):
        audit_rest_pose(endpoints, BIMANUAL, joint_tolerance_rad=0.0)
    with pytest.raises(ValueError, match="6 components"):
        audit_rest_pose(endpoints, BIMANUAL, reference=torch.zeros(3))
    with pytest.raises(ValueError, match="Unknown arm"):
        audit_rest_pose(
            endpoints,
            BIMANUAL,
            tool_distances={"middle": (torch.zeros(1), torch.zeros(1))},
        )
    with pytest.raises(ValueError, match="At least one"):
        audit_rest_pose([], BIMANUAL)


def make_planar_model() -> RobotModel:
    return RobotModel(
        name="planar",
        root_link="base_link",
        links=("base_link", "arm_link", "tool0"),
        joints=(
            JointDefinition(
                name="joint1",
                joint_type="revolute",
                parent_link="base_link",
                child_link="arm_link",
                origin_xyz=(0.0, 0.0, 0.0),
                origin_rpy=(0.0, 0.0, 0.0),
                axis=(0.0, 0.0, 1.0),
                lower_limit=None,
                upper_limit=None,
            ),
            JointDefinition(
                name="tool_joint",
                joint_type="fixed",
                parent_link="arm_link",
                child_link="tool0",
                origin_xyz=(1.0, 0.0, 0.0),
                origin_rpy=(0.0, 0.0, 0.0),
                axis=None,
                lower_limit=None,
                upper_limit=None,
            ),
        ),
        mesh_paths=(),
    )


def test_endpoint_tool_distances_measure_chord_from_rest_tool_point() -> None:
    endpoints = [
        endpoint(0, pose((math.pi / 2, 0.0), (0.0, 0.0)), REST.clone()),
    ]
    maps = {
        "left": {"joint1": "left_joint_1.pos"},
        "right": {"joint1": "right_joint_1.pos"},
    }

    distances = endpoint_tool_distances(
        endpoints, REST, BIMANUAL, make_planar_model(), maps
    )

    left_start, left_end = distances["left"]
    assert left_start.item() == pytest.approx(math.sqrt(2.0))
    assert left_end.item() == pytest.approx(0.0)
    assert distances["right"][0].item() == pytest.approx(0.0)


def test_count_frames_near_rest_counts_frames_and_episodes() -> None:
    states = torch.stack(
        [
            REST,
            pose((5 * DEG, 0.0), (0.0, 0.0), grip=1.0),
            pose((20 * DEG, 0.0), (0.0, 0.0)),
            pose((0.0, 0.0), (0.0, 20 * DEG)),
        ]
    )
    batches = [
        (torch.tensor([0, 0]), states[:2]),
        (torch.tensor([1, 2]), states[2:]),
    ]

    near = count_frames_near_rest(batches, BIMANUAL, REST)

    assert near.frames_near_rest == 2
    assert near.total_frames == 4
    assert near.episodes_visiting_rest == 1
    assert near.fraction_near_rest == pytest.approx(0.5)


def test_parse_rest_pose_positional_and_named() -> None:
    positional = parse_rest_pose("0, 0.1, 0.5, 0, 0.2, 0.5", BIMANUAL)
    named = parse_rest_pose(
        "left_joint_1.pos=0,left_joint_2.pos=0.1,"
        "right_joint_1.pos=0,right_joint_2.pos=0.2",
        BIMANUAL,
    )

    assert positional.tolist() == pytest.approx([0.0, 0.1, 0.5, 0.0, 0.2, 0.5])
    assert named.tolist() == pytest.approx([0.0, 0.1, 0.0, 0.0, 0.2, 0.0])


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "must not be empty"),
        ("1,2", "needs 6 values"),
        ("left_joint_1.pos=0", "missing joint components"),
        ("nope=1", "Unknown state component"),
        ("left_joint_1.pos=0,left_joint_1.pos=1", "Duplicate"),
        ("left_joint_1.pos=0,1", "either positional"),
        ("0,0,0,0,0,nan", "finite"),
    ],
)
def test_parse_rest_pose_rejects_invalid_text(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_rest_pose(text, BIMANUAL)


def make_audit():
    endpoints = [
        endpoint(0, REST.clone(), REST.clone()),
        endpoint(1, pose((0.0, 30 * DEG), (0.0, 0.0)), REST.clone()),
    ]
    near = count_frames_near_rest(
        [(torch.tensor([0, 1]), torch.stack([REST, REST]))], BIMANUAL, REST
    )
    return audit_rest_pose(endpoints, BIMANUAL, reference=REST, near_rest=near)


IDENTITY = DatasetIdentity(
    repo_id="DreamMachines/example",
    resolved_revision="a" * 40,
    fps=50.0,
    robot_type="bi_dk1_follower",
)


def test_report_json_is_deterministic(tmp_path: Path) -> None:
    first = save_audit_json(make_audit(), IDENTITY, tmp_path / "a.json")
    second = save_audit_json(make_audit(), IDENTITY, tmp_path / "b.json")

    assert first.read_bytes() == second.read_bytes()
    payload = json.loads(first.read_text())
    assert payload["summary"]["startsAwayFromRest"] == 1
    assert payload["summary"]["nearRest"]["framesNearRest"] == 2
    assert payload["episodes"][1]["start"][0]["maxJointDeviationDeg"] == (
        pytest.approx(30.0)
    )
    assert payload["restPose"]["source"] == REFERENCE_PROVIDED


def test_report_dict_handles_missing_near_rest() -> None:
    audit = audit_rest_pose(
        [endpoint(0, REST.clone(), REST.clone())], BIMANUAL, reference=REST
    )

    assert audit_to_dict(audit, IDENTITY)["summary"]["nearRest"] is None


def test_report_html_is_self_contained(tmp_path: Path) -> None:
    path = save_audit_html(make_audit(), IDENTITY, tmp_path / "audit.html")
    document = path.read_text()

    assert "Rest-pose audit: DreamMachines/example" in document
    assert "1</b> of 2 episodes (50.0%) start away" in document
    assert "<script" in document
    assert "<script src=" not in document


def make_summary() -> DatasetSummary:
    names = (
        *(f"left_joint_{i}.pos" for i in range(1, 7)),
        "left_gripper.pos",
        *(f"right_joint_{i}.pos" for i in range(1, 7)),
        "right_gripper.pos",
    )
    return DatasetSummary(
        repo_id="DreamMachines/example",
        requested_revision="v3.0",
        resolved_revision="a" * 40,
        lerobot_codebase_version="v3.0",
        robot_type="bi_dk1_follower",
        fps=50.0,
        total_episodes=3,
        total_frames=6,
        total_tasks=1,
        total_duration_seconds=0.12,
        features=(
            FeatureSummary(
                name="observation.state",
                dtype="float32",
                shape=(14,),
                component_names=names,
            ),
        ),
    )


def test_audit_rest_pose_command(monkeypatch, tmp_path: Path) -> None:
    rest = torch.zeros(14)
    away = rest.clone()
    away[1] = math.radians(45.0)
    states = torch.stack([away, rest, rest, rest, rest, away])
    calls: list[tuple[int, ...]] = []

    def fake_batches(repo_id, episodes, *, episode_batch_size, revision):
        calls.append(tuple(episodes))
        assert revision == "a" * 40
        yield SimpleNamespace(
            episode_indices=torch.tensor([0, 0, 1, 1, 2, 2]), states=states
        )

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
            "audit-rest-pose",
            "DreamMachines/example",
            "--rest-pose",
            ",".join(["0"] * 14),
            "--output-json",
            str(tmp_path / "audit.json"),
            "--output-html",
            str(tmp_path / "audit.html"),
        ],
    )

    output = unstyle(result.stdout)
    assert result.exit_code == 0, output
    assert calls == [(0, 1, 2), (0, 1, 2)]
    assert "1 of 3 episodes start away from rest; 1 end away from rest." in output
    payload = json.loads((tmp_path / "audit.json").read_text())
    assert payload["summary"]["nearRest"]["framesNearRest"] == 4
    assert (tmp_path / "audit.html").exists()


def test_audit_rest_pose_command_rejects_bad_episode_range(monkeypatch) -> None:
    monkeypatch.setattr(
        "lerobot_state_atlas.cli.load_dataset_summary",
        lambda repo_id, requested_revision=None: make_summary(),
    )

    result = CliRunner().invoke(
        app, ["audit-rest-pose", "DreamMachines/example", "--episode-end", "9"]
    )

    assert result.exit_code == 1
    assert "episodecount(3)" in "".join(unstyle(result.stdout).split())
