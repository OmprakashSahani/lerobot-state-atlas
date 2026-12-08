import json
from math import isfinite
from pathlib import Path, PurePosixPath

import typer
from rich.console import Console
from rich.table import Table

from lerobot_state_atlas.aggregation import (
    aggregate_workspace_coverages,
)
from lerobot_state_atlas.browser_data import (
    export_browser_data,
    validate_browser_data,
)
from lerobot_state_atlas.checkpoint_comparison import (
    CheckpointComparisonRunnerError,
    execute_checkpoint_comparison_run,
    preflight_checkpoint_comparison_runner,
    validate_checkpoint_comparison,
)
from lerobot_state_atlas.coverage import (
    compute_workspace_coverage,
)
from lerobot_state_atlas.dataset import load_dataset_summary
from lerobot_state_atlas.export_measurement import (
    CoverageBatchMeasurement,
    ExportMeasurementSession,
    validate_measurement_report_path,
)
from lerobot_state_atlas.interactive import (
    save_interactive_workspace_coverage_heatmap,
    save_interactive_workspace_heatmap,
)
from lerobot_state_atlas.schema import DatasetSummary
from lerobot_state_atlas.state import load_state_batch
from lerobot_state_atlas.trajectory import (
    build_trlc_dk1_joint_component_map,
    compute_tool_trajectory,
)
from lerobot_state_atlas.transforms import (
    RigidTransform,
    transform_tool_trajectory,
)
from lerobot_state_atlas.urdf import load_robot_model
from lerobot_state_atlas.visualization import (
    save_workspace_plot,
)


app = typer.Typer(
    name="lerobot-state-atlas",
    help=(
        "Analyze state coverage, trajectories, and reset "
        "consistency in LeRobot datasets."
    ),
    no_args_is_help=True,
    add_completion=False,
)

console = Console()

# Measured on the Dream Machines bimanual TRLC-DK1 cell: 68.5 cm between the
# centres of the two bottom actuators, both arms facing forward.
MEASURED_DK1_ARM_SPACING_M = 0.685


@app.callback()
def callback() -> None:
    """Analyze LeRobot dataset state coverage and consistency."""


@app.command()
def version() -> None:
    """Display the installed application version."""
    console.print("lerobot-state-atlas 0.1.0")


def _deterministic_cli_json(value: dict) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


@app.command("run-checkpoint-comparison")
def run_checkpoint_comparison(
    runner_manifest: Path = typer.Argument(
        ...,
        help="Local checkpoint-comparison runner manifest.",
    ),
    preflight_only: bool = typer.Option(
        False,
        "--preflight-only",
        help="Validate inputs and resources without decoding cameras or constructing models.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit deterministic machine-readable output without Rich formatting.",
    ),
) -> None:
    """Run the strict local-only Base π0.5 versus Fine-tuned π0.5 workflow."""
    try:
        if preflight_only:
            report = preflight_checkpoint_comparison_runner(runner_manifest)
            payload = {
                "device": report.requested_device,
                "gpuName": report.gpu_name,
                "manifestSha256": report.manifest_sha256,
                "mode": "preflight-only",
                "passed": report.passed,
                "policyOrder": ["base-pi05", "fine-tuned-pi05"],
            }
            if json_output:
                typer.echo(_deterministic_cli_json(payload))
            else:
                console.print(
                    "Checkpoint comparison preflight passed\n"
                    f"Manifest: {report.manifest_sha256}\n"
                    f"Device: {report.requested_device} ({report.gpu_name})\n"
                    "Policy order: Base π0.5, Fine-tuned π0.5"
                )
            return
        result = execute_checkpoint_comparison_run(runner_manifest)
        payload = {
            "bundlePath": str(result.comparison_directory),
            "calibratedArmTransforms": result.calibrated_arm_transforms,
            "checkpointSha256": dict(result.checkpoint_sha256),
            "jointLimitViolationCount": result.joint_limit_violation_count,
            "manifestSha256": result.preflight.manifest_sha256,
            "mode": "full",
            "observationId": result.observation_id,
            "policyOrder": list(result.policy_order),
            "projectionAvailable": result.projection_available,
            "receiptPath": str(result.receipt_path),
            "runDirectory": str(result.run_directory),
            "schemaVersion": result.schema_version,
            "status": "installed",
        }
        if json_output:
            typer.echo(_deterministic_cli_json(payload))
        else:
            console.print(
                "Checkpoint comparison installed\n"
                f"Observation: {result.observation_id}\n"
                f"Bundle: {result.comparison_directory}\n"
                f"Receipt: {result.receipt_path}\n"
                f"Schema: {result.schema_version}\n"
                "Policy order: Base π0.5, Fine-tuned π0.5\n"
                f"Projection available: {result.projection_available}\n"
                f"Calibrated arm transforms: {result.calibrated_arm_transforms}\n"
                f"Joint-limit violations: {result.joint_limit_violation_count}"
            )
    except Exception as error:
        phase = (
            error.phase
            if isinstance(error, CheckpointComparisonRunnerError)
            else "execution"
        )
        if json_output:
            recoverable = (
                [str(path) for path in error.recoverable_paths]
                if isinstance(error, CheckpointComparisonRunnerError)
                else []
            )
            cleanup_failures = (
                [
                    {
                        "exceptionType": failure.exception_type,
                        "installedOutputRemainsValid": (
                            failure.installed_output_remains_valid
                        ),
                        "manualRetryPossible": failure.manual_retry_possible,
                        "message": failure.message,
                        "recoverablePath": (
                            str(failure.recoverable_path)
                            if failure.recoverable_path is not None
                            else None
                        ),
                        "resource": failure.resource,
                    }
                    for failure in error.cleanup_failures
                ]
                if isinstance(error, CheckpointComparisonRunnerError)
                else []
            )
            typer.echo(
                _deterministic_cli_json(
                    {
                        "cleanupFailures": cleanup_failures,
                        "error": str(error),
                        "phase": phase,
                        "recoverablePaths": recoverable,
                        "status": "failed",
                    }
                )
            )
        else:
            console.print(f"[red]Checkpoint comparison failed ({phase}):[/red] {error}")
            if isinstance(error, CheckpointComparisonRunnerError):
                for failure in error.cleanup_failures:
                    path = (
                        f" Recoverable path: {failure.recoverable_path}."
                        if failure.recoverable_path is not None
                        else " No recoverable temporary path remains."
                    )
                    installed = (
                        " The installed run remains valid."
                        if failure.installed_output_remains_valid
                        else ""
                    )
                    console.print(
                        "[yellow]Secondary cleanup failure "
                        f"({failure.resource}):[/yellow] "
                        f"{failure.exception_type}: {failure.message}."
                        f"{path}{installed}"
                    )
        raise typer.Exit(code=1) from error


def display_dataset_summary(summary: DatasetSummary) -> None:
    """Display a dataset summary in the terminal."""
    overview = Table(
        title="Dataset Overview",
        show_header=False,
    )
    overview.add_column("Field", style="bold")
    overview.add_column("Value")

    overview.add_row("Repository", summary.repo_id)
    overview.add_row("Requested revision", summary.requested_revision)
    overview.add_row("Resolved revision", summary.resolved_revision)
    overview.add_row(
        "LeRobot codebase version",
        summary.lerobot_codebase_version,
    )
    overview.add_row(
        "Robot type",
        summary.robot_type or "Unknown",
    )
    overview.add_row("FPS", f"{summary.fps:g}")
    overview.add_row(
        "Episodes",
        f"{summary.total_episodes:,}",
    )
    overview.add_row(
        "Frames",
        f"{summary.total_frames:,}",
    )
    overview.add_row(
        "Tasks",
        f"{summary.total_tasks:,}",
    )
    overview.add_row(
        "Duration",
        (f"{summary.total_duration_seconds / 3600:.2f} hours"),
    )

    console.print(overview)

    features = Table(title="Dataset Features")
    features.add_column("Feature", style="bold")
    features.add_column("Data type")
    features.add_column("Shape")
    features.add_column("Components")

    for feature in summary.features:
        shape = " × ".join(str(dimension) for dimension in feature.shape)
        components = (
            ", ".join(feature.component_names)
            if feature.component_names is not None
            else "—"
        )

        features.add_row(
            feature.name,
            feature.dtype,
            shape,
            components,
        )

    console.print(features)


def _state_component_names(
    summary: DatasetSummary,
) -> tuple[str, ...]:
    for feature in summary.features:
        if feature.name != "observation.state":
            continue

        if feature.component_names is None:
            raise ValueError("observation.state does not define component names.")

        return feature.component_names

    raise ValueError("Dataset does not define observation.state.")


@app.command("inspect")
def inspect_dataset(
    repo_id: str = typer.Argument(
        ...,
        help=("Hugging Face repository ID of the LeRobot dataset."),
    ),
) -> None:
    """Inspect LeRobot dataset metadata without loading videos."""
    try:
        console.print(f"Loading metadata for [bold]{repo_id}[/bold]...")
        summary = load_dataset_summary(repo_id)
    except Exception as error:
        console.print(f"[red]Failed to inspect dataset:[/red] {error}")
        raise typer.Exit(code=1) from error

    display_dataset_summary(summary)


@app.command("visualize-workspace")
def visualize_workspace(
    repo_id: str = typer.Argument(
        ...,
        help=("Hugging Face repository ID of the LeRobot dataset."),
    ),
    urdf_path: Path = typer.Option(
        ...,
        "--urdf",
        help="Path to the TRLC-DK1 follower URDF.",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
    ),
    episode: list[int] = typer.Option(
        [0],
        "--episode",
        "-e",
        help=(
            "Episode index to visualize. Repeat this option "
            "to combine multiple episodes."
        ),
    ),
    voxel_size: float = typer.Option(
        0.02,
        "--voxel-size",
        help="Workspace voxel edge length in metres.",
    ),
    output_path: Path = typer.Option(
        Path("workspace.png"),
        "--output",
        "-o",
        help="Destination PNG path.",
    ),
) -> None:
    """Generate a dual-arm tool workspace PNG."""
    try:
        if not episode:
            raise ValueError("At least one episode must be selected.")

        if any(index < 0 for index in episode):
            raise ValueError("Episode index must be nonnegative.")

        if len(set(episode)) != len(episode):
            raise ValueError("Episode indices must be unique.")

        if not isfinite(voxel_size) or voxel_size <= 0.0:
            raise ValueError("Voxel size must be finite and greater than zero.")

        console.print(f"Loading metadata for [bold]{repo_id}[/bold]...")
        summary = load_dataset_summary(repo_id)
        component_names = _state_component_names(summary)

        episode_text = ", ".join(str(index) for index in episode)
        episode_label = "episode" if len(episode) == 1 else "episodes"

        console.print(f"Loading {episode_label} [bold]{episode_text}[/bold]...")
        batch = load_state_batch(
            repo_id,
            episodes=episode,
            revision=summary.resolved_revision,
        )

        console.print(f"Loading robot model from [bold]{urdf_path}[/bold]...")
        model = load_robot_model(urdf_path)

        trajectories = tuple(
            compute_tool_trajectory(
                batch.states,
                component_names,
                model,
                build_trlc_dk1_joint_component_map(arm),
                arm=arm,
                episode_indices=batch.episode_indices,
            )
            for arm in ("left", "right")
        )

        coverages = tuple(
            compute_workspace_coverage(
                trajectory,
                voxel_size=voxel_size,
            )
            for trajectory in trajectories
        )

        result = save_workspace_plot(
            trajectories,
            output_path,
            coverages=coverages,
            title=(
                f"TRLC-DK1 Episode {episode_text} Tool Workspace"
                if len(episode) == 1
                else (f"TRLC-DK1 Episodes {episode_text} Tool Workspace")
            ),
        )
    except Exception as error:
        console.print(f"[red]Failed to visualize workspace:[/red] {error}")
        raise typer.Exit(code=1) from error

    console.print(f"Saved workspace plot to [bold]{result.output_path}[/bold]")
    console.print(
        f"Plotted {result.num_points:,} points "
        f"across {result.num_trajectories} "
        "trajectories."
    )
    console.print(f"Voxel size: {result.voxel_size:.3f} m")
    console.print(
        "[yellow]Coordinate note:[/yellow] "
        "left and right panels use their respective "
        "local base_link frames."
    )


@app.command("interactive-workspace")
def interactive_workspace(
    repo_id: str = typer.Argument(
        ...,
        help=("Hugging Face repository ID of the LeRobot dataset."),
    ),
    urdf_path: Path = typer.Option(
        ...,
        "--urdf",
        help="Path to the TRLC-DK1 follower URDF.",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
    ),
    episode: list[int] = typer.Option(
        [0],
        "--episode",
        "-e",
        help=(
            "Episode index to visualize. Repeat this option "
            "to combine multiple episodes."
        ),
    ),
    voxel_size: float = typer.Option(
        0.02,
        "--voxel-size",
        help="Workspace voxel edge length in metres.",
    ),
    arm_spacing: float = typer.Option(
        MEASURED_DK1_ARM_SPACING_M,
        "--arm-spacing",
        help=(
            "Lateral distance in metres between the left and right "
            "arm bases in the shared world frame."
        ),
    ),
    output_path: Path = typer.Option(
        Path("workspace-heatmap.html"),
        "--output",
        "-o",
        help="Destination interactive HTML path.",
    ),
) -> None:
    """Generate an interactive dual-arm workspace heatmap."""
    try:
        if not episode:
            raise ValueError("At least one episode must be selected.")

        if any(index < 0 for index in episode):
            raise ValueError("Episode index must be nonnegative.")

        if len(set(episode)) != len(episode):
            raise ValueError("Episode indices must be unique.")

        if not isfinite(voxel_size) or voxel_size <= 0.0:
            raise ValueError("Voxel size must be finite and greater than zero.")

        if not isfinite(arm_spacing) or arm_spacing <= 0.0:
            raise ValueError("Arm spacing must be finite and greater than zero.")

        console.print(f"Loading metadata for [bold]{repo_id}[/bold]...")
        summary = load_dataset_summary(repo_id)
        component_names = _state_component_names(summary)

        episode_text = ", ".join(str(index) for index in episode)
        episode_label = "episode" if len(episode) == 1 else "episodes"

        console.print(f"Loading {episode_label} [bold]{episode_text}[/bold]...")
        batch = load_state_batch(
            repo_id,
            episodes=episode,
            revision=summary.resolved_revision,
        )

        console.print(f"Loading robot model from [bold]{urdf_path}[/bold]...")
        model = load_robot_model(urdf_path)

        local_trajectories = tuple(
            compute_tool_trajectory(
                batch.states,
                component_names,
                model,
                build_trlc_dk1_joint_component_map(arm),
                arm=arm,
                episode_indices=batch.episode_indices,
            )
            for arm in ("left", "right")
        )

        half_spacing = arm_spacing / 2.0
        arm_transforms = {
            "left": RigidTransform(
                translation_xyz=(0.0, half_spacing, 0.0),
            ),
            "right": RigidTransform(
                translation_xyz=(0.0, -half_spacing, 0.0),
            ),
        }

        trajectories = tuple(
            transform_tool_trajectory(
                trajectory,
                arm_transforms[trajectory.arm],
            )
            for trajectory in local_trajectories
        )

        coverages = tuple(
            compute_workspace_coverage(
                trajectory,
                voxel_size=voxel_size,
                voxel_origin_xyz=(0.0, 0.0, 0.0),
            )
            for trajectory in trajectories
        )

        result = save_interactive_workspace_heatmap(
            trajectories,
            output_path,
            coverages=coverages,
            playback_fps=summary.fps,
            shared_space=True,
            title=(
                f"TRLC-DK1 Episode {episode_text} Shared Interactive Workspace Heatmap"
                if len(episode) == 1
                else (
                    f"TRLC-DK1 Episodes {episode_text} "
                    "Shared Interactive Workspace Heatmap"
                )
            ),
        )
    except Exception as error:
        console.print(f"[red]Failed to generate interactive workspace:[/red] {error}")
        raise typer.Exit(code=1) from error

    console.print(
        f"Saved interactive workspace heatmap to [bold]{result.output_path}[/bold]"
    )
    console.print(
        f"Plotted {result.num_points:,} points "
        f"across {result.num_trajectories} trajectories."
    )
    console.print(f"Occupied voxels: {result.occupied_voxels:,}")
    console.print(f"Voxel size: {result.voxel_size:.3f} m")
    console.print(f"Arm base spacing: {arm_spacing:.3f} m")
    console.print(
        "[yellow]Coordinate note:[/yellow] "
        "left and right arms are shown in one shared world frame."
    )


@app.command("aggregate-workspace")
def aggregate_workspace(
    repo_id: str = typer.Argument(
        ...,
        help="Hugging Face repository ID of the LeRobot dataset.",
    ),
    urdf_path: Path = typer.Option(
        ...,
        "--urdf",
        help="Path to the TRLC-DK1 follower URDF.",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
    ),
    episode_start: int = typer.Option(
        0,
        "--episode-start",
        help="First episode index to aggregate.",
    ),
    episode_end: int = typer.Option(
        ...,
        "--episode-end",
        help="Last episode index to aggregate, inclusive.",
    ),
    episode_batch_size: int = typer.Option(
        32,
        "--episode-batch-size",
        help="Maximum number of episodes loaded in each batch.",
    ),
    voxel_size: float = typer.Option(
        0.02,
        "--voxel-size",
        help="Workspace voxel edge length in metres.",
    ),
    arm_spacing: float = typer.Option(
        MEASURED_DK1_ARM_SPACING_M,
        "--arm-spacing",
        help=(
            "Lateral distance in metres between the left and right "
            "arm bases in the shared world frame."
        ),
    ),
    output_path: Path = typer.Option(
        Path("aggregated-workspace.html"),
        "--output",
        "-o",
        help="Destination interactive HTML path.",
    ),
) -> None:
    """Aggregate a large episode range into a workspace heatmap."""
    try:
        if episode_start < 0:
            raise ValueError("Episode start must be nonnegative.")

        if episode_end < 0:
            raise ValueError("Episode end must be nonnegative.")

        if episode_end < episode_start:
            raise ValueError(
                "Episode end must be greater than or equal to episode start."
            )

        if episode_batch_size <= 0:
            raise ValueError("Episode batch size must be greater than zero.")

        if not isfinite(voxel_size) or voxel_size <= 0.0:
            raise ValueError("Voxel size must be finite and greater than zero.")

        if not isfinite(arm_spacing) or arm_spacing <= 0.0:
            raise ValueError("Arm spacing must be finite and greater than zero.")

        console.print(f"Loading metadata for [bold]{repo_id}[/bold]...")
        summary = load_dataset_summary(repo_id)

        if episode_end >= summary.total_episodes:
            raise ValueError(
                "Episode end must be less than the dataset "
                f"episode count ({summary.total_episodes})."
            )

        component_names = _state_component_names(summary)
        episodes = tuple(
            range(
                episode_start,
                episode_end + 1,
            )
        )

        console.print(f"Loading robot model from [bold]{urdf_path}[/bold]...")
        model = load_robot_model(urdf_path)

        console.print(
            "Aggregating episodes "
            f"[bold]{episode_start}-{episode_end}[/bold] "
            f"in batches of {episode_batch_size}..."
        )

        half_spacing = arm_spacing / 2.0
        arm_transforms = {
            "left": RigidTransform(
                translation_xyz=(0.0, half_spacing, 0.0),
            ),
            "right": RigidTransform(
                translation_xyz=(0.0, -half_spacing, 0.0),
            ),
        }

        aggregation = aggregate_workspace_coverages(
            repo_id,
            episodes,
            component_names=component_names,
            model=model,
            voxel_size=voxel_size,
            episode_batch_size=episode_batch_size,
            arm_transforms=arm_transforms,
            revision=summary.resolved_revision,
        )

        result = save_interactive_workspace_coverage_heatmap(
            aggregation.coverages,
            output_path,
            title=(
                f"TRLC-DK1 Episodes {episode_start}-{episode_end} "
                "Shared Workspace Heatmap"
            ),
            shared_space=True,
        )
    except Exception as error:
        console.print(f"[red]Failed to aggregate workspace:[/red] {error}")
        raise typer.Exit(code=1) from error

    console.print(
        f"Saved aggregated workspace heatmap to [bold]{result.output_path}[/bold]"
    )
    console.print(
        f"Aggregated {aggregation.num_episodes:,} episodes "
        f"across {aggregation.num_batches:,} batches."
    )
    console.print(
        f"Processed {aggregation.num_frames:,} dataset frames "
        f"and {result.num_points:,} dual-arm tool points."
    )
    console.print(f"Occupied voxels: {result.occupied_voxels:,}")
    console.print(f"Voxel size: {result.voxel_size:.3f} m")
    console.print(f"Arm base spacing: {arm_spacing:.3f} m")
    console.print(
        "[yellow]Coordinate note:[/yellow] "
        "left and right arms are shown in one shared world frame."
    )


@app.command("audit-rest-pose")
def audit_rest_pose_command(
    repo_id: str = typer.Argument(
        ...,
        help="Hugging Face repository ID of the LeRobot dataset.",
    ),
    dataset_revision: str | None = typer.Option(
        None,
        "--dataset-revision",
        help="Dataset branch, tag, or commit. Defaults to the LeRobot codebase tag.",
    ),
    episode_start: int = typer.Option(
        0,
        "--episode-start",
        help="First episode index to audit.",
    ),
    episode_end: int | None = typer.Option(
        None,
        "--episode-end",
        help="Last episode index to audit, inclusive. Defaults to the last episode.",
    ),
    episode_batch_size: int = typer.Option(
        64,
        "--episode-batch-size",
        help="Maximum number of episodes loaded in each batch.",
    ),
    rest_pose: str | None = typer.Option(
        None,
        "--rest-pose",
        help=(
            "The robot's rest pose, as one comma-separated value per state "
            "component or as name=value pairs for every joint. When omitted, "
            "the median episode start is used."
        ),
    ),
    joint_tolerance_deg: float = typer.Option(
        10.0,
        "--joint-tolerance-deg",
        help="A joint further than this from rest marks the pose as away from rest.",
    ),
    urdf_path: Path | None = typer.Option(
        None,
        "--urdf",
        help="Optional TRLC-DK1 follower URDF for tool-point distances.",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
    ),
    tool_tolerance_cm: float = typer.Option(
        3.0,
        "--tool-tolerance-cm",
        help="With --urdf, a tool point further than this from rest is also flagged.",
    ),
    output_json: Path = typer.Option(
        Path("rest-pose-audit.json"),
        "--output-json",
        help="Destination JSON report.",
    ),
    output_html: Path | None = typer.Option(
        Path("rest-pose-audit.html"),
        "--output-html",
        help="Destination HTML report.",
    ),
) -> None:
    """Find episodes that start or end away from the robot's rest pose."""
    from math import degrees, radians

    from lerobot_state_atlas.rest_pose import (
        EndpointCollector,
        audit_rest_pose,
        count_frames_near_rest,
        endpoint_tool_distances,
        estimate_rest_pose,
        group_state_components,
        parse_rest_pose,
    )
    from lerobot_state_atlas.rest_pose_report import (
        DatasetIdentity,
        save_audit_html,
        save_audit_json,
    )
    from lerobot_state_atlas.state import iter_coverage_state_batches

    try:
        if episode_start < 0:
            raise ValueError("Episode start must be nonnegative.")
        if episode_batch_size <= 0:
            raise ValueError("Episode batch size must be greater than zero.")
        if not isfinite(joint_tolerance_deg) or joint_tolerance_deg <= 0.0:
            raise ValueError("Joint tolerance must be finite and greater than zero.")
        if not isfinite(tool_tolerance_cm) or tool_tolerance_cm <= 0.0:
            raise ValueError("Tool tolerance must be finite and greater than zero.")

        console.print(f"Loading metadata for [bold]{repo_id}[/bold]...")
        summary = load_dataset_summary(repo_id, requested_revision=dataset_revision)
        last_episode = (
            summary.total_episodes - 1 if episode_end is None else episode_end
        )
        if last_episode < episode_start:
            raise ValueError(
                "Episode end must be greater than or equal to episode start."
            )
        if last_episode >= summary.total_episodes:
            raise ValueError(
                "Episode end must be less than the dataset "
                f"episode count ({summary.total_episodes})."
            )

        component_names = _state_component_names(summary)
        groups = group_state_components(component_names)
        reference = (
            None if rest_pose is None else parse_rest_pose(rest_pose, component_names)
        )
        episodes = tuple(range(episode_start, last_episode + 1))
        joint_tolerance = radians(joint_tolerance_deg)

        def batches():
            for batch in iter_coverage_state_batches(
                repo_id,
                episodes,
                episode_batch_size=episode_batch_size,
                revision=summary.resolved_revision,
            ):
                yield batch.episode_indices, batch.states

        console.print(
            f"Reading episode start and end states for {len(episodes):,} episodes..."
        )
        collector = EndpointCollector()
        for episode_indices, states in batches():
            collector.update(episode_indices, states)
        endpoints = collector.finalize()
        resolved_reference = (
            estimate_rest_pose(endpoints) if reference is None else reference
        )

        console.print("Counting frames near the rest pose...")
        near_rest = count_frames_near_rest(
            batches(),
            component_names,
            resolved_reference,
            joint_tolerance_rad=joint_tolerance,
        )

        tool_distances = None
        if urdf_path is not None:
            if {group.name for group in groups} != {"left", "right"}:
                raise ValueError(
                    "--urdf currently supports bimanual TRLC-DK1 state layouts only."
                )
            model = load_robot_model(urdf_path)
            tool_distances = endpoint_tool_distances(
                endpoints,
                resolved_reference,
                component_names,
                model,
                {
                    arm: build_trlc_dk1_joint_component_map(arm)
                    for arm in ("left", "right")
                },
            )

        audit = audit_rest_pose(
            endpoints,
            component_names,
            reference=reference,
            joint_tolerance_rad=joint_tolerance,
            tool_tolerance_m=tool_tolerance_cm / 100.0,
            tool_distances=tool_distances,
            near_rest=near_rest,
        )
        dataset = DatasetIdentity(
            repo_id=repo_id,
            resolved_revision=summary.resolved_revision,
            fps=summary.fps,
            robot_type=summary.robot_type,
        )
        save_audit_json(audit, dataset, output_json)
        if output_html is not None:
            save_audit_html(audit, dataset, output_html)
    except Exception as error:
        console.print(f"[red]Failed to audit rest pose:[/red] {error}")
        raise typer.Exit(code=1) from error

    total = audit.num_episodes
    console.print(
        f"[bold]{len(audit.flagged_start_episodes):,}[/bold] of {total:,} episodes "
        "start away from rest; "
        f"[bold]{len(audit.flagged_end_episodes):,}[/bold] end away from rest."
    )
    console.print(
        f"{near_rest.frames_near_rest:,} of {near_rest.total_frames:,} frames "
        f"({near_rest.fraction_near_rest:.2%}) are within "
        f"{joint_tolerance_deg:g}° of rest on every joint."
    )
    table = Table(title="Furthest episode starts")
    table.add_column("Episode", justify="right")
    for group in audit.groups:
        table.add_column(f"{group.name} worst joint")
    for episode in audit.flagged_start_episodes[:10]:
        table.add_row(
            str(episode.episode_index),
            *(
                f"{degrees(arm.max_joint_deviation_rad):.1f}° {arm.worst_joint}"
                for arm in episode.start
            ),
        )
    if audit.flagged_start_episodes:
        console.print(table)
    for note in audit.notes:
        console.print(f"[yellow]Note:[/yellow] {note}")
    console.print(f"Saved JSON report to [bold]{output_json}[/bold]")
    if output_html is not None:
        console.print(f"Saved HTML report to [bold]{output_html}[/bold]")


@app.command("search-segments")
def search_segments_command(
    repo_id: str = typer.Argument(
        ...,
        help="Hugging Face repository ID of the LeRobot dataset.",
    ),
    episode: int = typer.Option(
        ...,
        "--episode",
        help="Episode that contains the query segment.",
    ),
    start_s: float = typer.Option(
        ...,
        "--start-s",
        help="Query start, in seconds from the start of the episode.",
    ),
    duration_s: float = typer.Option(
        3.0,
        "--duration-s",
        help="Query length in seconds; every candidate window has this length.",
    ),
    stride_s: float = typer.Option(
        0.2,
        "--stride-s",
        help="Spacing between candidate windows. Smaller is finer and slower.",
    ),
    top_k: int = typer.Option(
        20,
        "--top-k",
        help="Number of matches to return.",
    ),
    mode: str = typer.Option(
        "absolute",
        "--mode",
        help=(
            "absolute compares positions; shape subtracts each window's mean so "
            "the same motion made in a different place still matches."
        ),
    ),
    component: list[str] = typer.Option(
        [],
        "--component",
        help=(
            "Compare only state components whose name contains this text, "
            "e.g. --component right_ or --component gripper. Repeatable."
        ),
    ),
    one_per_episode: bool = typer.Option(
        False,
        "--one-per-episode",
        help="Return at most one match per episode.",
    ),
    dataset_revision: str | None = typer.Option(
        None,
        "--dataset-revision",
        help="Dataset branch, tag, or commit. Defaults to the LeRobot codebase tag.",
    ),
    output_json: Path | None = typer.Option(
        None,
        "--output-json",
        help="Optional JSON file with the query, settings and matches.",
    ),
    output_csv: Path | None = typer.Option(
        None,
        "--output-csv",
        help="Optional CSV of matches (episode_index,start_s,end_s,distance).",
    ),
) -> None:
    """Find stretches of motion that resemble a chosen segment of an episode."""
    import torch

    from lerobot_state_atlas.segment_search import (
        EpisodeStates,
        SearchSettings,
        build_segment_index,
        query_features,
        search_segments,
        select_components,
    )
    from lerobot_state_atlas.state import iter_coverage_state_batches

    try:
        if top_k < 1:
            raise ValueError("--top-k must be at least one.")
        console.print(f"Loading metadata for [bold]{repo_id}[/bold]...")
        summary = load_dataset_summary(repo_id, requested_revision=dataset_revision)
        if not 0 <= episode < summary.total_episodes:
            raise ValueError(
                f"Episode must be between 0 and {summary.total_episodes - 1}."
            )
        component_names = _state_component_names(summary)
        settings = SearchSettings.from_seconds(
            summary.fps,
            duration_s=duration_s,
            stride_s=stride_s,
            mode=mode,
            component_indices=select_components(component_names, component),
        )
        start_frame = round(start_s * summary.fps)

        console.print(f"Loading states for {summary.total_episodes:,} episodes...")
        episode_rows: list[torch.Tensor] = []
        state_rows: list[torch.Tensor] = []
        for batch in iter_coverage_state_batches(
            repo_id,
            tuple(range(summary.total_episodes)),
            episode_batch_size=summary.total_episodes,
            revision=summary.resolved_revision,
        ):
            episode_rows.append(batch.episode_indices)
            state_rows.append(batch.states)
        data = EpisodeStates(
            episode_indices=torch.cat(episode_rows),
            states=torch.cat(state_rows),
            fps=summary.fps,
        )

        index = build_segment_index(data, settings)
        query = query_features(data, index, episode, start_frame)
        matches = search_segments(
            index,
            query,
            top_k=top_k,
            exclude=(episode, start_frame),
            one_per_episode=one_per_episode,
        )
    except Exception as error:
        console.print(f"[red]Failed to search segments:[/red] {error}")
        raise typer.Exit(code=1) from error

    compared = [component_names[i] for i in index.component_indices]
    console.print(
        f"Compared {index.num_windows:,} windows of {duration_s:g} s "
        f"on {len(compared)} state components ({settings.mode} mode)."
    )
    table = Table(
        title=(
            f"Closest to episode {episode}, "
            f"{start_frame / summary.fps:.2f}–"
            f"{(start_frame + settings.window_frames) / summary.fps:.2f} s"
        )
    )
    table.add_column("Rank", justify="right")
    table.add_column("Episode", justify="right")
    table.add_column("Start s", justify="right")
    table.add_column("End s", justify="right")
    table.add_column("Distance", justify="right")
    for rank, match in enumerate(matches, start=1):
        table.add_row(
            str(rank),
            str(match.episode_index),
            f"{match.start_s(summary.fps):.2f}",
            f"{match.end_s(summary.fps):.2f}",
            f"{match.distance:.3f}",
        )
    console.print(table)
    console.print(
        "Distance is the RMS difference in dataset standard deviations; "
        "0 means identical."
    )

    rows = [
        {
            "episodeIndex": match.episode_index,
            "startS": round(match.start_s(summary.fps), 4),
            "endS": round(match.end_s(summary.fps), 4),
            "distance": round(match.distance, 6),
        }
        for match in matches
    ]
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(
            json.dumps(
                {
                    "dataset": {
                        "repositoryId": repo_id,
                        "resolvedRevision": summary.resolved_revision,
                        "fps": summary.fps,
                    },
                    "query": {
                        "episodeIndex": episode,
                        "startS": round(start_frame / summary.fps, 4),
                        "endS": round(
                            (start_frame + settings.window_frames) / summary.fps, 4
                        ),
                    },
                    "settings": {
                        "windowFrames": settings.window_frames,
                        "strideFrames": settings.stride_frames,
                        "samples": settings.samples,
                        "mode": settings.mode,
                        "components": compared,
                    },
                    "matches": rows,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        console.print(f"Saved JSON to [bold]{output_json}[/bold]")
    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        lines = ["episode_index,start_s,end_s,distance"] + [
            f"{r['episodeIndex']},{r['startS']},{r['endS']},{r['distance']}"
            for r in rows
        ]
        output_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
        console.print(f"Saved CSV to [bold]{output_csv}[/bold]")


def _episode_video_inputs(
    metadata_path: Path | None,
    media_root: Path | None,
) -> tuple[dict | None, dict[str, Path] | None]:
    if (metadata_path is None) != (media_root is None):
        raise ValueError(
            "--episode-video-metadata and --episode-video-media-root "
            "must be provided together."
        )

    if metadata_path is None or media_root is None:
        return None, None

    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("Episode-video metadata must be valid JSON.") from error

    if not isinstance(payload, dict):
        raise ValueError("Episode-video metadata must be a JSON object.")

    try:
        sources = [
            source for episode in payload["episodes"] for source in episode["videos"]
        ]
    except (KeyError, TypeError) as error:
        raise ValueError(
            "Episode-video metadata must contain episode video sources."
        ) from error

    media: dict[str, Path] = {}
    for source in sources:
        if not isinstance(source, dict) or not isinstance(
            source.get("filename"),
            str,
        ):
            raise ValueError("Each episode-video source must contain a filename.")

        filename = source["filename"]
        relative = PurePosixPath(filename)
        if (
            "\\" in filename
            or "://" in filename
            or filename.startswith("//")
            or relative.is_absolute()
            or not relative.parts
            or any(part in {"", ".", ".."} for part in relative.parts)
            or relative.as_posix() != filename
        ):
            raise ValueError(
                "Episode-video filenames must be safe bundle-relative POSIX paths."
            )

        if filename in media:
            raise ValueError("Episode-video media filenames must be unique.")

        media[filename] = media_root.joinpath(*relative.parts)

    return payload, media


@app.command("export-browser-data")
def export_browser_data_command(
    repo_id: str = typer.Argument(
        ...,
        help="Hugging Face repository ID of the LeRobot dataset.",
    ),
    urdf_path: Path = typer.Option(
        ...,
        "--urdf",
        help="Path to the pinned TRLC-DK1 follower URDF.",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
    ),
    urdf_upstream_identity_path: Path = typer.Option(
        ...,
        "--urdf-upstream-identity",
        help="Text file containing the pinned upstream URDF commit identity.",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
    ),
    dataset_revision: str | None = typer.Option(
        None,
        "--dataset-revision",
        help=(
            "Dataset tag, branch, or commit to resolve before export. "
            "Defaults to LeRobot's normal codebase-version ref."
        ),
    ),
    episode_start: int = typer.Option(
        0,
        "--episode-start",
        help="First coverage episode index.",
    ),
    episode_end: int = typer.Option(
        ...,
        "--episode-end",
        help="Last coverage episode index, inclusive.",
    ),
    trajectory_episode: list[int] = typer.Option(
        [],
        "--trajectory-episode",
        help="Episode to include in the optional trajectory payload. Repeatable.",
    ),
    episode_video_metadata_path: Path | None = typer.Option(
        None,
        "--episode-video-metadata",
        help=(
            "Optional v1.2 episode-video metadata JSON. Requires "
            "--episode-video-media-root."
        ),
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
    ),
    episode_video_media_root: Path | None = typer.Option(
        None,
        "--episode-video-media-root",
        help=(
            "Directory containing MP4 paths declared by the optional "
            "episode-video metadata."
        ),
        exists=True,
        file_okay=False,
        dir_okay=True,
        readable=True,
        resolve_path=True,
    ),
    episode_batch_size: int = typer.Option(
        32,
        "--episode-batch-size",
        help="Maximum number of coverage episodes loaded per batch.",
    ),
    voxel_size: float = typer.Option(
        0.02,
        "--voxel-size",
        help="Workspace voxel edge length in metres.",
    ),
    arm_spacing: float = typer.Option(
        MEASURED_DK1_ARM_SPACING_M,
        "--arm-spacing",
        help="Provisional lateral distance between arm bases in metres.",
    ),
    bundle_id: str = typer.Option(
        ...,
        "--bundle-id",
        help="Stable identifier for this browser-data bundle.",
    ),
    output_path: Path = typer.Option(
        ...,
        "--output",
        "-o",
        help="Destination browser-data directory.",
    ),
    measurement_report_path: Path | None = typer.Option(
        None,
        "--measurement-report",
        help=(
            "Write machine-dependent export timings and scale measurements to "
            "an atomic JSON report outside the browser-data bundle."
        ),
        file_okay=True,
        dir_okay=False,
        resolve_path=True,
    ),
) -> None:
    """Export deterministic, versioned data for the browser viewer."""
    try:
        if episode_start < 0:
            raise ValueError("Episode start must be nonnegative.")
        if episode_end < episode_start:
            raise ValueError(
                "Episode end must be greater than or equal to episode start."
            )
        if episode_batch_size <= 0:
            raise ValueError("Episode batch size must be greater than zero.")
        if not isfinite(voxel_size) or voxel_size <= 0:
            raise ValueError("Voxel size must be finite and greater than zero.")
        if not isfinite(arm_spacing) or arm_spacing <= 0:
            raise ValueError("Arm spacing must be finite and greater than zero.")
        if any(value < 0 for value in trajectory_episode):
            raise ValueError("Trajectory episode indices must be nonnegative.")
        if len(set(trajectory_episode)) != len(trajectory_episode):
            raise ValueError("Trajectory episode indices must be unique.")
        if measurement_report_path is not None:
            validate_measurement_report_path(measurement_report_path, output_path)

        episode_video_payload, episode_video_media = _episode_video_inputs(
            episode_video_metadata_path,
            episode_video_media_root,
        )

        upstream_identity = urdf_upstream_identity_path.read_text(
            encoding="utf-8"
        ).strip()
        if not upstream_identity:
            raise ValueError("URDF upstream identity must not be empty.")

        measurement: ExportMeasurementSession | None = None
        if measurement_report_path is not None:
            cumulative_episodes = 0

            def report_progress(batch: CoverageBatchMeasurement) -> None:
                nonlocal cumulative_episodes
                cumulative_episodes += len(batch.episode_ids)
                occupied_entries = sum(
                    value.occupied_entries for value in batch.arms.values()
                )
                csr_incidence = sum(
                    value.csr_incidence for value in batch.arms.values()
                )
                console.print(
                    "Measured coverage batch "
                    f"[bold]{batch.batch_index}[/bold]: "
                    f"{cumulative_episodes:,} episodes, "
                    f"{batch.cumulative_frame_count:,} frames, "
                    f"{occupied_entries:,} occupied entries, "
                    f"{csr_incidence:,} CSR incidences, "
                    f"{batch.elapsed_seconds:.3f} s."
                )

            measurement = ExportMeasurementSession(
                progress_callback=report_progress,
            )

        export_kwargs = {
            "urdf_path": urdf_path,
            "episodes": tuple(range(episode_start, episode_end + 1)),
            "trajectory_episodes": tuple(sorted(trajectory_episode)),
            "episode_batch_size": episode_batch_size,
            "voxel_size": voxel_size,
            "arm_spacing": arm_spacing,
            "output_path": output_path,
            "bundle_id": bundle_id,
            "urdf_upstream_identity": upstream_identity,
            "repository_path": Path.cwd(),
            "dataset_revision": dataset_revision,
            "episode_video_payload": episode_video_payload,
            "episode_video_media": episode_video_media,
        }
        result = export_browser_data(
            repo_id,
            **export_kwargs,
            **({} if measurement is None else {"measurement": measurement}),
        )
        if measurement_report_path is not None and measurement is not None:
            try:
                measurement.write_report(measurement_report_path)
            except Exception as error:
                raise ValueError(
                    "Browser-data bundle was installed, but the measurement report "
                    "could not be written."
                ) from error
    except Exception as error:
        console.print(f"[red]Failed to export browser data:[/red] {error}")
        raise typer.Exit(code=1) from error

    console.print(f"Exported browser data to [bold]{result.output_path}[/bold]")
    console.print(f"Dataset frames: {result.dataset_frame_count:,}")
    console.print(f"Dual-arm tool-point visits: {result.tool_point_visit_count:,}")
    console.print(f"Arm-specific voxel entries: {result.arm_voxel_entry_count:,}")
    console.print(f"Unique shared grid cells: {result.unique_shared_grid_cell_count:,}")


@app.command("validate-browser-data")
def validate_browser_data_command(
    path: Path = typer.Argument(
        ...,
        help="Browser-data bundle directory.",
        exists=True,
        file_okay=False,
        dir_okay=True,
        readable=True,
        resolve_path=True,
    ),
) -> None:
    """Validate a browser-data v1 bundle and its checksums."""
    try:
        manifest = validate_browser_data(path)
    except Exception as error:
        console.print(f"[red]Invalid browser data:[/red] {error}")
        raise typer.Exit(code=1) from error

    console.print(
        f"Valid browser-data bundle [bold]{manifest['bundleId']}[/bold] "
        f"(schema {manifest['schema']['major']}."
        f"{manifest['schema']['minor']})."
    )


@app.command("validate-checkpoint-comparison")
def validate_checkpoint_comparison_command(
    path: Path = typer.Argument(
        ...,
        help="Checkpoint-comparison v1 bundle directory.",
        exists=True,
        file_okay=False,
        dir_okay=True,
        readable=True,
        resolve_path=True,
    ),
) -> None:
    """Validate a checkpoint-comparison v1 bundle and payload checksum."""
    try:
        manifest = validate_checkpoint_comparison(path)
    except Exception as error:
        console.print(f"[red]Invalid checkpoint comparison:[/red] {error}")
        raise typer.Exit(code=1) from error

    console.print(
        f"Valid checkpoint-comparison bundle [bold]{manifest['bundleId']}[/bold] "
        f"(schema {manifest['schema']['major']}.{manifest['schema']['minor']})."
    )


def main() -> None:
    """Run the command-line application."""
    app()
