"""JSON and HTML output for the rest-pose audit."""

from dataclasses import dataclass
import html
import json
import math
from pathlib import Path
from typing import Any

from lerobot_state_atlas.rest_pose import (
    REFERENCE_ESTIMATED,
    ArmDeviation,
    EpisodeAudit,
    RestPoseAudit,
)


REPORT_SCHEMA = "lerobot-state-atlas.rest-pose-audit"
REPORT_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class DatasetIdentity:
    """Where the audited frames came from."""

    repo_id: str
    resolved_revision: str | None
    fps: float | None
    robot_type: str | None


def _round(value: float, digits: int = 6) -> float:
    return float(round(value, digits))


def _arm_dict(arm: ArmDeviation) -> dict[str, Any]:
    return {
        "arm": arm.arm,
        "maxJointDeviationRad": _round(arm.max_joint_deviation_rad),
        "maxJointDeviationDeg": _round(math.degrees(arm.max_joint_deviation_rad), 3),
        "worstJoint": arm.worst_joint,
        "toolDistanceM": None
        if arm.tool_distance_m is None
        else _round(arm.tool_distance_m),
    }


def _episode_dict(episode: EpisodeAudit) -> dict[str, Any]:
    return {
        "episodeIndex": episode.episode_index,
        "numFrames": episode.num_frames,
        "startFlagged": episode.start_flagged,
        "endFlagged": episode.end_flagged,
        "start": [_arm_dict(arm) for arm in episode.start],
        "end": [_arm_dict(arm) for arm in episode.end],
    }


def audit_to_dict(audit: RestPoseAudit, dataset: DatasetIdentity) -> dict[str, Any]:
    """Return a deterministic JSON-ready representation of an audit."""
    near_rest = None
    if audit.near_rest is not None:
        near_rest = {
            "framesNearRest": audit.near_rest.frames_near_rest,
            "totalFrames": audit.near_rest.total_frames,
            "fractionNearRest": _round(audit.near_rest.fraction_near_rest),
            "episodesVisitingRest": audit.near_rest.episodes_visiting_rest,
        }
    return {
        "schema": {"name": REPORT_SCHEMA, "version": REPORT_SCHEMA_VERSION},
        "dataset": {
            "repositoryId": dataset.repo_id,
            "resolvedRevision": dataset.resolved_revision,
            "fps": dataset.fps,
            "robotType": dataset.robot_type,
        },
        "parameters": {
            "jointToleranceRad": _round(audit.joint_tolerance_rad),
            "jointToleranceDeg": _round(math.degrees(audit.joint_tolerance_rad), 3),
            "toolToleranceM": _round(audit.tool_tolerance_m),
            "toolDistancesAvailable": audit.tool_distances_available,
        },
        "restPose": {
            "source": audit.reference_source,
            "components": {
                name: _round(float(value))
                for name, value in zip(
                    audit.component_names, audit.reference.tolist(), strict=True
                )
            },
        },
        "summary": {
            "episodes": audit.num_episodes,
            "startsAwayFromRest": len(audit.flagged_start_episodes),
            "endsAwayFromRest": len(audit.flagged_end_episodes),
            "nearRest": near_rest,
        },
        "notes": list(audit.notes),
        "episodes": [_episode_dict(episode) for episode in audit.episodes],
    }


def save_audit_json(
    audit: RestPoseAudit, dataset: DatasetIdentity, output_path: Path
) -> Path:
    """Write the audit as deterministic JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = audit_to_dict(audit, dataset)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return output_path


def _percent(part: int, whole: int) -> str:
    if whole == 0:
        return "0%"
    return f"{100.0 * part / whole:.1f}%"


def _flag_rows(
    episodes: tuple[EpisodeAudit, ...], *, at_start: bool, limit: int
) -> str:
    rows: list[str] = []
    for episode in episodes[:limit]:
        arms = episode.start if at_start else episode.end
        cells = []
        for arm in arms:
            text = (
                f"{math.degrees(arm.max_joint_deviation_rad):.1f}° "
                f"({html.escape(arm.worst_joint)})"
            )
            if arm.tool_distance_m is not None:
                text += f", {100.0 * arm.tool_distance_m:.1f} cm"
            cells.append(f"<td>{text}</td>")
        rows.append(
            f"<tr><td>{episode.episode_index}</td>"
            f"<td>{episode.num_frames}</td>{''.join(cells)}</tr>"
        )
    return "".join(rows)


def _flag_table(
    audit: RestPoseAudit, episodes: tuple[EpisodeAudit, ...], *, at_start: bool
) -> str:
    limit = 50
    if not episodes:
        return "<p>None.</p>"
    headers = "".join(
        f"<th>{html.escape(group.name)} arm: worst joint"
        + (", tool distance" if audit.tool_distances_available else "")
        + "</th>"
        for group in audit.groups
    )
    more = ""
    if len(episodes) > limit:
        more = (
            f"<p class='note'>Showing the {limit} furthest of {len(episodes)}. "
            "The JSON report lists every episode.</p>"
        )
    return (
        "<table><thead><tr><th>Episode</th><th>Frames</th>"
        f"{headers}</tr></thead><tbody>"
        f"{_flag_rows(episodes, at_start=at_start, limit=limit)}</tbody></table>{more}"
    )


def _histogram(audit: RestPoseAudit) -> str:
    import plotly.graph_objects as go

    figure = go.Figure()
    for label, getter in (
        ("Episode start", lambda e: e.worst_start_joint_deviation_rad),
        ("Episode end", lambda e: e.worst_end_joint_deviation_rad),
    ):
        figure.add_trace(
            go.Histogram(
                x=[math.degrees(getter(episode)) for episode in audit.episodes],
                name=label,
                opacity=0.65,
                nbinsx=60,
            )
        )
    tolerance = math.degrees(audit.joint_tolerance_rad)
    figure.add_vline(
        x=tolerance,
        line_dash="dash",
        annotation_text=f"tolerance {tolerance:.0f}°",
    )
    figure.update_layout(
        barmode="overlay",
        xaxis_title="Largest joint deviation from rest, either arm (degrees)",
        yaxis_title="Episodes",
        height=380,
        margin={"l": 50, "r": 20, "t": 30, "b": 50},
        legend={"orientation": "h", "y": 1.12},
    )
    return figure.to_html(full_html=False, include_plotlyjs=True)


def save_audit_html(
    audit: RestPoseAudit, dataset: DatasetIdentity, output_path: Path
) -> Path:
    """Write a self-contained one-page HTML report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = audit.num_episodes
    starts = len(audit.flagged_start_episodes)
    ends = len(audit.flagged_end_episodes)
    tolerance = f"{math.degrees(audit.joint_tolerance_rad):.0f}°"
    if audit.tool_distances_available:
        tolerance += f" or {100.0 * audit.tool_tolerance_m:.0f} cm at the tool"

    near_rest_line = ""
    if audit.near_rest is not None:
        near = audit.near_rest
        near_rest_line = (
            f"<li><b>{near.frames_near_rest:,}</b> of {near.total_frames:,} frames "
            f"({near.fraction_near_rest:.2%}) have both arms within {tolerance} "
            f"of rest, and {near.episodes_visiting_rest:,} of {total:,} episodes "
            "pass through rest at least once.</li>"
        )

    source_note = (
        "estimated from the median episode start"
        if audit.reference_source == REFERENCE_ESTIMATED
        else "supplied by the user"
    )
    rest_rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{value:.4f}</td></tr>"
        for name, value in zip(
            audit.component_names, audit.reference.tolist(), strict=True
        )
    )
    revision = html.escape(dataset.resolved_revision or "unpinned")
    title = f"Rest-pose audit: {html.escape(dataset.repo_id)}"

    document = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body {{ font: 15px/1.5 system-ui, sans-serif; max-width: 980px; margin: 2rem auto;
  padding: 0 1rem; color: #1d2329; }}
h1 {{ font-size: 1.5rem; margin-bottom: .25rem; }}
h2 {{ font-size: 1.15rem; margin-top: 2rem; }}
.meta, .note {{ color: #5b6570; font-size: .9rem; }}
table {{ border-collapse: collapse; width: 100%; font-size: .9rem; }}
th, td {{ border-bottom: 1px solid #e3e6ea; padding: .35rem .5rem; text-align: left; }}
th {{ background: #f5f7f9; }}
details {{ margin-top: 1rem; }}
</style></head><body>
<h1>{title}</h1>
<p class="meta">Revision {revision} · {total:,} episodes · tolerance {tolerance}</p>
<h2>Summary</h2>
<ul>
<li><b>{starts:,}</b> of {total:,} episodes ({_percent(starts, total)}) start away
from rest.</li>
<li><b>{ends:,}</b> of {total:,} episodes ({_percent(ends, total)}) end away
from rest.</li>
{near_rest_line}
</ul>
<p class="note">A policy deployed from rest relies on demonstrations that begin
there. Episodes that start elsewhere teach it a different opening, and a small
share of frames near rest leaves it little to go on at that pose.</p>
<h2>Deviation from rest</h2>
{_histogram(audit)}
<h2>Episodes that start away from rest</h2>
{_flag_table(audit, audit.flagged_start_episodes, at_start=True)}
<h2>Episodes that end away from rest</h2>
{_flag_table(audit, audit.flagged_end_episodes, at_start=False)}
<details><summary>Rest pose used ({source_note})</summary>
<table><thead><tr><th>Component</th><th>Value</th></tr></thead>
<tbody>{rest_rows}</tbody></table></details>
<p class="note">Joint deviations exclude grippers. Tool distances are measured
in each arm's own base frame. {" ".join(html.escape(n) for n in audit.notes)}</p>
</body></html>
"""
    output_path.write_text(document, encoding="utf-8")
    return output_path
