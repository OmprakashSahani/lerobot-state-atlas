"""Stage real inputs and run the Base vs Fine-tuned PI05 comparison.

Built for a Hugging Face Job on a CUDA GPU: downloads the pinned dataset
revision, both pinned checkpoints, the fine-tuned processors, the PaliGemma
tokenizer (gated; needs HF_TOKEN) and the pinned TRLC-DK1 URDF, builds a real
three-camera observation with its recorded 50-step action chunk, writes the
runner manifest, then runs ``run-checkpoint-comparison`` (preflight first).
The resulting run directory is printed as a gzip+base64 payload.

Set FAKE_ASSETS=1 to exercise manifest building locally with stand-in files.
"""

import base64
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

FAKE = os.environ.get("FAKE_ASSETS") == "1"
WORK = Path(os.environ.get("WORK_DIR", "/work")).resolve()
DATASET = "DreamMachines/actuator_unboxing_4h_diverse"
DATASET_REV = "e973df866c80f52884cc68355579043cab828e78"
BASE = "lerobot/pi05_base"
BASE_REV = "b211f3d44c36b6acfcf7ae94a64e8e96f75a64ba"
FT = "DreamMachines/actuator_unboxing_4h_diverse_fullft_bs256"
FT_REV = "6c50dbbccd576e4e384ed51a8244272aab5f3c62"
URDF_COMMIT = "12f5368aefd0381461f2c7ffbb5611b4e8c90de9"
CAMERAS = ("left_wrist", "right_wrist", "top")
GB = 1024**3
EPISODE_START = int(os.environ.get("EPISODE", "7"))
FRAME = int(os.environ.get("FRAME", "150"))


def log(*args):
    print(*args, flush=True)


def identity(path: Path) -> dict:
    data = path.read_bytes()
    return {"byteCount": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def rel(path: Path) -> str:
    return path.relative_to(WORK).as_posix()


def file_input(path: Path) -> dict:
    return {"path": rel(path), **identity(path)}


def tokenizer_identity(directory: Path) -> str:
    files = sorted(p for p in directory.rglob("*") if p.is_file())
    document = [
        {"path": p.relative_to(directory).as_posix(), **identity(p)} for p in files
    ]
    encoded = (
        json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def download(repo, filename, revision, repo_type="model"):
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo,
            filename,
            revision=revision,
            repo_type=repo_type,
            local_dir=WORK / "hub" / repo.replace("/", "__"),
        )
    )


def stage_assets():
    if FAKE:
        fake = WORK / "hub"
        fake.mkdir(parents=True, exist_ok=True)
        names = {
            "base": "base.safetensors",
            "ft": "ft.safetensors",
            "config": "config.json",
            "pre": "policy_preprocessor.json",
            "pre_state": "policy_preprocessor_step_3_normalizer_processor.safetensors",
            "post": "policy_postprocessor.json",
            "post_state": "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
        }
        out = {}
        for key, name in names.items():
            path = fake / name
            real = (
                Path(__file__).parent
                / "real_small"
                / {
                    "config": "config.json",
                    "pre": "preproc.json",
                    "post": "postproc.json",
                }.get(key, "")
            )
            if key in ("config", "pre", "post") and real.is_file():
                path.write_bytes(real.read_bytes())
            else:
                path.write_bytes(b"{}" if name.endswith(".json") else b"x" * 16)
            out[key] = path
        tok = WORK / "tokenizer"
        tok.mkdir(exist_ok=True)
        for name in ("tokenizer_config.json", "tokenizer.json"):
            (tok / name).write_text("{}")
        out["tokenizer"] = tok
        urdf = WORK / "TRLC-DK1-Follower.urdf"
        urdf.write_text("<robot name='fake'/>")
        out["urdf"] = urdf
        return out

    from huggingface_hub import snapshot_download
    import urllib.request

    tok = WORK / "tokenizer"
    log("downloading tokenizer (gated)")
    snapshot_download(
        "google/paligemma-3b-pt-224",
        local_dir=tok,
        allow_patterns=[
            "tokenizer.json",
            "tokenizer.model",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
        ],
    )
    cache = tok / ".cache"
    if cache.exists():
        import shutil

        shutil.rmtree(cache)
    log("tokenizer files", sorted(p.name for p in tok.iterdir()))
    log("downloading checkpoints")
    out = {
        "base": download(BASE, "model.safetensors", BASE_REV),
        "ft": download(FT, "model.safetensors", FT_REV),
        "config": download(FT, "config.json", FT_REV),
        "pre": download(FT, "policy_preprocessor.json", FT_REV),
        "pre_state": download(
            FT, "policy_preprocessor_step_3_normalizer_processor.safetensors", FT_REV
        ),
        "post": download(FT, "policy_postprocessor.json", FT_REV),
        "post_state": download(
            FT, "policy_postprocessor_step_0_unnormalizer_processor.safetensors", FT_REV
        ),
    }
    out["tokenizer"] = tok
    urdf = WORK / "TRLC-DK1-Follower.urdf"
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/robot-learning-co/trlc-dk1/"
        f"{URDF_COMMIT}/urdf/follower/TRLC-DK1-Follower.urdf",
        urdf,
    )
    out["urdf"] = urdf
    return out


def build_observation():
    from PIL import Image

    obs_dir = WORK / "observation"
    (obs_dir / "images").mkdir(parents=True, exist_ok=True)
    if FAKE:
        episode, frame, ts, task = EPISODE_START, FRAME, FRAME / 50, "fake task"
        state = np.zeros(14, dtype=np.float32)
        actions = np.zeros((50, 14), dtype=np.float32)
        images = [Image.new("RGB", (224, 224), (i * 40, 0, 0)) for i in range(3)]
    else:
        import av
        import pandas as pd
        from huggingface_hub import snapshot_download

        root = Path(
            snapshot_download(
                DATASET,
                repo_type="dataset",
                revision=DATASET_REV,
                allow_patterns=["meta/*", "meta/**", "data/**"],
            )
        )
        info = json.loads((root / "meta/info.json").read_text())
        episodes = pd.concat(
            pd.read_parquet(p)
            for p in sorted((root / "meta/episodes").rglob("*.parquet"))
        ).set_index("episode_index")
        episode = next(
            e
            for e in episodes.index
            if e >= EPISODE_START and episodes.loc[e, "length"] >= FRAME + 60
        )
        row = episodes.loc[episode]
        tasks = pd.read_parquet(root / "meta/tasks.parquet")
        data = pd.concat(
            pd.read_parquet(p) for p in sorted((root / "data").rglob("*.parquet"))
        )
        ep = data[data.episode_index == episode].sort_values("frame_index")
        current = ep[ep.frame_index == FRAME].iloc[0]
        frame = int(current.frame_index)
        ts = float(current.timestamp)
        task_index = int(current.task_index)
        task = (
            tasks.index[tasks.task_index == task_index][0]
            if "task_index" in tasks.columns
            else str(tasks.iloc[task_index, 0])
        )
        state = np.asarray(current["observation.state"], dtype=np.float32)
        window = ep[(ep.frame_index >= frame) & (ep.frame_index < frame + 50)]
        actions = np.stack(window["action"].to_numpy()).astype(np.float32)
        images = []
        for camera in CAMERAS:
            key = f"observation.images.{camera}"
            chunk = int(row[f"videos/{key}/chunk_index"])
            file = int(row[f"videos/{key}/file_index"])
            offset = float(row[f"videos/{key}/from_timestamp"])
            rel_path = info["video_path"].format(
                video_key=key, chunk_index=chunk, file_index=file
            )
            video = (
                Path(
                    snapshot_download(
                        DATASET,
                        repo_type="dataset",
                        revision=DATASET_REV,
                        allow_patterns=[rel_path],
                    )
                )
                / rel_path
            )
            target = offset + ts
            best = None
            with av.open(str(video)) as container:
                stream = container.streams.video[0]
                container.seek(
                    int(max(0.0, target - 1.0) / stream.time_base), stream=stream
                )
                for decoded in container.decode(stream):
                    t = float(decoded.pts * stream.time_base)
                    if best is None or abs(t - target) < abs(best[0] - target):
                        best = (t, decoded.to_image().convert("RGB"))
                    if t > target + 0.1:
                        break
            log("camera", camera, "target", round(target, 3), "got", round(best[0], 3))
            images.append(best[1].resize((224, 224)))
        if len(actions) != 50:
            raise SystemExit(
                f"Episode {episode} has only {len(actions)} actions after frame {frame}."
            )

    cameras = []
    for camera, image in zip(CAMERAS, images, strict=True):
        path = obs_dir / "images" / f"{camera}.png"
        image.save(path, format="PNG")
        cameras.append(
            {
                "featureName": f"observation.images.{camera}",
                "filename": f"images/{camera}.png",
                "width": 224,
                "height": 224,
                "channels": 3,
                **identity(path),
            }
        )
    names = (
        [f"left_joint_{i}.pos" for i in range(1, 7)]
        + ["left_gripper.pos"]
        + [f"right_joint_{i}.pos" for i in range(1, 7)]
        + ["right_gripper.pos"]
    )
    document = {
        "schema": {
            "name": "lerobot-state-atlas.checkpoint-observation",
            "major": 1,
            "minor": 0,
        },
        "observationId": f"actuator-unboxing-e973-ep{episode}-f{frame}",
        "dataset": {
            "repoId": DATASET,
            "revision": DATASET_REV,
            "episodeIndex": int(episode),
            "frameIndex": frame,
            "timestampSeconds": round(ts, 6),
            "fps": 50.0,
            "task": task,
        },
        "prompt": task,
        "state": {
            "featureName": "observation.state",
            "dtype": "float32",
            "componentNames": names,
            "values": [float(v) for v in state],
        },
        "cameras": cameras,
        "recordedGroundTruth": {
            "available": True,
            "componentNames": names,
            "actions": [[float(v) for v in row] for row in actions],
            "relativeTimesSeconds": [step / 50 for step in range(50)],
            "frameIndices": list(range(frame, frame + 50)),
        },
    }
    path = obs_dir / "observation.json"
    path.write_text(json.dumps(document, indent=1))
    log("observation", document["observationId"], "task", repr(task))
    return path


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    observation = build_observation()
    assets = stage_assets()
    for key in ("base", "ft"):
        log(key, "checkpoint bytes", assets[key].stat().st_size)
    half = 0.685 / 2
    manifest = {
        "schema": {
            "name": "lerobot-state-atlas.checkpoint-comparison-runner",
            "major": 1,
            "minor": 0,
        },
        "dataset": {"repositoryId": DATASET, "revision": DATASET_REV},
        "observationManifest": file_input(observation),
        "checkpoints": {
            "base": {
                "repositoryId": BASE,
                "revision": BASE_REV,
                **file_input(assets["base"]),
            },
            "fineTuned": {
                "repositoryId": FT,
                "revision": FT_REV,
                **file_input(assets["ft"]),
            },
        },
        "configuration": file_input(assets["config"]),
        "processors": {
            "preprocessorConfig": file_input(assets["pre"]),
            "preprocessorState": file_input(assets["pre_state"]),
            "postprocessorConfig": file_input(assets["post"]),
            "postprocessorState": file_input(assets["post_state"]),
            "tokenizerDirectory": {
                "path": rel(assets["tokenizer"]),
                "identitySha256": tokenizer_identity(assets["tokenizer"]),
            },
        },
        "robot": {
            "urdfPath": rel(assets["urdf"]),
            "urdfByteCount": identity(assets["urdf"])["byteCount"],
            "urdfSha256": identity(assets["urdf"])["sha256"],
            "upstreamRevisionIdentity": URDF_COMMIT,
            "leftArmTransform": {
                "translationXyz": [0.0, half, 0.0],
                "rotationRpy": [0.0, 0.0, 0.0],
            },
            "rightArmTransform": {
                "translationXyz": [0.0, -half, 0.0],
                "rotationRpy": [0.0, 0.0, 0.0],
            },
            "calibratedArmTransforms": False,
        },
        "runtime": {
            "device": "cuda:0",
            "modelDtype": "bfloat16",
            "noiseDtype": "float32",
            "noiseSeed": 0,
            "numInferenceSteps": 10,
            "minimumFreeVramBytes": 12 * GB,
            "minimumAvailableRamBytes": 20 * GB,
            "minimumFreeDiskBytes": 18 * GB,
        },
        "projection": {
            "mode": "available",
            "jointLimitPolicy": "allow-with-recorded-violations",
            "unavailableReason": None,
            "acknowledgeUncalibratedArmTransforms": True,
            "acknowledgeRecordedLimitViolations": True,
        },
        "output": {
            "runDirectory": "run",
            "bundleId": "real-pi05-v1",
            "replaceExisting": False,
        },
    }
    runner = WORK / "runner.json"
    runner.write_text(json.dumps(manifest, indent=1))
    log("runner manifest written")

    if FAKE:
        from lerobot_state_atlas.checkpoint_comparison.runner_manifest import (
            load_checkpoint_comparison_runner_manifest,
        )

        loaded = load_checkpoint_comparison_runner_manifest(runner)
        log("manifest parsed OK:", loaded.observation_manifest.path)
        from lerobot_state_atlas.checkpoint_comparison.observation import (
            load_checkpoint_observation,
        )

        obs = load_checkpoint_observation(observation)
        log(
            "observation parsed OK:",
            obs.observation_id if hasattr(obs, "observation_id") else obs,
        )
        result = subprocess.run(
            [
                "lerobot-state-atlas",
                "run-checkpoint-comparison",
                str(runner),
                "--preflight-only",
                "--json",
            ],
            capture_output=True,
            text=True,
        )
        log(
            "preflight exit",
            result.returncode,
            result.stdout[-3000:],
            result.stderr[-2000:],
        )
        return

    for args in (["--preflight-only", "--json"], ["--json"]):
        result = subprocess.run(
            ["lerobot-state-atlas", "run-checkpoint-comparison", str(runner), *args],
            capture_output=True,
            text=True,
        )
        log("== run-checkpoint-comparison", *args, "exit", result.returncode)
        log(result.stdout[-12000:])
        log(result.stderr[-12000:])
        if result.returncode != 0:
            sys.exit(result.returncode)

    buffer = io.BytesIO()
    import tarfile

    with tarfile.open(fileobj=buffer, mode="w") as tar:
        tar.add(WORK / "run", arcname="run")
        tar.add(WORK / "observation", arcname="observation")
        tar.add(runner, arcname="runner.json")
    payload = base64.b64encode(gzip.compress(buffer.getvalue(), 9)).decode()
    log("PAYLOAD_BYTES", len(payload))
    for i in range(0, len(payload), 4000):
        log("P", i // 4000, payload[i : i + 4000])
    log("DONE")


if __name__ == "__main__":
    main()
