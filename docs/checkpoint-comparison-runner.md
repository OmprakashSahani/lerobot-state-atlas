# Base π0.5 versus Fine-tuned π0.5 checkpoint comparison

Roadmap item 6 compares the pinned Base π0.5 checkpoint with the final Dream Machines fine-tuned π0.5 checkpoint. It does not claim that an early fine-tuning checkpoint is published.

| Input | Repository | Revision |
| --- | --- | --- |
| Dataset | `DreamMachines/actuator_unboxing_4h_diverse` | `e973df866c80f52884cc68355579043cab828e78` |
| Base π0.5 | `lerobot/pi05_base` | `b211f3d44c36b6acfcf7ae94a64e8e96f75a64ba` |
| Fine-tuned π0.5 | `DreamMachines/actuator_unboxing_4h_diverse_fullft_bs256` | `6c50dbbccd576e4e384ed51a8244272aab5f3c62` |

## Execution model

The workflow is local-only and network-free. Stage every declared file before running it; the command never downloads a model, dataset, tokenizer, processor, or image. A runner manifest pins paths, byte counts, hashes, device settings, explicit arm transforms, acknowledgement flags, and the output destination. Paths are relative to that manifest and may not traverse or pass through symlinks.

The exact three-camera observation is validated first. The fine-tuned robot-specific PI05 configuration and learned QUANTILES normalization state are then verified and shared by both policies. The declared tokenizer is `google/paligemma-3b-pt-224`, but it must exist as a complete verified local directory. Base π0.5 runs and is fully released before Fine-tuned π0.5 is constructed. Both receive one preprocessing result and clones of the same explicit `[1, 50, 32]` float32 diffusion-noise tensor.

The authoritative output is 50 postprocessed absolute position targets with 14 components at 50 FPS. The outputs are not deltas and are neither integrated nor added to the initial state. FK positions and XYZW orientations are derived visualization data. Raw generated gripper targets are device-specific unproven scalars—not physical jaw widths, calibrated openings, or hardware-safety claims.

## Commands

Run the non-mutating resource and static-input check first:

```console
lerobot-state-atlas run-checkpoint-comparison runner.json --preflight-only
```

Machine-readable output is available with `--json`. After every required local asset is staged and preflight succeeds, execute the complete transaction:

```console
lerobot-state-atlas run-checkpoint-comparison runner.json
```

The installed layout is:

```text
<run-directory>/
  comparison/
    manifest.json
    plans.json
  run-receipt.json
```

The comparison bundle uses schema 1.1. The receipt contains deterministic software, hardware, checkpoint, configuration, processor, tokenizer, noise, observation, projection, and artifact identities; it deliberately excludes timestamps, durations, absolute input paths, and temporary names. Installation stages and validates the entire run before an atomic rename. If replacement cleanup begins and later fails, the complete new destination remains installed and any partial backup is retained with a recovery diagnostic; never restore such a backup blindly.

## Required local inputs and acknowledgements

The runner manifest schema is `lerobot-state-atlas.checkpoint-comparison-runner` version 1.0. It declares the observation manifest, two single-file SafeTensors checkpoints, fine-tuned config, pre/postprocessor JSON and learned state, tokenizer directory, TRLC-DK1-Follower URDF, CUDA device/dtypes, resource thresholds, projection policy, and output.

Real execution is CUDA-only. Memory thresholds are caller-supplied because checkpoint size alone cannot predict architecture, activation, decoded-tensor, mmap, and allocator overhead. `bfloat16` also requires a compatible CUDA device. Uncalibrated arm transforms require explicit acknowledgement. `allow-with-recorded-violations` requires a separate acknowledgement and never clips targets. An unavailable projection must be explicitly selected with an external reason; runtime failures are not converted into an unavailable result.

## The first real run (8 Dec 2026)

The local workstation has no compatible CUDA device and too little RAM, so the first real comparison ran on a Hugging Face Job with an NVIDIA L4 GPU. `scripts/hf_jobs/pi05_comparison_job.py` stages every input inside the job at its pinned revision: the dataset episode and its three camera frames, both checkpoints, the fine-tuned configuration and processor state, the gated PaliGemma tokenizer (it needs `HF_TOKEN`) and the TRLC-DK1-Follower URDF. It then writes the runner manifest and runs `run-checkpoint-comparison`, preflight first. The finished run directory is printed to the job log as a gzip+base64 payload, because a job has no persistent disk. `scripts/hf_jobs/pi05_checkpoint_key_check.py` is a CPU-only pre-check. It reads only SafeTensors headers and reports missing, unexpected or mis-shaped tensors before any GPU time is spent.

The output is committed in [`results/pi05-real-run-2026-12-08`](../results/pi05-real-run-2026-12-08/README.md): the comparison bundle `real-pi05-v1` (schema 1.1), the run receipt, the runner manifest and the observation with its images. A byte-identical copy of the bundle and images is published read-only at `apps/web/public/atlas-data/checkpoint-comparison/real-pi05-v1/`. The `/checkpoint-comparison` page opens it by default; `?bundle=` still selects another bundle, such as the local synthetic fixtures.

It uses one observation: dataset episode 7 at 3.0 s, prompt "Actuator Unboxing". Over the 50-step (1 s) chunk, Base π0.5 differs from the operator's recorded actions by 10.9° mean joint error and 4.2 / 9.5 cm mean left / right tool-point distance. For Fine-tuned π0.5 the figures are 0.4° and 0.3 / 0.5 cm. Neither plan violates joint limits. Both checkpoints omit two text output heads, `paligemma.lm_head` and `gemma_expert.lm_head`. π0.5 action inference never uses them, and they keep their initial values.

This run shows that the pipeline works end to end on real models. It is **not** evidence that the fine-tuned model is more accurate in general. Episode 7 was very likely in the fine-tuned model's training split.

## Still missing

- **Held-out observations.** Episodes confirmed to be outside the fine-tuned model's training split, so the comparison measures generalisation rather than recall.
- **More samples.** Many observations across episodes and task phases, and several noise seeds per observation, so results can be reported as distributions instead of a single number.
- **Calibrated arm transforms.** Only the 0.685 m arm spacing is measured; arm orientation and height are uncalibrated, so the shared-world 3D placement is approximate. Tool-point distances are computed in each arm's own base frame.
- **A projected path for the recorded actions.** The bundle stores the operator's actions as joint targets only. The web viewer shows them in the joint chart and action table but draws no 3D path for them.

Synthetic fixtures remain for tests and local UI inspection only and must never be presented as real inference.

Operational failures are phase-tagged. Resolve the reported local input, hardware, compatibility, integrity, inference, projection, validation, installation, or cleanup issue and rerun from the beginning; the runner does not retry silently or return a base-only comparison.
