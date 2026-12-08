# Real Base vs Fine-tuned π0.5 comparison (8 Dec 2026)

Output of `run-checkpoint-comparison` on a Hugging Face Job (NVIDIA L4, job
`6b17e231ee3e16bc21b78979`), produced by `scripts/hf_jobs/pi05_comparison_job.py`
at commit `3b75f31`. `run/comparison` validates as bundle `real-pi05-v1`
(schema 1.1): `lerobot-state-atlas validate-checkpoint-comparison run/comparison`.

## Inputs

- Dataset `DreamMachines/actuator_unboxing_4h_diverse` @ `e973df86…`, episode 7,
  frame 150 (t = 3.0 s), prompt "Actuator Unboxing", three 224×224 camera frames
  (`observation/images`) and the recorded next 50 actions as ground truth.
- Base `lerobot/pi05_base` @ `b211f3d…`; fine-tuned
  `DreamMachines/actuator_unboxing_4h_diverse_fullft_bs256` @ `6c50dbb…`.
- Same observation, preprocessing and diffusion noise (seed 0, 10 steps) for both.
- Arm spacing 0.685 m (measured), orientation and height uncalibrated.
- Both checkpoints omit two text output heads (`paligemma.lm_head`,
  `gemma_expert.lm_head`) that PI05 action inference never uses; they keep
  their initial values.

## Results (50 steps = 1 s, compared with the operator's recorded actions)

| | Base π0.5 | Fine-tuned π0.5 |
|---|---|---|
| Mean joint error (12 joints) | 10.9° | 0.4° |
| Mean tool-point distance, left / right | 4.2 / 9.5 cm | 0.3 / 0.5 cm |
| Tool-point distance after 1 s, left / right | 6.8 / 10.0 cm | 0.5 / 0.9 cm |
| Joint-limit violations | 0 | 0 |

Tool-point distances use the pinned TRLC-DK1 follower URDF in each arm's base frame.

## Limits

One observation only. Episode 7 was very likely in the fine-tuned model's
training split (95% of episodes), so the close match partly reflects training
data; it demonstrates the comparison pipeline, not generalisation. Held-out
episodes and more observations are needed before any accuracy claim.
