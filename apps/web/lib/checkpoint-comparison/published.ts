import type { CheckpointComparisonData } from "./types";

/**
 * The one real Base vs Fine-tuned π0.5 comparison published on the site.
 *
 * The bundle files under `bundlePath` are byte-identical copies of
 * `results/pi05-real-run-2026-12-08/run/comparison` and the camera images of
 * `results/pi05-real-run-2026-12-08/observation/images`. Published folders are
 * immutable: a new run gets a new versioned folder and a new entry here.
 */
export interface PublishedCamera {
  id: "left_wrist" | "right_wrist" | "top";
  label: string;
  src: string;
  alt: string;
}

export interface PublishedResultRow {
  metric: string;
  base: string;
  fineTuned: string;
}

export interface PublishedComparison {
  bundleId: string;
  bundlePath: string;
  observationId: string;
  runDate: string;
  hardware: string;
  resultsFolderUrl: string;
  observation: { episodeIndex: number; frameIndex: number; timestampSeconds: number; prompt: string };
  cameras: PublishedCamera[];
  /** Mean absolute error over the 12 arm joints, in degrees, as reported in the results README. */
  meanJointErrorDegrees: { base: number; fineTuned: number };
  results: PublishedResultRow[];
  limits: string[];
}

const BUNDLE_PATH = "/atlas-data/checkpoint-comparison/real-pi05-v1";

export const PUBLISHED_COMPARISON: PublishedComparison = {
  bundleId: "real-pi05-v1",
  bundlePath: BUNDLE_PATH,
  observationId: "actuator-unboxing-e973-ep7-f150",
  runDate: "8 Dec 2026",
  hardware: "Hugging Face Job, NVIDIA L4",
  resultsFolderUrl:
    "https://github.com/OmprakashSahani/lerobot-state-atlas/tree/main/results/pi05-real-run-2026-12-08",
  observation: { episodeIndex: 7, frameIndex: 150, timestampSeconds: 3.0, prompt: "Actuator Unboxing" },
  cameras: [
    {
      id: "left_wrist",
      label: "Left wrist",
      src: `${BUNDLE_PATH}/images/left_wrist.png`,
      alt: "Left wrist camera: the left gripper's orange-tipped fingers in the foreground, with the other arm's gripper visible above.",
    },
    {
      id: "right_wrist",
      label: "Right wrist",
      src: `${BUNDLE_PATH}/images/right_wrist.png`,
      alt: "Right wrist camera: the right gripper's orange fingertips beside a black tray of cylindrical parts, with a clear plastic tray behind.",
    },
    {
      id: "top",
      label: "Top",
      src: `${BUNDLE_PATH}/images/top.png`,
      alt: "Top camera: both black robot arms above an open box holding a tray of small cylindrical parts.",
    },
  ],
  meanJointErrorDegrees: { base: 10.9, fineTuned: 0.4 },
  results: [
    { metric: "Mean joint error (12 joints)", base: "10.9°", fineTuned: "0.4°" },
    { metric: "Mean tool-point distance, left / right", base: "4.2 / 9.5 cm", fineTuned: "0.3 / 0.5 cm" },
    { metric: "Tool-point distance after 1 s, left / right", base: "6.8 / 10.0 cm", fineTuned: "0.5 / 0.9 cm" },
    { metric: "Joint-limit violations", base: "0", fineTuned: "0" },
  ],
  limits: [
    "One observation only. Episode 7 was very likely in the fine-tuned model's training split (95% of episodes), so the close match partly reflects training data. This shows the comparison pipeline works; it is not an accuracy claim and says nothing about generalisation.",
    "Arm orientation and height are uncalibrated. Only the 0.685 m spacing between the arms is measured, so the 3D view places the two arms with an uncalibrated transform. Tool-point distances are measured in each arm's own base frame.",
    "Both checkpoints omit two text output heads (paligemma.lm_head, gemma_expert.lm_head). π0.5 action inference never uses them; they keep their initial values.",
  ],
};

/** The published-run context applies only to the exact bundle and observation it describes. */
export function publishedComparisonFor(data: CheckpointComparisonData): PublishedComparison | undefined {
  return data.manifest.bundleId === PUBLISHED_COMPARISON.bundleId &&
    data.manifest.observation.observationId === PUBLISHED_COMPARISON.observationId
    ? PUBLISHED_COMPARISON
    : undefined;
}
