import type { AtlasManifest } from "@/lib/atlas-schema/types";

/**
 * Arm-base spacing measured on the Dream Machines bimanual TRLC-DK1 cell:
 * 68.5 cm between the centres of the two bottom actuators, both arms facing
 * forward (Dominique Paul, 6 Aug 2026). The viewer assumes each URDF
 * base_link origin sits on its bottom actuator's centre.
 */
export const MEASURED_DK1_ARM_SPACING_M = 0.685;

export const MEASURED_DK1_SPACING_SOURCE =
  "Measured by Dream Machines: 68.5 cm between the centres of the two bottom actuators, both arms facing forward.";

const MEASURED_DATASET_OWNER = "DreamMachines/";
const MEASURED_ROBOT_TYPE = "bi_dk1_follower";

/** Return the measured spacing for bundles recorded on that cell, if any. */
export function measuredArmSpacing(manifest: AtlasManifest): number | null {
  if (manifest.coverage.spacingCalibrated) {
    return null;
  }
  const fromMeasuredCell =
    manifest.dataset.robotType === MEASURED_ROBOT_TYPE &&
    manifest.dataset.repositoryId.startsWith(MEASURED_DATASET_OWNER);
  return fromMeasuredCell ? MEASURED_DK1_ARM_SPACING_M : null;
}

/** Spacing the viewer should open with for a bundle. */
export function initialArmSpacing(manifest: AtlasManifest): number {
  return measuredArmSpacing(manifest) ?? manifest.coverage.armSpacing;
}
