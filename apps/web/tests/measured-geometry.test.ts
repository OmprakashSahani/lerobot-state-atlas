import { describe, expect, it } from "vitest";

import type { AtlasManifest } from "@/lib/atlas-schema/types";
import {
  MEASURED_DK1_ARM_SPACING_M,
  initialArmSpacing,
  measuredArmSpacing,
} from "@/lib/coordinates/measuredGeometry";

function manifest(repositoryId: string, robotType: string | null): AtlasManifest {
  return {
    dataset: { repositoryId, robotType },
    coverage: { armSpacing: 0.8, spacingCalibrated: false },
  } as unknown as AtlasManifest;
}

describe("measured arm geometry", () => {
  it("opens Dream Machines DK1 bundles at the measured spacing", () => {
    const dk1 = manifest("DreamMachines/actuator_unboxing_4h_diverse", "bi_dk1_follower");
    expect(measuredArmSpacing(dk1)).toBe(MEASURED_DK1_ARM_SPACING_M);
    expect(initialArmSpacing(dk1)).toBe(0.685);
  });

  it("keeps the exported spacing for other datasets or robots", () => {
    expect(measuredArmSpacing(manifest("someone/else", "bi_dk1_follower"))).toBeNull();
    expect(initialArmSpacing(manifest("DreamMachines/other", "so100"))).toBe(0.8);
  });
});
