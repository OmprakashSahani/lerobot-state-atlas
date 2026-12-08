import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ComparisonEntry } from "@/components/checkpoint-comparison/ComparisonEntry";
import { ComparisonViewer } from "@/components/checkpoint-comparison/ComparisonViewer";
import * as comparisonLoader from "@/lib/checkpoint-comparison/load";
import { PUBLISHED_COMPARISON, publishedComparisonFor } from "@/lib/checkpoint-comparison/published";
import { decodeCheckpointComparison } from "@/lib/checkpoint-comparison/validate";

vi.mock("@/components/checkpoint-comparison/ComparisonScene", () => ({
  ComparisonScene: () => <div data-testid="comparison-scene">3D scene</div>,
}));

afterEach(cleanup);

const REPO = resolve(process.cwd(), "../..");
const PUBLIC_BUNDLE = resolve(process.cwd(), "public", PUBLISHED_COMPARISON.bundlePath.slice(1));
const RESULTS = resolve(REPO, "results/pi05-real-run-2026-12-08");

function readRealSource() {
  return {
    manifest: JSON.parse(readFileSync(resolve(PUBLIC_BUNDLE, "manifest.json"), "utf8")),
    plans: JSON.parse(readFileSync(resolve(PUBLIC_BUNDLE, "plans.json"), "utf8")),
  };
}

function realData() {
  const source = readRealSource();
  return decodeCheckpointComparison(source.manifest, source.plans);
}

function syntheticData() {
  const root = resolve(REPO, "tests/fixtures/checkpoint-comparison-v1.1-available");
  const manifest = JSON.parse(readFileSync(resolve(root, "manifest.json"), "utf8"));
  manifest.dataset = { repositoryId: "DreamMachines/actuator_unboxing_4h_diverse", revision: "e973df866c80f52884cc68355579043cab828e78" };
  return decodeCheckpointComparison(manifest, JSON.parse(readFileSync(resolve(root, "plans.json"), "utf8")));
}

const sha256 = (bytes: Buffer) => createHash("sha256").update(bytes).digest("hex");

describe("published real π0.5 comparison bundle", () => {
  it("is a byte-identical copy of the committed run results", () => {
    for (const name of ["manifest.json", "plans.json"]) {
      expect(readFileSync(resolve(PUBLIC_BUNDLE, name)).equals(readFileSync(resolve(RESULTS, "run/comparison", name)))).toBe(true);
    }
    const observation = JSON.parse(readFileSync(resolve(RESULTS, "observation/observation.json"), "utf8"));
    expect(PUBLISHED_COMPARISON.cameras.map((camera) => camera.id)).toEqual(["left_wrist", "right_wrist", "top"]);
    for (const camera of PUBLISHED_COMPARISON.cameras) {
      const published = readFileSync(resolve(process.cwd(), "public", camera.src.slice(1)));
      const declared = observation.cameras.find((item: { filename: string }) => item.filename === `images/${camera.id}.png`);
      expect(published.equals(readFileSync(resolve(RESULTS, "observation", declared.filename)))).toBe(true);
      expect(sha256(published)).toBe(declared.sha256);
    }
  });

  it("matches its manifest checksum and decodes as the published bundle", () => {
    const source = readRealSource();
    const plansBytes = readFileSync(resolve(PUBLIC_BUNDLE, "plans.json"));
    expect(plansBytes.byteLength).toBe(source.manifest.payloads[0].byteSize);
    expect(sha256(plansBytes)).toBe(source.manifest.payloads[0].sha256);
    const data = realData();
    expect(data.manifest.bundleId).toBe(PUBLISHED_COMPARISON.bundleId);
    expect(data.plans.recordedGroundTruth.available).toBe(true);
    expect(publishedComparisonFor(data)).toBe(PUBLISHED_COMPARISON);
    expect(publishedComparisonFor(syntheticData())).toBeUndefined();
  });

  it("describes the observation the bundle was generated from", () => {
    const observation = JSON.parse(readFileSync(resolve(RESULTS, "observation/observation.json"), "utf8"));
    expect(observation.observationId).toBe(PUBLISHED_COMPARISON.observationId);
    expect(PUBLISHED_COMPARISON.observation).toEqual({
      episodeIndex: observation.dataset.episodeIndex,
      frameIndex: observation.dataset.frameIndex,
      timestampSeconds: observation.dataset.timestampSeconds,
      prompt: observation.prompt,
    });
  });

  it("reports mean joint errors that recompute from the bundle", () => {
    const data = realData();
    const recorded = data.plans.recordedGroundTruth;
    if (!recorded.available) throw new Error("expected recorded actions");
    const armComponents = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12];
    const [base, fineTuned] = data.plans.plans.map((plan) => {
      let total = 0;
      plan.actions.forEach((row, step) => armComponents.forEach((component) => {
        total += Math.abs(row[component] - recorded.actions[step][component]);
      }));
      return Number(((total / (50 * armComponents.length)) * (180 / Math.PI)).toFixed(1));
    });
    expect({ base, fineTuned }).toEqual(PUBLISHED_COMPARISON.meanJointErrorDegrees);
    expect(PUBLISHED_COMPARISON.results[0]).toMatchObject({ base: `${base}°`, fineTuned: `${fineTuned}°` });
  });
});

describe("recorded ground truth validation", () => {
  it.each([
    ["non-null reason", (recorded: Record<string, unknown>) => { recorded.reason = "x"; }, /reason must be null/],
    ["missing actions", (recorded: Record<string, unknown>) => { delete recorded.actions; }, /must include relativeTimesSeconds and actions/],
    ["short actions", (recorded: Record<string, unknown>) => { (recorded.actions as unknown[]).pop(); }, /actions must contain exactly 50 items/],
    ["non-finite action", (recorded: Record<string, unknown>) => { (recorded.actions as number[][])[3][2] = Number.NaN; }, /actions\[3\]\[2\] must be finite/],
    ["extra field", (recorded: Record<string, unknown>) => { recorded.frameIndices = []; }, /unexpected fields: frameIndices/],
    ["unavailable with data", (recorded: Record<string, unknown>) => { recorded.available = false; recorded.reason = "none"; }, /must not include action data/],
  ])("rejects %s", (_name, mutate, expected) => {
    const source = readRealSource();
    mutate(source.plans.recordedGroundTruth);
    expect(() => decodeCheckpointComparison(source.manifest, source.plans)).toThrow(expected as RegExp);
  });

  it("rejects recorded actions that differ between manifest and plans", () => {
    const source = readRealSource();
    source.manifest.recordedGroundTruth.actions[0][0] += 0.1;
    expect(() => decodeCheckpointComparison(source.manifest, source.plans)).toThrow(/does not match manifest/);
  });
});

describe("checkpoint comparison page with the published bundle", () => {
  it("loads the published bundle by default and shows images, results and limits", async () => {
    window.history.replaceState({}, "", "/checkpoint-comparison");
    const loader = vi.spyOn(comparisonLoader, "loadCheckpointComparison").mockResolvedValue(realData());
    render(<ComparisonEntry />);
    expect(await screen.findByRole("heading", { name: "One real observation, both checkpoints" })).toBeInTheDocument();
    expect(loader).toHaveBeenCalledWith(PUBLISHED_COMPARISON.bundlePath, expect.any(AbortSignal));
    loader.mockRestore();

    for (const camera of PUBLISHED_COMPARISON.cameras) {
      const image = screen.getByAltText(camera.alt);
      expect(image).toHaveAttribute("src", camera.src);
    }
    expect(screen.getByText("Episode").nextElementSibling).toHaveTextContent("7");
    expect(screen.getByText("Time").nextElementSibling).toHaveTextContent("3.0 s (frame 150)");
    expect(screen.getByText("Prompt").nextElementSibling).toHaveTextContent("Actuator Unboxing");

    const results = screen.getByRole("table", { name: /not an accuracy claim/ });
    const rows = within(results).getAllByRole("row").map((row) => row.textContent);
    expect(rows).toEqual([
      "MeasureBase π0.5Fine-tuned π0.5",
      "Mean joint error (12 joints)10.9°0.4°",
      "Mean tool-point distance, left / right4.2 / 9.5 cm0.3 / 0.5 cm",
      "Tool-point distance after 1 s, left / right6.8 / 10.0 cm0.5 / 0.9 cm",
      "Joint-limit violations00",
    ]);

    const limits = screen.getByRole("complementary", { name: "Limits" });
    expect(limits).toHaveTextContent(/One observation only/);
    expect(limits).toHaveTextContent(/training split/);
    expect(limits).toHaveTextContent(/not an accuracy claim/);
    expect(limits).toHaveTextContent(/orientation and height are uncalibrated/);
    expect(limits).toHaveTextContent(/0\.685 m/);
    expect(limits).toHaveTextContent(/paligemma\.lm_head, gemma_expert\.lm_head/);
    expect(screen.getByText(/a pipeline check, not an accuracy claim/)).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("still honours an explicit ?bundle= path", async () => {
    window.history.replaceState({}, "", "/checkpoint-comparison?bundle=/atlas-data/__local-checkpoint-comparison__/available");
    const loader = vi.spyOn(comparisonLoader, "loadCheckpointComparison").mockResolvedValue(syntheticData());
    render(<ComparisonEntry />);
    expect(await screen.findByRole("heading", { name: "Base π0.5 vs Fine-tuned π0.5" })).toBeInTheDocument();
    expect(loader).toHaveBeenCalledWith("/atlas-data/__local-checkpoint-comparison__/available", expect.any(AbortSignal));
    loader.mockRestore();
    window.history.replaceState({}, "", "/checkpoint-comparison");
  });

  it("never shows the real-run summary for another bundle", () => {
    render(<ComparisonViewer data={syntheticData()} published={publishedComparisonFor(syntheticData())} />);
    expect(screen.queryByRole("heading", { name: "One real observation, both checkpoints" })).not.toBeInTheDocument();
    expect(screen.queryByRole("img", { name: /camera/ })).not.toBeInTheDocument();
    expect(screen.queryByRole("columnheader", { name: "Recorded" })).not.toBeInTheDocument();
    expect(screen.getByText(/No recorded actions in this bundle: Synthetic fixture/)).toBeInTheDocument();
  });

  it("puts the recorded actions next to both plans in the table and chart", () => {
    const data = realData();
    const recorded = data.plans.recordedGroundTruth;
    if (!recorded.available) throw new Error("expected recorded actions");
    render(<ComparisonViewer data={data} published={PUBLISHED_COMPARISON} />);
    const table = screen.getByRole("table", { name: "Current 14-component action comparison" });
    expect(within(table).getByRole("columnheader", { name: "Recorded" })).toBeInTheDocument();
    const firstRow = within(table).getAllByRole("row")[1];
    expect(within(firstRow).getAllByRole("cell").map((cell) => cell.textContent)).toEqual([
      "L J1",
      data.plans.plans[0].actions[0][0].toFixed(4),
      data.plans.plans[1].actions[0][0].toFixed(4),
      recorded.actions[0][0].toFixed(4),
    ]);

    const legend = screen.getByRole("list", { name: "Chart legend" });
    expect(within(legend).getAllByRole("listitem").map((item) => item.textContent)).toEqual([
      "Base π0.5",
      "Fine-tuned π0.5",
      "Recorded (operator)",
    ]);
    expect(screen.getByRole("img", { name: /L J1 over the 1 s action chunk, in degrees/ })).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Component"), { target: { value: "6" } });
    expect(screen.getByRole("img", { name: /L grip over the 1 s action chunk, in raw target/ })).toBeInTheDocument();

    const hit = screen.getByTestId("joint-chart-hit");
    vi.spyOn(hit, "getBoundingClientRect").mockReturnValue({ left: 0, width: 490, top: 0, height: 100, right: 490, bottom: 100, x: 0, y: 0, toJSON: () => ({}) });
    fireEvent.click(hit, { clientX: 245 });
    expect(screen.getByLabelText("Comparison step")).toHaveValue("25");
  });
});
