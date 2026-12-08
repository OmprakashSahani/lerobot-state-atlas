"use client";

import { type MouseEvent, useEffect, useId, useMemo, useRef, useState } from "react";

import type { GeneratedPlan, RecordedGroundTruth } from "@/lib/checkpoint-comparison/types";

export const ACTION_COMPONENTS = ["L J1", "L J2", "L J3", "L J4", "L J5", "L J6", "L grip", "R J1", "R J2", "R J3", "R J4", "R J5", "R J6", "R grip"] as const;

const DEFAULT_WIDTH = 640;
const HEIGHT = 240;
const PAD = { top: 14, right: 16, bottom: 30, left: 52 };
const PLOT_H = HEIGHT - PAD.top - PAD.bottom;

const SERIES = [
  { key: "base", label: "Base π0.5", color: "#67e8f9", dash: undefined, width: 2 },
  { key: "fine", label: "Fine-tuned π0.5", color: "#fb7185", dash: "7 4", width: 2 },
  { key: "recorded", label: "Recorded (operator)", color: "#a78bfa", dash: "1.5 4.5", width: 3 },
] as const;

function niceTicks(minimum: number, maximum: number, count = 4): number[] {
  const span = maximum - minimum || 1;
  const raw = span / count;
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((factor) => factor * magnitude).find((candidate) => candidate >= raw) ?? raw;
  const ticks: number[] = [];
  for (let value = Math.ceil(minimum / step) * step; value <= maximum + step * 1e-9; value += step) ticks.push(Number(value.toFixed(10)));
  return ticks;
}

/**
 * One action component over the 50-step chunk: both generated plans and, when
 * the bundle carries it, the operator's recorded actions. Arm joints are shown
 * in degrees; gripper components are raw device targets.
 */
export function JointPlanChart({
  plans,
  recorded,
  step,
  visibility,
  onStepChange,
}: {
  plans: readonly [GeneratedPlan, GeneratedPlan];
  recorded: RecordedGroundTruth;
  step: number;
  visibility: readonly [boolean, boolean];
  onStepChange: (step: number) => void;
}) {
  const selectId = useId();
  const [component, setComponent] = useState(0);
  const [hover, setHover] = useState<number | null>(null);
  // Draw in real pixels so tick labels keep their size on every screen width.
  const frameRef = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(DEFAULT_WIDTH);
  useEffect(() => {
    const frame = frameRef.current;
    if (!frame || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(260, Math.round(entry.contentRect.width))));
    observer.observe(frame);
    return () => observer.disconnect();
  }, []);
  const plotWidth = width - PAD.left - PAD.right;
  const xTickSteps = width < 420 ? [0, 25, 49] : [0, 12, 25, 37, 49];
  const isGripper = ACTION_COMPONENTS[component].endsWith("grip");
  const unit = isGripper ? "raw target" : "degrees";
  const series = useMemo(() => {
    const rows = [plans[0].actions, plans[1].actions, recorded.available ? recorded.actions : null];
    return SERIES.map((spec, index) => ({
      ...spec,
      visible: rows[index] !== null && (index === 2 || visibility[index]),
      values: rows[index]?.map((row) => (isGripper ? row[component] : (row[component] * 180) / Math.PI)) ?? [],
    }));
  }, [component, isGripper, plans, recorded, visibility]);
  const shown = series.filter((item) => item.visible);
  const all = shown.flatMap((item) => item.values);
  const low = all.length ? Math.min(...all) : 0;
  const high = all.length ? Math.max(...all) : 1;
  const pad = Math.max((high - low) * 0.08, isGripper ? 0.01 : 0.5);
  const yTicks = niceTicks(low - pad, high + pad);
  const yMin = Math.min(low - pad, yTicks[0]);
  const yMax = Math.max(high + pad, yTicks[yTicks.length - 1]);
  const x = (index: number) => PAD.left + (index / 49) * plotWidth;
  const y = (value: number) => PAD.top + (1 - (value - yMin) / (yMax - yMin)) * PLOT_H;
  const active = hover ?? step;
  const stepFromPointer = (event: MouseEvent<SVGRectElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const fraction = box.width ? (event.clientX - box.left) / box.width : 0;
    return Math.min(49, Math.max(0, Math.round(fraction * 49)));
  };
  const time = plans[0].relativeTimesSeconds[active];
  return (
    <section className="joint-chart" aria-labelledby={`${selectId}-heading`}>
      <div className="joint-chart-head">
        <h2 id={`${selectId}-heading`}>Plans vs recorded actions</h2>
        <label htmlFor={selectId}>Component</label>
        <select id={selectId} value={component} onChange={(event) => setComponent(Number(event.target.value))}>
          {ACTION_COMPONENTS.map((name, index) => <option key={name} value={index}>{name}</option>)}
        </select>
      </div>
      <ul className="joint-chart-legend" aria-label="Chart legend">
        {series.filter((item) => item.values.length).map((item) => (
          <li key={item.key}>
            <svg width="30" height="8" aria-hidden="true"><line x1="1" x2="29" y1="4" y2="4" stroke={item.color} strokeWidth={item.width} strokeDasharray={item.dash} strokeLinecap="round" /></svg>
            {item.label}
          </li>
        ))}
      </ul>
      <div className="joint-chart-plot">
        <div ref={frameRef} className="joint-chart-frame">
        <svg width={width} height={HEIGHT} viewBox={`0 0 ${width} ${HEIGHT}`} role="img" aria-label={`${ACTION_COMPONENTS[component]} over the 1 s action chunk, in ${unit}. The same values are listed in the action table.`}>
          {yTicks.map((tick) => (
            <g key={tick}>
              <line x1={PAD.left} x2={width - PAD.right} y1={y(tick)} y2={y(tick)} className="joint-chart-grid" />
              <text x={PAD.left - 8} y={y(tick)} className="joint-chart-tick" textAnchor="end" dominantBaseline="middle">{isGripper ? tick.toFixed(2) : `${Number(tick.toFixed(1))}°`}</text>
            </g>
          ))}
          {xTickSteps.map((index) => (
            <text key={index} x={x(index)} y={HEIGHT - 10} className="joint-chart-tick" textAnchor="middle">{plans[0].relativeTimesSeconds[index].toFixed(2)} s</text>
          ))}
          <line x1={x(active)} x2={x(active)} y1={PAD.top} y2={PAD.top + PLOT_H} className="joint-chart-cursor" />
          {shown.map((item) => (
            <g key={item.key}>
              <polyline points={item.values.map((value, index) => `${x(index)},${y(value)}`).join(" ")} fill="none" stroke={item.color} strokeWidth={item.width} strokeDasharray={item.dash} strokeLinecap="round" strokeLinejoin="round" />
              <circle cx={x(active)} cy={y(item.values[active])} r={4} fill={item.color} stroke="#0a1722" strokeWidth={2} />
            </g>
          ))}
          <rect
            x={PAD.left}
            y={PAD.top}
            width={plotWidth}
            height={PLOT_H}
            fill="transparent"
            data-testid="joint-chart-hit"
            onPointerMove={(event) => setHover(stepFromPointer(event))}
            onPointerLeave={() => setHover(null)}
            onClick={(event) => onStepChange(stepFromPointer(event))}
          />
        </svg>
        </div>
        <div className="joint-chart-readout">
          <strong>Step {active + 1} · {time.toFixed(2)} s</strong>
          {shown.map((item) => (
            <span key={item.key}><i style={{ borderColor: item.color }} />{item.label}: {isGripper ? item.values[active].toFixed(3) : `${item.values[active].toFixed(1)}°`}</span>
          ))}
        </div>
      </div>
      {!recorded.available && <p className="joint-chart-note">No recorded actions in this bundle: {recorded.reason}</p>}
      <p className="joint-chart-note">
        The recorded operator actions are not drawn in the 3D view: the bundle stores them as joint targets only, with no projected tool path.
      </p>
    </section>
  );
}
