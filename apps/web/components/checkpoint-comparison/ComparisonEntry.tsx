"use client";

import { useEffect, useState } from "react";

import { loadCheckpointComparison } from "@/lib/checkpoint-comparison/load";
import { PUBLISHED_COMPARISON, publishedComparisonFor } from "@/lib/checkpoint-comparison/published";
import type { CheckpointComparisonData } from "@/lib/checkpoint-comparison/types";

import { ComparisonViewer } from "./ComparisonViewer";

export function ComparisonEntry() {
  const [state, setState] = useState<{ data?: CheckpointComparisonData; error?: string; loading: boolean }>({ loading: true });
  useEffect(() => {
    // `?bundle=` still selects another validated bundle (e.g. the local visual fixtures).
    const bundle = new URLSearchParams(window.location.search).get("bundle") || PUBLISHED_COMPARISON.bundlePath;
    const controller = new AbortController();
    loadCheckpointComparison(bundle, controller.signal).then((data) => setState({ data, loading: false })).catch((error) => {
      if (!controller.signal.aborted) setState({ error: String(error instanceof Error ? error.message : error), loading: false });
    });
    return () => controller.abort();
  }, []);
  if (state.loading) return <div className="viewer-status" role="status">Loading checkpoint comparison…</div>;
  if (state.error) return <section className="viewer-fallback" role="alert"><p className="eyebrow">Comparison data error</p><h1>The generated comparison bundle could not be loaded.</h1><p>{state.error}</p></section>;
  if (!state.data) return null;
  return <ComparisonViewer data={state.data} published={publishedComparisonFor(state.data)} />;
}
