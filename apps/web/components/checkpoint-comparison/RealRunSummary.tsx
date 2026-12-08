import Image from "next/image";

import type { PublishedComparison } from "@/lib/checkpoint-comparison/published";

export function RealRunSummary({ published }: { published: PublishedComparison }) {
  const { observation } = published;
  return (
    <section className="real-run" aria-labelledby="real-run-heading">
      <div className="real-run-intro">
        <p className="eyebrow">Real inference · {published.runDate} · {published.hardware}</p>
        <h2 id="real-run-heading">One real observation, both checkpoints</h2>
        <p>
          Base π0.5 and Fine-tuned π0.5 each received the same three camera frames, robot state and
          prompt, with identical preprocessing and diffusion noise. Their 50-step plans are compared
          below with the actions the human operator actually recorded next.
        </p>
        <dl className="real-run-observation">
          <div><dt>Episode</dt><dd>{observation.episodeIndex}</dd></div>
          <div><dt>Time</dt><dd>{observation.timestampSeconds.toFixed(1)} s (frame {observation.frameIndex})</dd></div>
          <div><dt>Prompt</dt><dd>“{observation.prompt}”</dd></div>
        </dl>
      </div>
      <div className="real-run-cameras">
        {published.cameras.map((camera) => (
          <figure key={camera.id}>
            <Image src={camera.src} alt={camera.alt} width={224} height={224} loading="eager" unoptimized />
            <figcaption>{camera.label} camera</figcaption>
          </figure>
        ))}
      </div>
      <div className="real-run-findings">
        <div className="real-run-table-wrap">
          <table className="real-run-results">
            <caption>
              Plans compared with the operator&apos;s recorded actions over 50 steps (1 s). One
              observation; not an accuracy claim.
            </caption>
            <thead>
              <tr><th scope="col">Measure</th><th scope="col">Base π0.5</th><th scope="col">Fine-tuned π0.5</th></tr>
            </thead>
            <tbody>
              {published.results.map((row) => (
                <tr key={row.metric}><th scope="row">{row.metric}</th><td>{row.base}</td><td>{row.fineTuned}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
        <aside className="real-run-limits comparison-warning" aria-labelledby="real-run-limits-heading">
          <h3 id="real-run-limits-heading">Limits</h3>
          <ul>
            {published.limits.map((limit) => <li key={limit}>{limit}</li>)}
          </ul>
          <p>
            Inputs, pinned revisions and the run receipt are in the{" "}
            <a href={published.resultsFolderUrl}>results folder</a>.
          </p>
        </aside>
      </div>
    </section>
  );
}
