import type { FeedbackPayload, MetricFeedback } from "../types/analysis";
import { formatDegrees } from "../utils/format";

interface MetricsGridProps {
  feedback: FeedbackPayload;
}

function clampDeg(value: number): number {
  return Math.max(0, Math.min(180, value));
}

function MetricCard({ metric }: { metric: MetricFeedback }) {
  const hasValues =
    metric.valid_count > 0 &&
    metric.min_deg !== null &&
    metric.max_deg !== null &&
    metric.mean_deg !== null;

  const minPct = hasValues ? (clampDeg(metric.min_deg!) / 180) * 100 : 0;
  const maxPct = hasValues ? (clampDeg(metric.max_deg!) / 180) * 100 : 0;
  const meanPct = hasValues ? (clampDeg(metric.mean_deg!) / 180) * 100 : 0;
  const spanPct = Math.max(2, maxPct - minPct);

  return (
    <article className="metric-card">
      <div className="metric-card-top">
        <h3 className="metric-title">{metric.label}</h3>
        <span className="badge badge-neutral">
          {metric.valid_count} sample{metric.valid_count === 1 ? "" : "s"}
        </span>
      </div>

      <div className="metric-mean-row">
        <span className="metric-mean-label">Observed Mean</span>
        <strong className="metric-mean-value">
          {formatDegrees(metric.mean_deg)}
        </strong>
      </div>

      <div className="range-bar-wrap" aria-hidden="true">
        <div className="range-track">
          {hasValues && (
            <>
              <div
                className="range-span"
                style={{ left: `${minPct}%`, width: `${spanPct}%` }}
              />
              <div
                className="range-mean-marker"
                style={{ left: `${meanPct}%` }}
                title={`Mean: ${formatDegrees(metric.mean_deg)}`}
              />
            </>
          )}
        </div>
        <div className="range-axis">
          <span>0°</span>
          <span>90°</span>
          <span>180°</span>
        </div>
      </div>

      <dl className="metric-minmax">
        <div>
          <dt>Min</dt>
          <dd>{formatDegrees(metric.min_deg)}</dd>
        </div>
        <div>
          <dt>Max</dt>
          <dd>{formatDegrees(metric.max_deg)}</dd>
        </div>
      </dl>

      <p className="metric-description">{metric.description}</p>
    </article>
  );
}

export function MetricsGrid({ feedback }: MetricsGridProps) {
  const orderedMetrics: MetricFeedback[] = [
    feedback.left_knee,
    feedback.right_knee,
    feedback.left_hip,
    feedback.right_hip,
    feedback.trunk,
  ];

  return (
    <section className="card" aria-label="Knee, Hip, and Trunk Measurements">
      <div className="card-header">
        <div>
          <h2 className="card-title">Joint &amp; Trunk Angle Measurements</h2>
          <p className="card-subtitle">
            Neutral descriptive statistics across{" "}
            {feedback.frames_with_any_metric} frame(s) with at least one valid
            angle (0°–180° axis)
          </p>
        </div>
      </div>

      <div className="metrics-grid">
        {orderedMetrics.map((metric) => (
          <MetricCard key={metric.metric_key} metric={metric} />
        ))}
      </div>
    </section>
  );
}
