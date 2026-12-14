import type { AnalysisLimitations } from "../types/analysis";

interface LimitationsPanelProps {
  limitations: AnalysisLimitations;
}

export function LimitationsPanel({ limitations }: LimitationsPanelProps) {
  const items = [
    {
      key: "camera_angle_2d",
      title: "2D Camera Perspective",
      body: limitations.camera_angle_2d,
      icon: (
        <svg
          viewBox="0 0 20 20"
          width="17"
          height="17"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.7"
          aria-hidden="true"
        >
          <rect x="2.5" y="5" width="10.5" height="10" rx="1.8" />
          <path
            d="m13 8.5 4.5-2.5v8L13 11.5"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      ),
    },
    {
      key: "movement_phase",
      title: "Movement Phase Aggregation",
      body: limitations.movement_phase,
      icon: (
        <svg
          viewBox="0 0 20 20"
          width="17"
          height="17"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.7"
          aria-hidden="true"
        >
          <path d="M3 13.5h14M5 10.5v3M10 6.5v7M15 8.5v5" strokeLinecap="round" />
        </svg>
      ),
    },
    {
      key: "visibility",
      title: "Visibility & Keypoint Confidence",
      body: limitations.visibility,
      icon: (
        <svg
          viewBox="0 0 20 20"
          width="17"
          height="17"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.7"
          aria-hidden="true"
        >
          <path
            d="M2.5 10s2.8-4.5 7.5-4.5S17.5 10 17.5 10s-2.8 4.5-7.5 4.5S2.5 10 2.5 10Z"
            strokeLinejoin="round"
          />
          <circle cx="10" cy="10" r="2" />
        </svg>
      ),
    },
  ];

  return (
    <section
      className="card limitations-card"
      aria-label="Analysis Limitations and Scope"
    >
      <div className="card-header">
        <div>
          <h2 className="card-title">Analysis Limitations &amp; Scope</h2>
          <p className="card-subtitle">
            Measurement constraints reported alongside the extracted kinematics
          </p>
        </div>
        <span className="badge badge-amber">Methodological Context</span>
      </div>

      <div className="limitations-grid">
        {items.map((item) => (
          <article key={item.key} className="limitation-item">
            <div className="limitation-title-row">
              <span className="limitation-icon">{item.icon}</span>
              <h3>{item.title}</h3>
            </div>
            <p>{item.body}</p>
          </article>
        ))}
      </div>
    </section>
  );
}
