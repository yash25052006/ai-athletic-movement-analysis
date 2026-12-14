import type { MovementStatistics, TrackingMetrics } from "../types/analysis";
import { formatFps, formatPercent } from "../utils/format";

interface TrackingCardProps {
  tracking: TrackingMetrics;
  movementStats: MovementStatistics;
}

export function TrackingCard({ tracking, movementStats }: TrackingCardProps) {
  const total = Math.max(tracking.total_frames, 1);
  const trackableFrames = Math.max(
    0,
    tracking.total_frames -
      tracking.waiting_frames -
      tracking.likely_boundary_exit_frames
  );
  const trackedPctOfTotal = (tracking.tracked_frames / total) * 100;
  const waitingPctOfTotal = (tracking.waiting_frames / total) * 100;
  const ordinaryLostPctOfTotal = (tracking.ordinary_lost_frames / total) * 100;
  const boundaryExitPctOfTotal =
    (tracking.likely_boundary_exit_frames / total) * 100;

  return (
    <section
      className="card"
      aria-label="Athlete Tracking Coverage and Frame Statistics"
    >
      <div className="card-header">
        <div>
          <h2 className="card-title">Athlete Tracking &amp; Frame Coverage</h2>
          <p className="card-subtitle">
            {formatPercent(tracking.tracking_percentage)} in-frame tracking
            coverage ({tracking.tracked_frames}/{trackableFrames} trackable
            frames) out of {tracking.total_frames} total video frames
          </p>
        </div>
        <div className="coverage-pill">
          <span className="coverage-label">In-Frame Coverage</span>
          <strong className="coverage-value">
            {formatPercent(tracking.tracking_percentage)}
          </strong>
          <span className="coverage-sub">
            {tracking.tracked_frames}/{trackableFrames} trackable frames
          </span>
        </div>
      </div>

      <div className="segment-bar-wrap">
        <div
          className="segment-bar"
          role="img"
          aria-label={`Tracked ${tracking.tracked_frames}, waiting ${tracking.waiting_frames}, ordinary lost ${tracking.ordinary_lost_frames}, likely boundary exit ${tracking.likely_boundary_exit_frames}`}
        >
          {trackedPctOfTotal > 0 && (
            <div
              className="segment segment-tracked"
              style={{ width: `${trackedPctOfTotal}%` }}
              title={`Tracked: ${tracking.tracked_frames} frames (${trackedPctOfTotal.toFixed(1)}%)`}
            />
          )}
          {waitingPctOfTotal > 0 && (
            <div
              className="segment segment-waiting"
              style={{ width: `${waitingPctOfTotal}%` }}
              title={`Waiting (pre-acquisition): ${tracking.waiting_frames} frames (${waitingPctOfTotal.toFixed(1)}%)`}
            />
          )}
          {ordinaryLostPctOfTotal > 0 && (
            <div
              className="segment segment-lost"
              style={{ width: `${ordinaryLostPctOfTotal}%` }}
              title={`Ordinary lost: ${tracking.ordinary_lost_frames} frames (${ordinaryLostPctOfTotal.toFixed(1)}%)`}
            />
          )}
          {boundaryExitPctOfTotal > 0 && (
            <div
              className="segment segment-exit"
              style={{ width: `${boundaryExitPctOfTotal}%` }}
              title={`Likely boundary exit: ${tracking.likely_boundary_exit_frames} frames (${boundaryExitPctOfTotal.toFixed(1)}%)`}
            />
          )}
        </div>
        <div className="segment-legend">
          <span>
            <i className="dot dot-tracked" /> Tracked ({tracking.tracked_frames})
          </span>
          <span>
            <i className="dot dot-waiting" /> Waiting ({tracking.waiting_frames})
          </span>
          <span>
            <i className="dot dot-lost" /> Ordinary Lost (
            {tracking.ordinary_lost_frames})
          </span>
          <span>
            <i className="dot dot-exit" /> Boundary Exit (
            {tracking.likely_boundary_exit_frames})
          </span>
        </div>
      </div>

      <div className="stat-tiles">
        <div className="stat-tile">
          <span className="stat-label">Total Frames</span>
          <strong className="stat-value">{tracking.total_frames}</strong>
        </div>
        <div className="stat-tile">
          <span className="stat-label">Tracked Frames</span>
          <strong className="stat-value">{tracking.tracked_frames}</strong>
        </div>
        <div className="stat-tile">
          <span className="stat-label">Waiting Frames</span>
          <strong className="stat-value">{tracking.waiting_frames}</strong>
        </div>
        <div className="stat-tile">
          <span className="stat-label">Boundary Exit Frames</span>
          <strong className="stat-value">
            {tracking.likely_boundary_exit_frames}
          </strong>
        </div>
        <div className="stat-tile">
          <span className="stat-label">Lost Frames (Total)</span>
          <strong className="stat-value">{tracking.lost_frames}</strong>
        </div>
        <div className="stat-tile">
          <span className="stat-label">Frames w/ Angles</span>
          <strong className="stat-value">
            {movementStats.frames_with_any_metric}
          </strong>
        </div>
        <div className="stat-tile">
          <span className="stat-label">Video FPS</span>
          <strong className="stat-value">{formatFps(tracking.fps)}</strong>
        </div>
      </div>

      <div className="note-banner">
        <strong>Boundary-exit assessment:</strong> {tracking.boundary_exit_note}
      </div>
    </section>
  );
}
