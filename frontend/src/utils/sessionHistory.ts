import type { AnalyzeResponse, PreviousSessionSummary } from "../types/analysis";

const STORAGE_KEY = "ai_athletic_movement_sessions_v1";
const MAX_STORED_SESSIONS = 10;

export function toSessionSummary(
  analysis: AnalyzeResponse
): PreviousSessionSummary {
  return {
    session_id: analysis.video.annotated_video_filename,
    analyzed_at: analysis.analyzed_at ?? new Date().toISOString(),
    original_filename: analysis.video.original_filename,
    total_frames: analysis.tracking.total_frames,
    tracked_frames: analysis.tracking.tracked_frames,
    frames_with_any_metric: analysis.movement_statistics.frames_with_any_metric,
    tracking_percentage: analysis.tracking.tracking_percentage,
    left_knee_mean_deg: analysis.feedback.left_knee.mean_deg,
    right_knee_mean_deg: analysis.feedback.right_knee.mean_deg,
    left_hip_mean_deg: analysis.feedback.left_hip.mean_deg,
    right_hip_mean_deg: analysis.feedback.right_hip.mean_deg,
    trunk_mean_deg: analysis.feedback.trunk.mean_deg,
  };
}

export function loadStoredSessions(): PreviousSessionSummary[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) {
      return [];
    }
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) {
      return [];
    }
    return parsed.filter(
      (item): item is PreviousSessionSummary =>
        typeof item === "object" &&
        item !== null &&
        typeof item.session_id === "string" &&
        typeof item.original_filename === "string"
    );
  } catch {
    return [];
  }
}

export function recordCompletedSession(
  analysis: AnalyzeResponse
): PreviousSessionSummary[] {
  const entry = toSessionSummary(analysis);
  const existing = loadStoredSessions().filter(
    (item) => item.session_id !== entry.session_id
  );
  const updated = [...existing, entry].slice(-MAX_STORED_SESSIONS);
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
  } catch {
    // Ignore storage quota/privacy-mode errors.
  }
  return updated;
}

export function getPreviousSessionsForAnalysis(
  currentAnalysis: AnalyzeResponse
): PreviousSessionSummary[] {
  const currentId = currentAnalysis.video.annotated_video_filename;
  return loadStoredSessions().filter((item) => item.session_id !== currentId);
}
