import { useCallback, useEffect, useRef, useState } from "react";
import {
  API_BASE_URL,
  ApiClientError,
  analyzeVideoWithProgress,
  downloadPerformanceReportPdf,
  fetchHealth,
} from "./api/client";
import type { UploadProgress } from "./api/client";
import { AnnotatedVideoPlayer } from "./components/AnnotatedVideoPlayer";
import { BilateralComparisonCard } from "./components/BilateralComparisonCard";
import { LimitationsPanel } from "./components/LimitationsPanel";
import { MetricsGrid } from "./components/MetricsGrid";
import { TrackingCard } from "./components/TrackingCard";
import { UploadPanel } from "./components/UploadPanel";
import type { RequestPhase } from "./components/UploadPanel";
import type {
  AnalysisJobSnapshot,
  AnalyzeResponse,
  HealthResponse,
  SelectionStrategy,
} from "./types/analysis";
import { formatFps, formatPercent } from "./utils/format";
import {
  getPreviousSessionsForAnalysis,
  recordCompletedSession,
} from "./utils/sessionHistory";

type HealthState =
  | { status: "checking" }
  | { status: "online"; data: HealthResponse }
  | { status: "offline"; message: string };

export function App() {
  const [health, setHealth] = useState<HealthState>({ status: "checking" });
  const [phase, setPhase] = useState<RequestPhase>("idle");
  const [uploadProgress, setUploadProgress] = useState<UploadProgress | null>(
    null
  );
  const [jobProgress, setJobProgress] = useState<AnalysisJobSnapshot | null>(
    null
  );
  const [elapsedSeconds, setElapsedSeconds] = useState<number>(0);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [analysisResult, setAnalysisResult] = useState<AnalyzeResponse | null>(
    null
  );
  const [isDownloadingPdf, setIsDownloadingPdf] = useState(false);
  const [pdfErrorMessage, setPdfErrorMessage] = useState<string | null>(null);

  const abortControllerRef = useRef<AbortController | null>(null);

  const loadHealth = useCallback(async () => {
    setHealth({ status: "checking" });
    try {
      const data = await fetchHealth();
      setHealth({ status: "online", data });
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Backend health check failed.";
      setHealth({ status: "offline", message });
    }
  }, []);

  useEffect(() => {
    void loadHealth();
  }, [loadHealth]);

  useEffect(() => {
    if (phase !== "analyzing") {
      setElapsedSeconds(0);
      return;
    }
    const startedAt = Date.now();
    const timerId = window.setInterval(() => {
      setElapsedSeconds(Math.floor((Date.now() - startedAt) / 1000));
    }, 500);
    return () => window.clearInterval(timerId);
  }, [phase]);

  const handleAnalyzeSubmit = async (params: {
    file: File;
    strategy: SelectionStrategy;
    confidenceThreshold: number;
    minSamples: number;
  }) => {
    if (phase !== "idle") {
      return;
    }

    abortControllerRef.current?.abort();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setErrorMessage(null);
    setPdfErrorMessage(null);
    setUploadProgress(null);
    setJobProgress(null);
    setPhase("uploading");

    try {
      const response = await analyzeVideoWithProgress(params, {
        signal: controller.signal,
        onUploadProgress: (progress) => {
          setUploadProgress(progress);
        },
        onUploadComplete: () => {
          setPhase("analyzing");
        },
        onJobProgress: (snapshot) => {
          setPhase("analyzing");
          setJobProgress(snapshot);
        },
      });
      setAnalysisResult(response);
      recordCompletedSession(response);
      setPhase("idle");
      setUploadProgress(null);
      setJobProgress(null);
      if (health.status !== "online") {
        void loadHealth();
      }
    } catch (err) {
      setPhase("idle");
      setUploadProgress(null);
      setJobProgress(null);
      if (err instanceof ApiClientError) {
        setErrorMessage(err.message);
      } else if (err instanceof Error) {
        setErrorMessage(err.message);
      } else {
        setErrorMessage("Unexpected error while communicating with the API.");
      }
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
    }
  };

  const handleCancel = () => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    setPhase("idle");
    setUploadProgress(null);
    setJobProgress(null);
  };

  const handleDownloadPdfReport = async () => {
    if (!analysisResult || isDownloadingPdf) {
      return;
    }
    setIsDownloadingPdf(true);
    setPdfErrorMessage(null);
    try {
      const previousSessions = getPreviousSessionsForAnalysis(analysisResult);
      const { blob, filename } = await downloadPerformanceReportPdf(
        analysisResult,
        previousSessions
      );
      const objectUrl = window.URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = objectUrl;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => window.URL.revokeObjectURL(objectUrl), 1000);
    } catch (err) {
      if (err instanceof ApiClientError || err instanceof Error) {
        setPdfErrorMessage(err.message);
      } else {
        setPdfErrorMessage("Failed to generate the athlete PDF report.");
      }
    } finally {
      setIsDownloadingPdf(false);
    }
  };

  const previousSessionCount = analysisResult
    ? getPreviousSessionsForAnalysis(analysisResult).length
    : 0;

  const supportedExtensions =
    health.status === "online"
      ? health.data.supported_video_extensions
      : [".mp4", ".avi", ".mov", ".mkv"];
  const maxUploadBytes =
    health.status === "online" ? health.data.max_upload_bytes : null;
  const endpointDisplay = API_BASE_URL ? `${API_BASE_URL}/analyze` : "/analyze";

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-mark" aria-hidden="true">
              <svg
                viewBox="0 0 24 24"
                width="22"
                height="22"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
              >
                <circle cx="12" cy="5" r="2" />
                <path
                  d="M9 10l3-1 3 2m-3-2v6l-3 5m3-5l4 4"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </div>
            <div>
              <h1>AI Athletic Movement Analysis</h1>
              <p>
                2D Pose Tracking, Joint Kinematics &amp; Measurement-Grounded
                Feedback
              </p>
            </div>
          </div>

          <div className="api-status-wrap">
            <span
              className={`status-pill ${
                health.status === "online"
                  ? "status-online"
                  : health.status === "offline"
                    ? "status-offline"
                    : "status-checking"
              }`}
              title={
                health.status === "offline"
                  ? health.message
                  : API_BASE_URL
                    ? `Connected to ${API_BASE_URL}`
                    : "Connected to FastAPI backend"
              }
            >
              <span className="status-dot" />
              {health.status === "online"
                ? API_BASE_URL
                  ? `API Online (${API_BASE_URL})`
                  : "API Online"
                : health.status === "offline"
                  ? "API Unreachable"
                  : "Checking API..."}
            </span>
            {health.status === "offline" && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => void loadHealth()}
              >
                Retry
              </button>
            )}
          </div>
        </div>
      </header>

      <main className="dashboard">
        <div className="dashboard-grid">
          <div className="column-primary">
            <UploadPanel
              supportedExtensions={supportedExtensions}
              maxUploadBytes={maxUploadBytes}
              phase={phase}
              uploadProgress={uploadProgress}
              jobProgress={jobProgress}
              elapsedSeconds={elapsedSeconds}
              errorMessage={errorMessage}
              onDismissError={() => setErrorMessage(null)}
              onSubmit={handleAnalyzeSubmit}
              onCancel={handleCancel}
            />

            {analysisResult ? (
              <AnnotatedVideoPlayer
                video={analysisResult.video}
                processing={analysisResult.processing}
              />
            ) : (
              <section className="card empty-state">
                <div className="empty-state-header">
                  <h2>How the Analysis Pipeline Works</h2>
                  <span className="badge badge-neutral">
                    Endpoint: <code>{endpointDisplay}</code>
                  </span>
                </div>
                <p>
                  Upload an athletic movement video to run the backend pipeline.
                  All displayed counts, joint angles, overlays, and feedback
                  come directly from your processed video.
                </p>
                <ol className="pipeline-steps">
                  <li>
                    <span className="step-num">1</span>
                    <div>
                      <strong>Pose Tracking</strong>
                      <p>
                        Acquires and tracks the target athlete across video
                        frames using RTMLib (GPU when available, CPU fallback).
                      </p>
                    </div>
                  </li>
                  <li>
                    <span className="step-num">2</span>
                    <div>
                      <strong>Angle Extraction</strong>
                      <p>
                        Computes left/right knee, left/right hip, and trunk
                        inclination angles in degrees.
                      </p>
                    </div>
                  </li>
                  <li>
                    <span className="step-num">3</span>
                    <div>
                      <strong>Neutral Feedback</strong>
                      <p>
                        Validates statistics, gates bilateral comparisons by
                        sample count, and reports 2D limitations.
                      </p>
                    </div>
                  </li>
                </ol>
              </section>
            )}
          </div>

          {analysisResult && (
            <div className="column-results fade-in-up">
              <section
                className="card report-cta-card"
                aria-label="Athlete Performance PDF Report"
              >
                <div className="report-cta-content">
                  <div>
                    <div className="report-cta-badges">
                      <span className="badge badge-info">A4 Printable PDF</span>
                      <span className="badge badge-neutral">
                        {previousSessionCount > 0
                          ? `Includes ${previousSessionCount} prior session${previousSessionCount === 1 ? "" : "s"} comparison`
                          : "Baseline Session Report"}
                      </span>
                    </div>
                    <h2 className="card-title">
                      Athlete-Friendly Performance Report
                    </h2>
                    <p className="card-subtitle">
                      Generates a clear PDF report from your actual video
                      measurements with summary insights, joint angle charts,
                      practical drills, and limitations.
                    </p>
                  </div>
                  <button
                    type="button"
                    className="btn btn-primary report-download-btn"
                    onClick={() => void handleDownloadPdfReport()}
                    disabled={isDownloadingPdf}
                  >
                    <svg
                      viewBox="0 0 20 20"
                      width="17"
                      height="17"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="1.9"
                      aria-hidden="true"
                    >
                      <path
                        d="M10 3v9m0 0-3.5-3.5M10 12l3.5-3.5M4 15.5h12"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                    {isDownloadingPdf
                      ? "Generating PDF Report..."
                      : "Download Athlete Performance Report (PDF)"}
                  </button>
                </div>

                {pdfErrorMessage && (
                  <div className="alert alert-error report-cta-error" role="alert">
                    <div className="alert-body">
                      <strong>PDF Report Error</strong>
                      <p>{pdfErrorMessage}</p>
                    </div>
                    <button
                      type="button"
                      className="alert-dismiss"
                      onClick={() => setPdfErrorMessage(null)}
                      aria-label="Dismiss PDF report error"
                    >
                      &times;
                    </button>
                  </div>
                )}
              </section>

              <div
                className="kpi-strip"
                aria-label="Analysis Summary Highlights"
              >
                <div className="kpi-card">
                  <span className="kpi-label">In-Frame Coverage</span>
                  <strong className="kpi-value">
                    {formatPercent(analysisResult.tracking.tracking_percentage)}
                  </strong>
                  <span className="kpi-caption">
                    {analysisResult.tracking.tracked_frames}/
                    {Math.max(
                      0,
                      analysisResult.tracking.total_frames -
                        analysisResult.tracking.waiting_frames -
                        analysisResult.tracking.likely_boundary_exit_frames
                    )}{" "}
                    trackable frames
                  </span>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Tracked Frames</span>
                  <strong className="kpi-value">
                    {analysisResult.tracking.tracked_frames}
                    <span className="kpi-sub">
                      {" "}
                      / {analysisResult.tracking.total_frames}
                    </span>
                  </strong>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Frames w/ Angles</span>
                  <strong className="kpi-value">
                    {analysisResult.movement_statistics.frames_with_any_metric}
                  </strong>
                </div>
                <div className="kpi-card">
                  <span className="kpi-label">Source Frame Rate</span>
                  <strong className="kpi-value">
                    {formatFps(analysisResult.tracking.fps)}
                  </strong>
                </div>
              </div>

              <TrackingCard
                tracking={analysisResult.tracking}
                movementStats={analysisResult.movement_statistics}
              />
              <MetricsGrid feedback={analysisResult.feedback} />
              <BilateralComparisonCard feedback={analysisResult.feedback} />
              <LimitationsPanel
                limitations={analysisResult.feedback.limitations}
              />
            </div>
          )}
        </div>
      </main>
    </div>
  );
}

export default App;
