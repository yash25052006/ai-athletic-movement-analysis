import { useRef, useState } from "react";
import type { ChangeEvent, DragEvent, FormEvent } from "react";
import type { UploadProgress } from "../api/client";
import type { AnalysisJobSnapshot, SelectionStrategy } from "../types/analysis";
import { formatBytes } from "../utils/format";

export type RequestPhase = "idle" | "uploading" | "analyzing";

interface UploadPanelProps {
  supportedExtensions: string[];
  maxUploadBytes: number | null;
  phase: RequestPhase;
  uploadProgress: UploadProgress | null;
  jobProgress: AnalysisJobSnapshot | null;
  elapsedSeconds: number;
  errorMessage: string | null;
  onDismissError: () => void;
  onSubmit: (params: {
    file: File;
    strategy: SelectionStrategy;
    confidenceThreshold: number;
    minSamples: number;
  }) => void;
  onCancel: () => void;
}

const DEFAULT_EXTENSIONS = [".mp4", ".avi", ".mov", ".mkv"];
const DEFAULT_STRATEGY: SelectionStrategy = "rightmost";
const DEFAULT_CONFIDENCE = 0.3;
const DEFAULT_MIN_SAMPLES = 3;

function getFileFormatLabel(file: File): string {
  const dotIdx = file.name.lastIndexOf(".");
  if (dotIdx >= 0 && dotIdx < file.name.length - 1) {
    return file.name.slice(dotIdx + 1).toUpperCase();
  }
  if (file.type && file.type.includes("/")) {
    return file.type.split("/")[1].toUpperCase();
  }
  return "VIDEO";
}

function formatElapsed(totalSeconds: number): string {
  const mins = Math.floor(totalSeconds / 60);
  const secs = totalSeconds % 60;
  if (mins === 0) {
    return `${secs}s`;
  }
  return `${mins}m ${String(secs).padStart(2, "0")}s`;
}

export function UploadPanel({
  supportedExtensions,
  maxUploadBytes,
  phase,
  uploadProgress,
  jobProgress,
  elapsedSeconds,
  errorMessage,
  onDismissError,
  onSubmit,
  onCancel,
}: UploadPanelProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);

  const [strategy, setStrategy] = useState<SelectionStrategy>(DEFAULT_STRATEGY);
  const [confidenceThreshold, setConfidenceThreshold] =
    useState<number>(DEFAULT_CONFIDENCE);
  const [minSamples, setMinSamples] = useState<number>(DEFAULT_MIN_SAMPLES);

  const allowedExts =
    supportedExtensions.length > 0 ? supportedExtensions : DEFAULT_EXTENSIONS;
  const isBusy = phase !== "idle";
  const uploadPercent = uploadProgress?.percent ?? 0;
  const serverPercent =
    phase === "analyzing" && jobProgress?.progress_percent !== null && jobProgress?.progress_percent !== undefined
      ? jobProgress.progress_percent
      : null;
  const hasRealServerPercent = serverPercent !== null;
  const barPercent =
    phase === "uploading"
      ? uploadPercent
      : hasRealServerPercent
        ? serverPercent
        : 100;
  const currentStage = jobProgress?.stage ?? "queued";
  const isPrepActive =
    phase === "analyzing" &&
    (currentStage === "queued" ||
      currentStage === "validating_video" ||
      currentStage === "loading_model");
  const isPrepDone =
    phase === "analyzing" &&
    (currentStage === "pose_tracking" ||
      currentStage === "kinematics" ||
      currentStage === "feedback" ||
      currentStage === "completed");
  const isTrackingActive =
    phase === "analyzing" && currentStage === "pose_tracking";
  const isTrackingDone =
    phase === "analyzing" &&
    (currentStage === "kinematics" ||
      currentStage === "feedback" ||
      currentStage === "completed");
  const isKinematicsActive =
    phase === "analyzing" &&
    (currentStage === "kinematics" || currentStage === "feedback");
  const isKinematicsDone =
    phase === "analyzing" && currentStage === "completed";

  const validateAndSelectFile = (file: File | null) => {
    onDismissError();
    if (!file) {
      setSelectedFile(null);
      setValidationError(null);
      return;
    }

    const dotIdx = file.name.lastIndexOf(".");
    const ext = dotIdx >= 0 ? file.name.slice(dotIdx).toLowerCase() : "";
    if (!allowedExts.includes(ext)) {
      setSelectedFile(null);
      setValidationError(
        `Unsupported file extension '${ext || "(none)"}'. Accepted formats: ${allowedExts.join(", ")}.`
      );
      return;
    }

    if (file.size === 0) {
      setSelectedFile(null);
      setValidationError("The selected video file is empty (0 bytes).");
      return;
    }

    if (maxUploadBytes !== null && file.size > maxUploadBytes) {
      setSelectedFile(null);
      setValidationError(
        `File size (${formatBytes(file.size)}) exceeds the server limit of ${formatBytes(maxUploadBytes)}.`
      );
      return;
    }

    setValidationError(null);
    setSelectedFile(file);
  };

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0] ?? null;
    validateAndSelectFile(file);
    event.target.value = "";
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    if (isBusy) {
      return;
    }
    const file = event.dataTransfer.files?.[0] ?? null;
    validateAndSelectFile(file);
  };

  const handleClearFile = () => {
    if (isBusy) {
      return;
    }
    setSelectedFile(null);
    setValidationError(null);
    onDismissError();
  };

  const handleResetDefaults = () => {
    setStrategy(DEFAULT_STRATEGY);
    setConfidenceThreshold(DEFAULT_CONFIDENCE);
    setMinSamples(DEFAULT_MIN_SAMPLES);
  };

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    if (isBusy) {
      return;
    }
    if (!selectedFile) {
      setValidationError("Select a video file before running analysis.");
      return;
    }
    if (
      !Number.isFinite(confidenceThreshold) ||
      confidenceThreshold < 0 ||
      confidenceThreshold > 1
    ) {
      setValidationError("Confidence threshold must be between 0.0 and 1.0.");
      return;
    }
    if (!Number.isInteger(minSamples) || minSamples < 1) {
      setValidationError("Minimum comparison samples must be at least 1.");
      return;
    }

    setValidationError(null);
    onSubmit({
      file: selectedFile,
      strategy,
      confidenceThreshold,
      minSamples,
    });
  };

  const activeError = validationError ?? errorMessage;
  const isModifiedSettings =
    strategy !== DEFAULT_STRATEGY ||
    confidenceThreshold !== DEFAULT_CONFIDENCE ||
    minSamples !== DEFAULT_MIN_SAMPLES;

  return (
    <section className="card upload-card" aria-label="Video Upload and Analysis">
      <div className="card-header">
        <div>
          <h2 className="card-title">Upload Movement Video</h2>
          <p className="card-subtitle">
            Drop a sprint or athletic clip to run 2D pose tracking and
            measurement-grounded kinematic analysis.
          </p>
        </div>
        <span className="badge badge-neutral">
          Max {maxUploadBytes !== null ? formatBytes(maxUploadBytes) : "100 MB"}
        </span>
      </div>

      <form onSubmit={handleSubmit} className="upload-form">
        <input
          ref={fileInputRef}
          type="file"
          accept={allowedExts.join(",")}
          onChange={handleFileChange}
          disabled={isBusy}
          className="sr-only"
          aria-label="Choose movement video file"
        />

        {!selectedFile ? (
          <div
            className={`dropzone ${isDragging ? "dropzone-active" : ""} ${isBusy ? "dropzone-disabled" : ""}`}
            onDragOver={(event) => {
              event.preventDefault();
              if (!isBusy) {
                setIsDragging(true);
              }
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            onClick={() => {
              if (!isBusy) {
                fileInputRef.current?.click();
              }
            }}
            role="button"
            tabIndex={isBusy ? -1 : 0}
            onKeyDown={(event) => {
              if (!isBusy && (event.key === "Enter" || event.key === " ")) {
                event.preventDefault();
                fileInputRef.current?.click();
              }
            }}
          >
            <div className="dropzone-icon-ring" aria-hidden="true">
              <svg
                viewBox="0 0 24 24"
                width="26"
                height="26"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
              >
                <path
                  d="M12 16V4m0 0-4 4m4-4 4 4"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
                <path
                  d="M20 16.5v2a1.5 1.5 0 0 1-1.5 1.5h-13A1.5 1.5 0 0 1 4 18.5v-2"
                  strokeLinecap="round"
                />
              </svg>
            </div>
            <div className="dropzone-empty">
              <strong>Drag &amp; drop a movement video here</strong>
              <span>or click to choose a file from your device</span>
            </div>
            <div className="format-chips" aria-label="Supported video formats">
              {allowedExts.map((ext) => (
                <span key={ext} className="format-chip">
                  {ext.replace(".", "").toUpperCase()}
                </span>
              ))}
            </div>
          </div>
        ) : (
          <div
            className={`selected-file-card ${isDragging ? "dropzone-active" : ""}`}
            onDragOver={(event) => {
              event.preventDefault();
              if (!isBusy) {
                setIsDragging(true);
              }
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
          >
            <div className="selected-file-main">
              <div className="file-icon-badge" aria-hidden="true">
                <svg
                  viewBox="0 0 24 24"
                  width="22"
                  height="22"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                >
                  <rect x="3" y="5" width="14" height="14" rx="2" />
                  <path
                    d="m17 10 4-2.5v9L17 14"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              </div>
              <div className="selected-file-info">
                <strong className="file-name" title={selectedFile.name}>
                  {selectedFile.name}
                </strong>
                <div className="selected-file-meta">
                  <span className="badge badge-info">
                    {getFileFormatLabel(selectedFile)}
                  </span>
                  <span>{formatBytes(selectedFile.size)}</span>
                </div>
              </div>
            </div>

            {!isBusy && (
              <div className="selected-file-actions">
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => fileInputRef.current?.click()}
                >
                  Replace
                </button>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={handleClearFile}
                  aria-label="Remove selected file"
                >
                  Remove
                </button>
              </div>
            )}
          </div>
        )}

        <div className="advanced-section">
          <button
            type="button"
            className="advanced-toggle"
            aria-expanded={showAdvanced}
            aria-controls="advanced-analysis-settings"
            onClick={() => setShowAdvanced((prev) => !prev)}
          >
            <span className="advanced-toggle-title">
              <svg
                viewBox="0 0 20 20"
                width="16"
                height="16"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.7"
                aria-hidden="true"
              >
                <path
                  d="M4 6h12M4 10h12M4 14h12"
                  strokeLinecap="round"
                />
                <circle cx="7" cy="6" r="1.5" fill="currentColor" />
                <circle cx="13" cy="10" r="1.5" fill="currentColor" />
                <circle cx="9" cy="14" r="1.5" fill="currentColor" />
              </svg>
              Advanced Analysis Settings
              {isModifiedSettings && (
                <span className="badge badge-info">Custom</span>
              )}
            </span>
            <span className="advanced-toggle-meta">
              <span className="advanced-summary">
                {strategy} &middot; conf {confidenceThreshold.toFixed(2)} &middot;
                min {minSamples}
              </span>
              <svg
                viewBox="0 0 20 20"
                width="16"
                height="16"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                className={`chevron ${showAdvanced ? "chevron-open" : ""}`}
                aria-hidden="true"
              >
                <path
                  d="m6 8 4 4 4-4"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </span>
          </button>

          {showAdvanced && (
            <div id="advanced-analysis-settings" className="advanced-body">
              <div className="params-grid">
                <label className="field">
                  <span className="field-label">Target Selection Strategy</span>
                  <select
                    value={strategy}
                    onChange={(event) =>
                      setStrategy(event.target.value as SelectionStrategy)
                    }
                    disabled={isBusy}
                  >
                    <option value="rightmost">Rightmost (default)</option>
                    <option value="leftmost">Leftmost</option>
                    <option value="largest">Largest</option>
                  </select>
                  <span className="field-hint">
                    Chooses which athlete to lock onto when multiple people
                    appear in the initial frame.
                  </span>
                </label>

                <label className="field">
                  <div className="field-label-row">
                    <span className="field-label">
                      Keypoint Confidence Threshold
                    </span>
                    <span className="field-value-pill">
                      {confidenceThreshold.toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min="0.05"
                    max="0.95"
                    step="0.05"
                    value={confidenceThreshold}
                    onChange={(event) =>
                      setConfidenceThreshold(Number(event.target.value))
                    }
                    disabled={isBusy}
                  />
                  <span className="field-hint">
                    Minimum pose landmark score (0.05–0.95) included in angle
                    calculations.
                  </span>
                </label>

                <label className="field">
                  <span className="field-label">
                    Minimum Comparison Samples
                  </span>
                  <input
                    type="number"
                    min={1}
                    max={1000}
                    step={1}
                    value={minSamples}
                    onChange={(event) => {
                      const parsed = Number.parseInt(event.target.value, 10);
                      setMinSamples(Number.isNaN(parsed) ? 1 : parsed);
                    }}
                    disabled={isBusy}
                  />
                  <span className="field-hint">
                    Valid samples required on both left and right sides before
                    comparing means.
                  </span>
                </label>
              </div>

              {isModifiedSettings && !isBusy && (
                <div className="advanced-footer">
                  <button
                    type="button"
                    className="btn-link"
                    onClick={handleResetDefaults}
                  >
                    Reset to defaults
                  </button>
                </div>
              )}
            </div>
          )}
        </div>

        {isBusy && (
          <div className="progress-panel" role="status" aria-live="polite">
            <div className="progress-top">
              <div className="progress-title-group">
                <span className="spinner" aria-hidden="true" />
                <div>
                  <strong className="progress-title">
                    {phase === "uploading"
                      ? `Uploading video (${uploadPercent}%)`
                      : hasRealServerPercent
                        ? `Analyzing video (${serverPercent.toFixed(0)}%)`
                        : "Preparing video analysis"}
                  </strong>
                  <p className="progress-caption">
                    {phase === "uploading"
                      ? uploadProgress
                        ? `${formatBytes(uploadProgress.loadedBytes)} of ${formatBytes(uploadProgress.totalBytes)} sent`
                        : "Transferring video to analysis endpoint..."
                      : jobProgress
                        ? `${jobProgress.stage_label} (${jobProgress.execution_device.toUpperCase()})`
                        : "Submitting analysis job to server..."}
                  </p>
                </div>
              </div>
              {phase === "analyzing" && (
                <span className="elapsed-pill" aria-label="Elapsed time">
                  Elapsed{" "}
                  {formatElapsed(
                    jobProgress
                      ? Math.floor(jobProgress.elapsed_sec)
                      : elapsedSeconds
                  )}
                </span>
              )}
            </div>

            <div className="progress-track">
              <div
                className={`progress-fill ${phase === "analyzing" && !hasRealServerPercent ? "progress-indeterminate" : ""}`}
                style={{
                  width: `${barPercent}%`,
                }}
              />
            </div>

            <ol className="stage-checklist">
              <li
                className={
                  phase === "uploading" ? "stage-active" : "stage-done"
                }
              >
                <span className="stage-indicator" aria-hidden="true" />
                <div>
                  <strong>1. Video Upload</strong>
                  <span>
                    {phase === "uploading"
                      ? `In progress (${uploadPercent}%)`
                      : "Completed"}
                  </span>
                </div>
              </li>
              <li
                className={
                  isPrepDone
                    ? "stage-done"
                    : isPrepActive
                      ? "stage-active"
                      : "stage-pending"
                }
              >
                <span className="stage-indicator" aria-hidden="true" />
                <div>
                  <strong>2. Stream Validation &amp; Model Initialization</strong>
                  <span>
                    {isPrepDone
                      ? `Ready (${jobProgress?.execution_provider ?? "CPUExecutionProvider"})`
                      : isPrepActive
                        ? jobProgress?.stage_label ?? "Preparing pipeline..."
                        : "Waiting for upload"}
                  </span>
                </div>
              </li>
              <li
                className={
                  isTrackingDone
                    ? "stage-done"
                    : isTrackingActive
                      ? "stage-active"
                      : "stage-pending"
                }
              >
                <span className="stage-indicator" aria-hidden="true" />
                <div>
                  <strong>3. Pose Estimation, Tracking &amp; Video Annotation</strong>
                  <span>
                    {isTrackingDone
                      ? `Completed (${jobProgress?.total_frames ?? jobProgress?.processed_frames ?? 0} frames)`
                      : isTrackingActive && jobProgress
                        ? jobProgress.total_frames
                          ? `Frame ${jobProgress.processed_frames} of ${jobProgress.total_frames} (${serverPercent?.toFixed(0) ?? 0}%)`
                          : `Processed ${jobProgress.processed_frames} frames`
                        : "Waiting for stream validation"}
                  </span>
                </div>
              </li>
              <li
                className={
                  isKinematicsDone
                    ? "stage-done"
                    : isKinematicsActive
                      ? "stage-active"
                      : "stage-pending"
                }
              >
                <span className="stage-indicator" aria-hidden="true" />
                <div>
                  <strong>4. Joint Angles &amp; Neutral Feedback</strong>
                  <span>
                    {isKinematicsDone
                      ? "Completed"
                      : isKinematicsActive
                        ? jobProgress?.stage_label ?? "Computing angles..."
                        : "Waiting for pose tracking"}
                  </span>
                </div>
              </li>
            </ol>
          </div>
        )}

        {activeError && (
          <div className="alert alert-error" role="alert">
            <svg
              viewBox="0 0 20 20"
              width="18"
              height="18"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
              className="alert-icon"
              aria-hidden="true"
            >
              <circle cx="10" cy="10" r="8" />
              <path d="M10 6v4m0 3.5h.01" strokeLinecap="round" />
            </svg>
            <div className="alert-body">
              <strong>Unable to complete analysis</strong>
              <p>{activeError}</p>
            </div>
            <button
              type="button"
              className="alert-dismiss"
              onClick={() => {
                setValidationError(null);
                onDismissError();
              }}
              aria-label="Dismiss error"
            >
              &times;
            </button>
          </div>
        )}

        <div className="form-actions">
          <button
            type="submit"
            className="btn btn-primary"
            disabled={isBusy || !selectedFile}
          >
            {phase === "uploading"
              ? `Uploading (${uploadPercent}%)...`
              : phase === "analyzing"
                ? hasRealServerPercent
                  ? `Analyzing (${serverPercent.toFixed(0)}%)...`
                  : `Analyzing (${formatElapsed(elapsedSeconds)})...`
                : "Analyze Movement Video"}
          </button>
          {isBusy && (
            <button
              type="button"
              className="btn btn-secondary"
              onClick={onCancel}
            >
              Cancel
            </button>
          )}
        </div>
      </form>
    </section>
  );
}
