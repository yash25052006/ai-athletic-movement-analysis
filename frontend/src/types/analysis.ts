export type SelectionStrategy = "rightmost" | "leftmost" | "largest";

export interface RuntimeDeviceInfo {
  device: string;
  execution_provider: string;
  available_providers: string[];
  cuda_available: boolean;
  fallback_reason: string | null;
  model_loaded?: boolean;
}

export interface HealthResponse {
  status: string;
  service: string;
  supported_video_extensions: string[];
  max_upload_bytes: number;
  output_directory: string;
  runtime?: RuntimeDeviceInfo;
}

export interface MetricStats {
  valid_count: number;
  min_deg: number | null;
  max_deg: number | null;
  mean_deg: number | null;
}

export interface MetricFeedback {
  metric_key: string;
  label: string;
  valid_count: number;
  min_deg: number | null;
  max_deg: number | null;
  mean_deg: number | null;
  description: string;
}

export interface BilateralComparison {
  joint: string;
  left_valid_count: number;
  right_valid_count: number;
  min_samples_required: number;
  comparable: boolean;
  left_mean_deg: number | null;
  right_mean_deg: number | null;
  mean_difference_deg: number | null;
  abs_mean_difference_deg: number | null;
  description: string;
}

export interface AnalysisLimitations {
  camera_angle_2d: string;
  movement_phase: string;
  visibility: string;
}

export interface VideoMetadata {
  original_filename: string;
  size_bytes: number;
  strategy: SelectionStrategy;
  confidence_threshold: number;
  min_comparison_samples: number;
  fps: number | null;
  annotated_video_filename: string;
  annotated_video_path: string;
  annotated_video_url: string;
}

export interface TrackingMetrics {
  total_frames: number;
  waiting_frames: number;
  tracked_frames: number;
  lost_frames: number;
  ordinary_lost_frames: number;
  likely_boundary_exit_frames: number;
  tracking_percentage: number;
  boundary_exit_note: string;
  fps: number | null;
}

export interface MovementStatistics {
  total_frames: number;
  frames_with_any_metric: number;
  left_knee_angle_deg: MetricStats;
  right_knee_angle_deg: MetricStats;
  left_hip_angle_deg: MetricStats;
  right_hip_angle_deg: MetricStats;
  trunk_inclination_deg: MetricStats;
}

export interface FeedbackPayload {
  total_frames: number;
  frames_with_any_metric: number;
  min_comparison_samples: number;
  left_knee: MetricFeedback;
  right_knee: MetricFeedback;
  left_hip: MetricFeedback;
  right_hip: MetricFeedback;
  trunk: MetricFeedback;
  knee_comparison: BilateralComparison;
  hip_comparison: BilateralComparison;
  limitations: AnalysisLimitations;
  summary_text: string;
}

export interface ProcessingTelemetry {
  total_time_sec: number;
  video_tracking_sec: number;
  inference_sec: number;
  kinematics_sec: number;
  feedback_sec: number;
  effective_fps: number;
  det_calls: number;
  pose_calls: number;
  execution_device: string;
  execution_provider: string;
  video_codec: string;
  model_reused: boolean;
}

export interface PreviousSessionSummary {
  session_id: string;
  analyzed_at: string;
  original_filename: string;
  total_frames: number;
  tracked_frames: number;
  frames_with_any_metric: number;
  tracking_percentage: number | null;
  left_knee_mean_deg: number | null;
  right_knee_mean_deg: number | null;
  left_hip_mean_deg: number | null;
  right_hip_mean_deg: number | null;
  trunk_mean_deg: number | null;
}

export interface AnalyzeResponse {
  status: string;
  analyzed_at?: string;
  video: VideoMetadata;
  tracking: TrackingMetrics;
  movement_statistics: MovementStatistics;
  feedback: FeedbackPayload;
  processing?: ProcessingTelemetry;
}

export type AnalysisStage =
  | "queued"
  | "validating_video"
  | "loading_model"
  | "pose_tracking"
  | "kinematics"
  | "feedback"
  | "completed"
  | "failed"
  | "cancelled";

export interface AnalysisJobSnapshot {
  job_id: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  stage: AnalysisStage;
  stage_label: string;
  processed_frames: number;
  total_frames: number | null;
  progress_percent: number | null;
  elapsed_sec: number;
  execution_device: string;
  execution_provider: string;
  result?: AnalyzeResponse;
  error?: {
    status_code: number;
    detail: string;
  };
}

export interface AnalysisRequestOptions {
  file: File;
  strategy: SelectionStrategy;
  confidenceThreshold: number;
  minSamples: number;
}
