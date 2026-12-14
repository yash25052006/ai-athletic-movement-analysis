export type SelectionStrategy = "rightmost" | "leftmost" | "largest";

export interface HealthResponse {
  status: string;
  service: string;
  supported_video_extensions: string[];
  max_upload_bytes: number;
  output_directory: string;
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

export interface AnalyzeResponse {
  status: string;
  video: VideoMetadata;
  tracking: TrackingMetrics;
  movement_statistics: MovementStatistics;
  feedback: FeedbackPayload;
}

export interface AnalysisRequestOptions {
  file: File;
  strategy: SelectionStrategy;
  confidenceThreshold: number;
  minSamples: number;
}
