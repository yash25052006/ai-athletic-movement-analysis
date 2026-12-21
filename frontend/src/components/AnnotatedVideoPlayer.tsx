import { useEffect, useState } from "react";
import { resolveAnnotatedVideoUrl } from "../api/client";
import type { ProcessingTelemetry, VideoMetadata } from "../types/analysis";
import { formatBytes, formatFps } from "../utils/format";

interface AnnotatedVideoPlayerProps {
  video: VideoMetadata;
  processing?: ProcessingTelemetry;
}

export function AnnotatedVideoPlayer({
  video,
  processing,
}: AnnotatedVideoPlayerProps) {
  const videoUrl = resolveAnnotatedVideoUrl(video.annotated_video_url);
  const [playbackError, setPlaybackError] = useState(false);

  useEffect(() => {
    setPlaybackError(false);
  }, [videoUrl]);

  return (
    <section className="card video-card" aria-label="Annotated Video Playback">
      <div className="card-header">
        <div>
          <h2 className="card-title">Annotated Tracking Playback</h2>
          <p className="card-subtitle">
            {video.original_filename} &rarr; {video.annotated_video_filename}
          </p>
        </div>
        <a
          href={videoUrl}
          download={video.annotated_video_filename}
          className="btn btn-secondary btn-sm"
        >
          <svg
            viewBox="0 0 20 20"
            width="15"
            height="15"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.8"
            aria-hidden="true"
          >
            <path
              d="M10 3v9m0 0-3.5-3.5M10 12l3.5-3.5M4 15.5h12"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
          Download MP4
        </a>
      </div>

      <div className="video-stage">
        {playbackError ? (
          <div className="video-fallback">
            <p>
              This browser could not decode the annotated MPEG-4 video stream
              inline. Download the generated MP4 to inspect it in a local media
              player.
            </p>
            <a
              href={videoUrl}
              download={video.annotated_video_filename}
              className="btn btn-primary btn-sm"
            >
              Download {video.annotated_video_filename}
            </a>
          </div>
        ) : (
          <video
            key={videoUrl}
            src={videoUrl}
            controls
            playsInline
            preload="metadata"
            className="video-element"
            onError={() => setPlaybackError(true)}
          />
        )}
      </div>

      <dl className="meta-strip">
        <div className="meta-item">
          <dt>Source Size</dt>
          <dd>{formatBytes(video.size_bytes)}</dd>
        </div>
        <div className="meta-item">
          <dt>Frame Rate</dt>
          <dd>{formatFps(video.fps)}</dd>
        </div>
        <div className="meta-item">
          <dt>Strategy</dt>
          <dd>{video.strategy}</dd>
        </div>
        <div className="meta-item">
          <dt>Confidence Gate</dt>
          <dd>{video.confidence_threshold.toFixed(2)}</dd>
        </div>
        <div className="meta-item">
          <dt>Min Samples</dt>
          <dd>{video.min_comparison_samples}</dd>
        </div>
        {processing && (
          <>
            <div className="meta-item">
              <dt>Processing Time</dt>
              <dd>{processing.total_time_sec.toFixed(2)}s</dd>
            </div>
            <div className="meta-item">
              <dt>Backend Device</dt>
              <dd>{processing.execution_device.toUpperCase()}</dd>
            </div>
          </>
        )}
      </dl>
    </section>
  );
}
