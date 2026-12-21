import type {
  AnalysisJobSnapshot,
  AnalysisRequestOptions,
  AnalyzeResponse,
  HealthResponse,
  PreviousSessionSummary,
} from "../types/analysis";

export const DEFAULT_API_BASE_URL = "";

export const API_BASE_URL =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)
    ?.trim()
    .replace(/\/+$/, "") || DEFAULT_API_BASE_URL;

export class ApiClientError extends Error {
  readonly status: number | null;

  constructor(message: string, status: number | null = null) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
  }
}

function extractErrorDetail(rawText: string, fallback: string): string {
  if (!rawText) {
    return fallback;
  }
  try {
    const parsed = JSON.parse(rawText) as { detail?: unknown };
    if (typeof parsed.detail === "string" && parsed.detail.trim()) {
      return parsed.detail;
    }
    if (Array.isArray(parsed.detail) && parsed.detail.length > 0) {
      const messages = parsed.detail
        .map((item) => {
          if (
            typeof item === "object" &&
            item !== null &&
            "msg" in item &&
            typeof (item as { msg: unknown }).msg === "string"
          ) {
            return (item as { msg: string }).msg;
          }
          return null;
        })
        .filter((msg): msg is string => msg !== null);
      if (messages.length > 0) {
        return messages.join("; ");
      }
    }
  } catch {
    // Response body is not JSON; fall through to fallback.
  }
  return fallback;
}

export function resolveAnnotatedVideoUrl(annotatedVideoUrl: string): string {
  if (/^https?:\/\//i.test(annotatedVideoUrl)) {
    return annotatedVideoUrl;
  }
  const normalizedPath = annotatedVideoUrl.startsWith("/")
    ? annotatedVideoUrl
    : `/${annotatedVideoUrl}`;
  return API_BASE_URL ? `${API_BASE_URL}${normalizedPath}` : normalizedPath;
}

export async function fetchHealth(
  signal?: AbortSignal
): Promise<HealthResponse> {
  const endpoint = API_BASE_URL ? `${API_BASE_URL}/health` : "/health";
  const response = await fetch(endpoint, {
    method: "GET",
    signal,
  });
  if (!response.ok) {
    const rawText = await response.text().catch(() => "");
    throw new ApiClientError(
      extractErrorDetail(rawText, `Health check failed (HTTP ${response.status}).`),
      response.status
    );
  }
  return (await response.json()) as HealthResponse;
}

export interface UploadProgress {
  loadedBytes: number;
  totalBytes: number;
  percent: number;
}

const JOB_POLL_INTERVAL_MS = 350;
const MAX_CONSECUTIVE_POLL_ERRORS = 3;

function buildEndpoint(path: string): string {
  const normalized = path.startsWith("/") ? path : `/${path}`;
  return API_BASE_URL ? `${API_BASE_URL}${normalized}` : normalized;
}

function uploadVideoForJobStart(
  options: AnalysisRequestOptions,
  callbacks: {
    onUploadProgress?: (progress: UploadProgress) => void;
    onUploadComplete?: () => void;
    signal?: AbortSignal;
  }
): Promise<{ job_id: string; status: string }> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const endpoint = buildEndpoint("/analyze/start");

    const handleAbort = () => {
      xhr.abort();
    };

    if (callbacks.signal) {
      if (callbacks.signal.aborted) {
        reject(new ApiClientError("Analysis request was cancelled.", null));
        return;
      }
      callbacks.signal.addEventListener("abort", handleAbort, { once: true });
    }

    const cleanup = () => {
      callbacks.signal?.removeEventListener("abort", handleAbort);
    };

    xhr.open("POST", endpoint, true);

    xhr.upload.addEventListener("progress", (event) => {
      if (!event.lengthComputable) {
        return;
      }
      const percent = Math.min(
        100,
        Math.round((event.loaded / event.total) * 100)
      );
      callbacks.onUploadProgress?.({
        loadedBytes: event.loaded,
        totalBytes: event.total,
        percent,
      });
    });

    xhr.upload.addEventListener("load", () => {
      callbacks.onUploadComplete?.();
    });

    xhr.addEventListener("load", () => {
      cleanup();
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          const parsed = JSON.parse(xhr.responseText) as {
            job_id?: string;
            status?: string;
          };
          if (!parsed.job_id) {
            reject(
              new ApiClientError(
                "Server did not return a valid analysis job ID.",
                xhr.status
              )
            );
            return;
          }
          resolve({
            job_id: parsed.job_id,
            status: parsed.status ?? "queued",
          });
        } catch {
          reject(
            new ApiClientError(
              "Server returned an invalid JSON response.",
              xhr.status
            )
          );
        }
        return;
      }

      const fallback = `Analysis failed with HTTP ${xhr.status}.`;
      const detail = extractErrorDetail(xhr.responseText, fallback);
      reject(new ApiClientError(detail, xhr.status));
    });

    xhr.addEventListener("error", () => {
      cleanup();
      reject(
        new ApiClientError(
          `Could not reach the analysis API at ${endpoint}. Verify the FastAPI server is running on http://127.0.0.1:8000.`,
          null
        )
      );
    });

    xhr.addEventListener("abort", () => {
      cleanup();
      reject(new ApiClientError("Analysis request was cancelled.", null));
    });

    const formData = new FormData();
    formData.append("file", options.file);
    formData.append("strategy", options.strategy);
    formData.append(
      "confidence_threshold",
      String(options.confidenceThreshold)
    );
    formData.append("min_samples", String(options.minSamples));

    xhr.send(formData);
  });
}

function sleepWithAbort(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new ApiClientError("Analysis request was cancelled.", null));
      return;
    }
    const timer = window.setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      window.clearTimeout(timer);
      reject(new ApiClientError("Analysis request was cancelled.", null));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

async function requestJobCancel(jobId: string): Promise<void> {
  try {
    await fetch(buildEndpoint(`/analyze/jobs/${jobId}`), {
      method: "DELETE",
      keepalive: true,
    });
  } catch {
    // Best-effort cancellation notification.
  }
}

export async function analyzeVideoWithProgress(
  options: AnalysisRequestOptions,
  callbacks: {
    onUploadProgress?: (progress: UploadProgress) => void;
    onUploadComplete?: () => void;
    onJobProgress?: (snapshot: AnalysisJobSnapshot) => void;
    signal?: AbortSignal;
  } = {}
): Promise<AnalyzeResponse> {
  const { job_id: jobId } = await uploadVideoForJobStart(options, callbacks);
  const pollUrl = buildEndpoint(`/analyze/jobs/${jobId}`);
  let consecutivePollErrors = 0;

  while (true) {
    if (callbacks.signal?.aborted) {
      void requestJobCancel(jobId);
      throw new ApiClientError("Analysis request was cancelled.", null);
    }

    try {
      const response = await fetch(pollUrl, {
        method: "GET",
        signal: callbacks.signal,
      });

      if (!response.ok) {
        const rawText = await response.text().catch(() => "");
        const detail = extractErrorDetail(
          rawText,
          `Failed to query analysis progress (HTTP ${response.status}).`
        );
        throw new ApiClientError(detail, response.status);
      }

      const snapshot = (await response.json()) as AnalysisJobSnapshot;
      consecutivePollErrors = 0;
      callbacks.onJobProgress?.(snapshot);

      if (snapshot.status === "completed") {
        if (!snapshot.result) {
          throw new ApiClientError(
            "Analysis completed without returning results.",
            500
          );
        }
        return snapshot.result;
      }

      if (snapshot.status === "failed") {
        throw new ApiClientError(
          snapshot.error?.detail ?? "Video analysis failed on the server.",
          snapshot.error?.status_code ?? 500
        );
      }

      if (snapshot.status === "cancelled") {
        throw new ApiClientError("Analysis request was cancelled.", null);
      }
    } catch (err) {
      if (callbacks.signal?.aborted) {
        void requestJobCancel(jobId);
        throw new ApiClientError("Analysis request was cancelled.", null);
      }
      if (
        err instanceof ApiClientError &&
        err.status !== null &&
        err.status < 500
      ) {
        throw err;
      }
      consecutivePollErrors += 1;
      if (consecutivePollErrors >= MAX_CONSECUTIVE_POLL_ERRORS) {
        if (err instanceof ApiClientError) {
          throw err;
        }
        throw new ApiClientError(
          "Lost connection while tracking server analysis progress.",
          null
        );
      }
    }

    try {
      await sleepWithAbort(JOB_POLL_INTERVAL_MS, callbacks.signal);
    } catch (err) {
      void requestJobCancel(jobId);
      throw err;
    }
  }
}

function parseFilenameFromDisposition(
  disposition: string | null,
  fallback: string
): string {
  if (!disposition) {
    return fallback;
  }
  const match = /filename="?([^";\n]+)"?/i.exec(disposition);
  if (match && match[1]) {
    const cleaned = match[1].trim();
    if (cleaned) {
      return cleaned;
    }
  }
  return fallback;
}

export async function downloadPerformanceReportPdf(
  analysis: AnalyzeResponse,
  previousSessions: PreviousSessionSummary[] = []
): Promise<{ blob: Blob; filename: string }> {
  const endpoint = buildEndpoint("/report/pdf");
  let response: Response;
  try {
    response = await fetch(endpoint, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        ...analysis,
        previous_sessions: previousSessions,
      }),
    });
  } catch {
    throw new ApiClientError(
      `Could not reach the report generator at ${endpoint}. Verify the FastAPI server is running.`,
      null
    );
  }

  if (!response.ok) {
    const rawText = await response.text().catch(() => "");
    throw new ApiClientError(
      extractErrorDetail(
        rawText,
        `Failed to generate PDF report (HTTP ${response.status}).`
      ),
      response.status
    );
  }

  const blob = await response.blob();
  if (blob.size === 0) {
    throw new ApiClientError(
      "Server returned an empty PDF report.",
      response.status
    );
  }

  const rawStem = analysis.video.original_filename.replace(/\.[^/.]+$/, "");
  const safeStem =
    rawStem.replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "") ||
    "athlete_session";
  const fallbackFilename = `${safeStem}_performance_report.pdf`;
  const filename = parseFilenameFromDisposition(
    response.headers.get("content-disposition"),
    fallbackFilename
  );

  return { blob, filename };
}
