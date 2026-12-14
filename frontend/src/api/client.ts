import type {
  AnalysisRequestOptions,
  AnalyzeResponse,
  HealthResponse,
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

export function analyzeVideoWithProgress(
  options: AnalysisRequestOptions,
  callbacks: {
    onUploadProgress?: (progress: UploadProgress) => void;
    onUploadComplete?: () => void;
    signal?: AbortSignal;
  } = {}
): Promise<AnalyzeResponse> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const endpoint = API_BASE_URL ? `${API_BASE_URL}/analyze` : "/analyze";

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
          const parsed = JSON.parse(xhr.responseText) as AnalyzeResponse;
          resolve(parsed);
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
