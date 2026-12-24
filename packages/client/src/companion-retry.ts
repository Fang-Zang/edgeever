export type CompanionStreamPhase =
  | "preparing"
  | "waiting"
  | "thinking"
  | "tooling"
  | "responding"
  | "retrying";

export type CompanionStreamStatus = {
  phase: CompanionStreamPhase;
  startedAt: number;
  detail?: string;
  toolName?: string;
  reasoning?: string;
  attempt?: number;
  maxAttempts?: number;
};

const NON_RETRYABLE_CODES = new Set([
  "ai_credentials_rejected",
  "ai_provider_payment_required",
  "ai_not_configured",
  "companion_response_too_long",
  "companion_context_changed",
  "companion_history_full",
]);

const asRecord = (value: unknown): Record<string, unknown> | null =>
  value && typeof value === "object" ? value as Record<string, unknown> : null;

export const createIdleTimeoutError = (message = "The model stopped responding before finishing.") =>
  Object.assign(new Error(message), { code: "companion_stream_idle_timeout", name: "IdleTimeoutError" });

const isAbortError = (error: unknown) =>
  error instanceof DOMException
    ? error.name === "AbortError"
    : error instanceof Error && error.name === "AbortError";

export const isRetryableCompanionError = (error: unknown, signal?: AbortSignal): boolean => {
  if (signal?.aborted || isAbortError(error)) return false;
  const record = asRecord(error);
  const code = typeof record?.code === "string" ? record.code : "";
  if (code && NON_RETRYABLE_CODES.has(code)) return false;
  if (code === "companion_stream_idle_timeout") return true;

  const status = typeof record?.statusCode === "number"
    ? record.statusCode
    : typeof record?.status === "number"
      ? record.status
      : null;
  if (status !== null) {
    if (status === 408 || status === 429 || status >= 500) return true;
    if (status >= 400 && status < 500) return false;
  }

  const name = typeof record?.name === "string" ? record.name : "";
  const message = typeof record?.message === "string" ? record.message : "";
  if (
    name === "AI_NoOutputGeneratedError"
    || message === "No text returned."
    || name === "AI_InvalidResponseDataError"
    || name === "AI_JSONParseError"
    || name === "IdleTimeoutError"
  ) {
    return true;
  }

  if (
    (name === "TypeError" && /fetch|network|load failed|cors/i.test(message))
    || /fetch failed|failed to fetch|net::ERR_|stream|terminated|socket|ECONNRESET|ETIMEDOUT/i.test(message)
  ) {
    return true;
  }

  return record?.cause ? isRetryableCompanionError(record.cause, signal) : false;
};

const readRetryAfterMs = (error: unknown): number | null => {
  const record = asRecord(error);
  const headers = asRecord(record?.responseHeaders);
  if (!headers) return null;
  for (const [key, value] of Object.entries(headers)) {
    if (key.toLowerCase() !== "retry-after") continue;
    const seconds = Number(value);
    if (Number.isFinite(seconds) && seconds > 0) {
      return Math.min(Math.round(seconds * 1000), 8000);
    }
  }
  return null;
};

export const companionRetryDelayMs = (attempt: number, error?: unknown): number => {
  const retryAfter = readRetryAfterMs(error);
  if (retryAfter !== null) return retryAfter;
  const safeAttempt = Math.max(1, attempt);
  return Math.min(1000 * (2 ** (safeAttempt - 1)), 8000);
};

export const waitForCompanionRetry = (ms: number, signal?: AbortSignal): Promise<void> => {
  if (signal?.aborted) {
    return Promise.reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
  }
  if (ms <= 0) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal?.reason ?? new DOMException("Aborted", "AbortError"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
};
