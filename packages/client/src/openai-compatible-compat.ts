import {
  fetchOpenAiResponsesAsChatCompletions,
  resolveOpenAiResponsesEndpoint,
} from "./openai-responses-compat";

const MAX_CACHE_ENTRIES = 200;
const preferMaxCompletionTokensCache = new Set<string>();
const stripTemperatureCache = new Set<string>();

const addCacheEntry = (cache: Set<string>, key: string) => {
  if (cache.has(key)) return;
  if (cache.size >= MAX_CACHE_ENTRIES) {
    const oldest = cache.values().next().value;
    if (oldest !== undefined) cache.delete(oldest);
  }
  cache.add(key);
};

const normalizeBaseUrl = (value?: string) => (value ?? "").trim().replace(/\/+$/, "").toLowerCase();

const cacheKey = (baseUrl: string, modelId: string) => `${normalizeBaseUrl(baseUrl)}\0${modelId.trim().toLowerCase()}`;

const requestUrlString = (input: RequestInfo | URL) => {
  if (typeof input === "string") return input;
  if (input instanceof URL) return input.href;
  return input.url;
};

const requestBaseUrlFromUrl = (rawUrl: string) => {
  const withoutQuery = rawUrl.split("?")[0] ?? rawUrl;
  return withoutQuery.replace(/\/chat\/completions$/i, "");
};

const isChatCompletionsPost = (input: RequestInfo | URL, init?: RequestInit) => {
  const method = (init?.method ?? (input instanceof Request ? input.method : "GET")).toUpperCase();
  if (method !== "POST") return false;
  const pathname = (requestUrlString(input).split("?")[0] ?? "").toLowerCase();
  return pathname.endsWith("/chat/completions");
};

const parseJsonObject = (body: string): Record<string, unknown> | null => {
  try {
    const parsed: unknown = JSON.parse(body);
    return parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? parsed as Record<string, unknown>
      : null;
  } catch {
    return null;
  }
};

export const prefersMaxCompletionTokens = (modelId: string): boolean => {
  const normalized = modelId.trim().replace(/^[^/]+\//, "");
  return /^(?:gpt-5|o1|o3|o4)(?:$|[.-])/i.test(normalized);
};

export const isOfficialOpenAiHost = (baseUrl?: string): boolean => {
  if (!baseUrl) return false;
  try {
    return new URL(baseUrl).hostname.toLowerCase() === "api.openai.com";
  } catch {
    return false;
  }
};

export const isMaxCompletionTokensError = (bodyText: string): boolean =>
  /max_tokens[\s\S]{0,120}max_completion_tokens|use\s+['"]?max_completion_tokens['"]?\s+instead/i.test(bodyText);

export const isUnsupportedTemperatureError = (bodyText: string): boolean =>
  /(?:unsupported\s+(?:parameter|value)[\s\S]{0,60}['"]?temperature['"]?|['"]?temperature['"]?[\s\S]{0,60}(?:is\s+not\s+supported|does\s+not\s+support|only\s+the\s+default))/i.test(bodyText);

export const resetOpenAICompatibleParamCache = (): void => {
  preferMaxCompletionTokensCache.clear();
  stripTemperatureCache.clear();
};

export const createOpenAICompatibleFetch = (
  baseFetch: typeof fetch,
  config?: { baseUrl?: string; modelId?: string },
): typeof fetch => async (input, init) => {
  if (!isChatCompletionsPost(input, init) || typeof init?.body !== "string") {
    return baseFetch(input, init);
  }
  const parsed = parseJsonObject(init.body);
  if (!parsed) return baseFetch(input, init);

  const modelId = typeof parsed.model === "string" ? parsed.model : config?.modelId ?? "";
  const rawUrl = requestUrlString(input);
  const responsesEndpoint = resolveOpenAiResponsesEndpoint(rawUrl, config?.baseUrl);
  const targetBaseUrl = config?.baseUrl ?? requestBaseUrlFromUrl(rawUrl);
  const key = cacheKey(targetBaseUrl, modelId);

  if (responsesEndpoint) {
    return fetchOpenAiResponsesAsChatCompletions(baseFetch, responsesEndpoint, init, parsed, {
      stripTemperature: stripTemperatureCache.has(key),
      onTemperatureUnsupported: () => addCacheEntry(stripTemperatureCache, key),
      isTemperatureError: isUnsupportedTemperatureError,
    });
  }

  const currentPayload: Record<string, unknown> = { ...parsed };
  let mutatedBeforeSend = false;

  if (
    "max_tokens" in currentPayload
    && !("max_completion_tokens" in currentPayload)
    && (preferMaxCompletionTokensCache.has(key) || (isOfficialOpenAiHost(targetBaseUrl) && prefersMaxCompletionTokens(modelId)))
  ) {
    currentPayload.max_completion_tokens = currentPayload.max_tokens;
    delete currentPayload.max_tokens;
    mutatedBeforeSend = true;
  }

  if ("temperature" in currentPayload && stripTemperatureCache.has(key)) {
    delete currentPayload.temperature;
    mutatedBeforeSend = true;
  }

  let nextInit: RequestInit = mutatedBeforeSend ? { ...init, body: JSON.stringify(currentPayload) } : init;
  let response = await baseFetch(input, nextInit);

  for (let attempt = 0; attempt < 2; attempt += 1) {
    if (response.status !== 400 || init.signal?.aborted) break;
    const raw = await response.clone().text().catch(() => "");
    let changed = false;

    if (
      "max_tokens" in currentPayload
      && !("max_completion_tokens" in currentPayload)
      && isMaxCompletionTokensError(raw)
    ) {
      currentPayload.max_completion_tokens = currentPayload.max_tokens;
      delete currentPayload.max_tokens;
      addCacheEntry(preferMaxCompletionTokensCache, key);
      changed = true;
    }

    if ("temperature" in currentPayload && isUnsupportedTemperatureError(raw)) {
      delete currentPayload.temperature;
      addCacheEntry(stripTemperatureCache, key);
      changed = true;
    }

    if (!changed) break;
    await response.body?.cancel().catch(() => undefined);
    nextInit = { ...init, body: JSON.stringify(currentPayload) };
    response = await baseFetch(input, nextInit);
  }

  return response;
};
