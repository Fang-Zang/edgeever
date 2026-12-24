import type { AiProvider } from "@edgeever/shared";
import { ApiRequestError } from "@/lib/api";

export type AiProviderProtocolMode = AiProvider | "openai-responses";

export const OPENAI_RESPONSES_DEFAULT_BASE_URL = "https://api.openai.com/v1/responses";

export const isOpenAiResponsesBaseUrl = (baseUrl: string | null | undefined) =>
  /\/responses\/?$/i.test((baseUrl ?? "").trim());

export const toProviderProtocolMode = (
  provider: AiProvider,
  baseUrl: string | null | undefined,
): AiProviderProtocolMode => (
  provider === "openai-compatible" && isOpenAiResponsesBaseUrl(baseUrl)
    ? "openai-responses"
    : provider
);

export const resolveProviderProtocolChange = (
  currentProvider: AiProvider,
  currentBaseUrl: string,
  nextMode: AiProviderProtocolMode,
): { provider: AiProvider; baseUrl: string } => {
  const trimmedUrl = trimAiText(currentBaseUrl);
  const previousDefault = providerDefaults[currentProvider].baseUrl;
  const isDefaultUrl = !trimmedUrl
    || trimmedUrl === previousDefault
    || trimmedUrl === OPENAI_RESPONSES_DEFAULT_BASE_URL;

  if (nextMode === "openai-responses") {
    if (isDefaultUrl) {
      return { provider: "openai-compatible", baseUrl: OPENAI_RESPONSES_DEFAULT_BASE_URL };
    }
    const normalized = trimmedUrl.replace(/\/+$/, "");
    return {
      provider: "openai-compatible",
      baseUrl: /\/responses$/i.test(normalized) ? normalized : `${normalized}/responses`,
    };
  }

  if (nextMode === "openai-compatible") {
    if (isDefaultUrl) {
      return { provider: "openai-compatible", baseUrl: providerDefaults["openai-compatible"].baseUrl };
    }
    return {
      provider: "openai-compatible",
      baseUrl: trimmedUrl.replace(/\/+$/, "").replace(/\/responses$/i, ""),
    };
  }

  return {
    provider: nextMode,
    baseUrl: isDefaultUrl ? providerDefaults[nextMode].baseUrl : currentBaseUrl,
  };
};

export const providerDefaults: Record<AiProvider, { displayName: string; baseUrl: string; modelId: string }> = {
  "openai-compatible": { displayName: "OpenAI-compatible", baseUrl: "https://api.openai.com/v1", modelId: "gpt-5.6-luna" },
  anthropic: { displayName: "Anthropic", baseUrl: "https://api.anthropic.com/v1", modelId: "claude-sonnet-5-5" },
  google: { displayName: "Google Gemini", baseUrl: "https://generativelanguage.googleapis.com/v1beta", modelId: "gemini-2.5-flash" },
};

const chineseDigits = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九"];

export const formatProviderOrdinal = (position: number, locale: string) => {
  if (!locale.toLowerCase().startsWith("zh") || position <= 0 || position >= 100) return String(position);
  if (position < 10) return chineseDigits[position];
  const tens = Math.floor(position / 10);
  const ones = position % 10;
  return `${tens === 1 ? "" : chineseDigits[tens]}十${ones ? chineseDigits[ones] : ""}`;
};

export const trimAiText = (value: string | null | undefined) => (value ?? "").trim();

export const isLegacyProviderDisplayName = (displayName: string | null | undefined, provider: AiProvider) =>
  trimAiText(displayName).toLocaleLowerCase() === (providerDefaults[provider]?.displayName ?? "").toLocaleLowerCase();

export const aiErrorMessage = (
  error: unknown,
  fallback: string,
  encryptionMessage: string,
  unavailableMessage = encryptionMessage,
) => {
  if (error instanceof ApiRequestError && error.code === "ai_encryption_key_missing") return encryptionMessage;
  if (error instanceof ApiRequestError && error.code === "ai_credentials_unavailable") return unavailableMessage;
  return error instanceof Error ? error.message : fallback;
};
