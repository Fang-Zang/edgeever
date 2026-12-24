import { beforeEach, describe, expect, test } from "bun:test";
import {
  createOpenAICompatibleFetch,
  isMaxCompletionTokensError,
  isOfficialOpenAiHost,
  isUnsupportedTemperatureError,
  prefersMaxCompletionTokens,
  resetOpenAICompatibleParamCache,
} from "./openai-compatible-compat.ts";
import { streamDirectCompanion } from "./companion-direct-stream.ts";

const jsonResponse = (body, status = 200) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });

const sseResponse = (text) =>
  new Response([
    `data: ${JSON.stringify({ choices: [{ delta: { content: text } }] })}`,
    `data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2}}`,
    "data: [DONE]",
    "",
  ].join("\n\n"), { headers: { "content-type": "text/event-stream" } });

beforeEach(() => {
  resetOpenAICompatibleParamCache();
});

describe("openai-compatible-compat helpers", () => {
  test("detects reasoning/GPT-5 models and official OpenAI host", () => {
    expect(prefersMaxCompletionTokens("gpt-5")).toBe(true);
    expect(prefersMaxCompletionTokens("openai/gpt-5.1-mini")).toBe(true);
    expect(prefersMaxCompletionTokens("o3-mini")).toBe(true);
    expect(prefersMaxCompletionTokens("o1")).toBe(true);
    expect(prefersMaxCompletionTokens("o4-mini")).toBe(true);
    expect(prefersMaxCompletionTokens("gpt-4o-mini")).toBe(false);

    expect(isOfficialOpenAiHost("https://api.openai.com/v1")).toBe(true);
    expect(isOfficialOpenAiHost("https://newapi.example/v1")).toBe(false);
    expect(isOfficialOpenAiHost("not a url")).toBe(false);
  });

  test("matches max_completion_tokens and temperature rejection errors", () => {
    expect(isMaxCompletionTokensError(
      "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.",
    )).toBe(true);
    expect(isMaxCompletionTokensError("Invalid API key")).toBe(false);

    expect(isUnsupportedTemperatureError(
      "Unsupported value: 'temperature' does not support 0 with this model. Only the default (1) value is supported.",
    )).toBe(true);
    expect(isUnsupportedTemperatureError("Unsupported parameter: 'temperature' is not supported with this model.")).toBe(true);
    expect(isUnsupportedTemperatureError("Rate limit exceeded")).toBe(false);
  });
});

describe("createOpenAICompatibleFetch", () => {
  test("third-party host starts with max_tokens, retries with max_completion_tokens on 400, and caches preference", async () => {
    const bodies = [];
    const wrapped = createOpenAICompatibleFetch(async (_url, init) => {
      const payload = JSON.parse(String(init?.body));
      bodies.push(payload);
      if ("max_tokens" in payload) {
        return jsonResponse({
          error: {
            message: "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.",
          },
        }, 400);
      }
      return jsonResponse({ ok: true });
    }, { baseUrl: "https://gateway.example/v1", modelId: "gpt-5" });

    const first = await wrapped("https://gateway.example/v1/chat/completions", {
      method: "POST",
      body: JSON.stringify({ model: "gpt-5", max_tokens: 2048, messages: [] }),
    });
    expect(first.status).toBe(200);
    expect(bodies).toHaveLength(2);
    expect(bodies[0]).toMatchObject({ max_tokens: 2048 });
    expect("max_completion_tokens" in bodies[0]).toBe(false);
    expect(bodies[1]).toMatchObject({ max_completion_tokens: 2048 });
    expect("max_tokens" in bodies[1]).toBe(false);

    const second = await wrapped("https://gateway.example/v1/chat/completions", {
      method: "POST",
      body: JSON.stringify({ model: "gpt-5", max_tokens: 1024, messages: [] }),
    });
    expect(second.status).toBe(200);
    expect(bodies).toHaveLength(3);
    expect(bodies[2]).toMatchObject({ max_completion_tokens: 1024 });
    expect("max_tokens" in bodies[2]).toBe(false);
  });

  test("official api.openai.com sends max_completion_tokens immediately for gpt-5 and o3-mini", async () => {
    const bodies = [];
    const wrapped = createOpenAICompatibleFetch(async (_url, init) => {
      bodies.push(JSON.parse(String(init?.body)));
      return jsonResponse({ ok: true });
    }, { baseUrl: "https://api.openai.com/v1", modelId: "gpt-5" });

    await wrapped("https://api.openai.com/v1/chat/completions", {
      method: "POST",
      body: JSON.stringify({ model: "gpt-5", max_tokens: 2048, messages: [] }),
    });
    await wrapped("https://api.openai.com/v1/chat/completions", {
      method: "POST",
      body: JSON.stringify({ model: "o3-mini", max_tokens: 512, messages: [] }),
    });

    expect(bodies[0]).toMatchObject({ max_completion_tokens: 2048 });
    expect("max_tokens" in bodies[0]).toBe(false);
    expect(bodies[1]).toMatchObject({ max_completion_tokens: 512 });
    expect("max_tokens" in bodies[1]).toBe(false);
  });

  test("strips unsupported temperature after 400 and caches the behavior", async () => {
    const bodies = [];
    const wrapped = createOpenAICompatibleFetch(async (_url, init) => {
      const payload = JSON.parse(String(init?.body));
      bodies.push(payload);
      if ("temperature" in payload) {
        return jsonResponse({
          error: { message: "Unsupported value: 'temperature' does not support 0 with this model. Only the default (1) value is supported." },
        }, 400);
      }
      return jsonResponse({ ok: true });
    }, { baseUrl: "https://gateway.example/v1", modelId: "custom-reasoning" });

    const first = await wrapped("https://gateway.example/v1/chat/completions", {
      method: "POST",
      body: JSON.stringify({ model: "custom-reasoning", temperature: 0, messages: [] }),
    });
    expect(first.status).toBe(200);
    expect(bodies).toHaveLength(2);
    expect("temperature" in bodies[0]).toBe(true);
    expect("temperature" in bodies[1]).toBe(false);

    await wrapped("https://gateway.example/v1/chat/completions", {
      method: "POST",
      body: JSON.stringify({ model: "custom-reasoning", temperature: 0, messages: [] }),
    });
    expect(bodies).toHaveLength(3);
    expect("temperature" in bodies[2]).toBe(false);
  });

  test("returns unrelated HTTP 400 untouched with readable body", async () => {
    let calls = 0;
    const wrapped = createOpenAICompatibleFetch(async () => {
      calls += 1;
      return jsonResponse({ error: { message: "Invalid model id" } }, 400);
    }, { baseUrl: "https://gateway.example/v1", modelId: "bad-model" });

    const response = await wrapped("https://gateway.example/v1/chat/completions", {
      method: "POST",
      body: JSON.stringify({ model: "bad-model", max_tokens: 128, messages: [] }),
    });
    expect(calls).toBe(1);
    expect(response.status).toBe(400);
    expect(await response.json()).toEqual({ error: { message: "Invalid model id" } });
  });

  test("integrates with streamDirectCompanion to recover from max_tokens 400", async () => {
    const sent = [];
    const events = [];
    const completed = [];
    const turn = {
      id: "11111111-1111-1111-1111-111111111111",
      threadId: "22222222-2222-2222-2222-222222222222",
      message: "hi",
      response: "",
      process: "",
      status: "running",
      sources: [],
      tools: [],
      todos: [],
      questions: [],
      mentions: [],
      model: "gpt-5-mini",
      inputTokens: null,
      outputTokens: null,
      createdAt: "2026-01-01T00:00:00.000Z",
    };

    await streamDirectCompanion({
      turn,
      provider: "openai-compatible",
      baseUrl: "https://proxy.example/v1",
      apiKey: "test-key",
      modelId: "gpt-5-mini",
      instructions: "Be helpful.",
      messages: [{ role: "user", content: "hi" }],
      tools: [],
      maxSteps: 4,
      maxOutputTokens: 2048,
    }, {
      fetch: async (_url, init) => {
        const body = JSON.parse(String(init?.body));
        sent.push(body);
        if ("max_tokens" in body) {
          return jsonResponse({
            error: {
              message: "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.",
            },
          }, 400);
        }
        return sseResponse("Hello from GPT-5");
      },
      onEvent: (event) => events.push(event),
      executeTool: async () => { throw new Error("unexpected tool call"); },
      checkpoint: async () => {},
      complete: async (body) => {
        completed.push(body);
        return { turn: { ...turn, ...body } };
      },
    });

    expect(sent).toHaveLength(2);
    expect("max_tokens" in sent[0]).toBe(true);
    expect(sent[1].max_completion_tokens).toBe(2048);
    expect("max_tokens" in sent[1]).toBe(false);
    expect(completed[0]).toMatchObject({ status: "completed", response: "Hello from GPT-5" });
    expect(events.at(-1)).toMatchObject({ type: "done", turn: { status: "completed" } });
  });
});
