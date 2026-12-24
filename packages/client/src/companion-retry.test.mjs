import { describe, expect, test } from "bun:test";
import {
  companionRetryDelayMs,
  createIdleTimeoutError,
  isRetryableCompanionError,
} from "./companion-retry.ts";
import { streamDirectCompanion } from "./companion-direct-stream.ts";

const makePrepared = () => ({
  turn: {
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
    model: "gpt-5",
    inputTokens: null,
    outputTokens: null,
    createdAt: "2026-01-01T00:00:00.000Z",
  },
  provider: "openai-compatible",
  baseUrl: "https://api.example/v1",
  apiKey: "test-key",
  modelId: "gpt-5",
  instructions: "Be helpful.",
  messages: [{ role: "user", content: "hi" }],
  tools: [],
  maxSteps: 4,
  maxOutputTokens: 1024,
});

const sseResponse = (chunks) =>
  new Response(
    chunks.map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`).join("") + "data: [DONE]\n\n",
    { headers: { "content-type": "text/event-stream" } },
  );

describe("companion retry policy", () => {
  test("classifies retryable and non-retryable errors", () => {
    expect(isRetryableCompanionError(Object.assign(new Error("limit"), { statusCode: 429 }))).toBe(true);
    expect(isRetryableCompanionError(Object.assign(new Error("down"), { statusCode: 503 }))).toBe(true);
    expect(isRetryableCompanionError(new TypeError("Failed to fetch"))).toBe(true);
    expect(isRetryableCompanionError(createIdleTimeoutError())).toBe(true);
    expect(isRetryableCompanionError(new Error("No text returned."))).toBe(true);

    expect(isRetryableCompanionError(Object.assign(new Error("bad"), { statusCode: 400 }))).toBe(false);
    expect(isRetryableCompanionError(Object.assign(new Error("auth"), { statusCode: 401 }))).toBe(false);
    expect(isRetryableCompanionError(Object.assign(new Error("quota"), { statusCode: 402 }))).toBe(false);
    expect(isRetryableCompanionError(Object.assign(new Error("too long"), { code: "companion_response_too_long" }))).toBe(false);
    expect(isRetryableCompanionError(new DOMException("aborted", "AbortError"))).toBe(false);
  });

  test("uses exponential backoff capped at 8s and honors Retry-After", () => {
    expect(companionRetryDelayMs(1)).toBe(1000);
    expect(companionRetryDelayMs(2)).toBe(2000);
    expect(companionRetryDelayMs(3)).toBe(4000);
    expect(companionRetryDelayMs(6)).toBe(8000);
    expect(companionRetryDelayMs(1, { responseHeaders: { "Retry-After": "3" } })).toBe(3000);
  });
});

describe("streamDirectCompanion retry and status reporting", () => {
  test("retries transient 503 and 429 errors and reports live phases", async () => {
    const prepared = makePrepared();
    const statuses = [];
    const completed = [];
    let attempt = 0;

    await streamDirectCompanion(prepared, {
      maxRetries: 3,
      retryDelayMs: () => 0,
      onStatus: (status) => statuses.push(status),
      fetch: async () => {
        attempt += 1;
        if (attempt === 1) return new Response(JSON.stringify({ error: { message: "overloaded" } }), { status: 503, headers: { "content-type": "application/json" } });
        if (attempt === 2) return new Response(JSON.stringify({ error: { message: "rate limited" } }), { status: 429, headers: { "content-type": "application/json" } });
        return sseResponse([
          { choices: [{ delta: { reasoning_content: "Thinking..." } }] },
          { choices: [{ delta: { content: "Recovered answer" } }] },
          { choices: [{ delta: {}, finish_reason: "stop" }], usage: { prompt_tokens: 2, completion_tokens: 3 } },
        ]);
      },
      onEvent: () => {},
      executeTool: async () => { throw new Error("unexpected"); },
      checkpoint: async () => {},
      complete: async (body) => {
        completed.push(body);
        return { turn: { ...prepared.turn, ...body } };
      },
    });

    expect(attempt).toBe(3);
    expect(statuses.map((s) => s.phase)).toEqual(expect.arrayContaining(["waiting", "retrying", "thinking", "responding"]));
    expect(statuses.filter((s) => s.phase === "retrying").map((s) => s.attempt)).toEqual([1, 2]);
    expect(statuses.find((s) => s.phase === "thinking" && s.reasoning)?.reasoning).toContain("Thinking...");
    expect(completed[0]).toMatchObject({ status: "completed", response: "Recovered answer" });
  });

  test("continues from partial text after mid-stream failure", async () => {
    const prepared = makePrepared();
    const bodies = [];
    const completed = [];
    let calls = 0;

    await streamDirectCompanion(prepared, {
      maxRetries: 2,
      retryDelayMs: () => 0,
      fetch: async (_url, init) => {
        calls += 1;
        bodies.push(JSON.parse(String(init?.body)));
        if (calls === 1) {
          return new Response(new ReadableStream({
            start(controller) {
              const encoder = new TextEncoder();
              controller.enqueue(encoder.encode(`data: ${JSON.stringify({ choices: [{ delta: { content: "Part 1 " } }] })}\n\n`));
              setTimeout(() => controller.error(new TypeError("Failed to fetch")), 10);
            },
          }), { headers: { "content-type": "text/event-stream" } });
        }
        return sseResponse([
          { choices: [{ delta: { content: "Part 2" } }] },
          { choices: [{ delta: {}, finish_reason: "stop" }] },
        ]);
      },
      onEvent: () => {},
      executeTool: async () => { throw new Error("unexpected"); },
      checkpoint: async () => {},
      complete: async (body) => {
        completed.push(body);
        return { turn: { ...prepared.turn, ...body } };
      },
    });

    expect(calls).toBe(2);
    expect(bodies[1].messages.some((m) => m.role === "assistant" && m.content === "Part 1 ")).toBe(true);
    expect(completed[0]).toMatchObject({ status: "completed", response: "Part 1 Part 2" });
  });

  test("aborts stalled stream on idleTimeoutMs and retries", async () => {
    const prepared = makePrepared();
    const completed = [];
    let calls = 0;

    await streamDirectCompanion(prepared, {
      maxRetries: 1,
      retryDelayMs: () => 0,
      idleTimeoutMs: 30,
      fetch: async (_url, init) => {
        calls += 1;
        if (calls === 1) {
          return new Response(new ReadableStream({
            start(_controller) {
              init?.signal?.addEventListener("abort", () => {
                // Simulate stalled stream responding to abort
              });
            },
          }), { headers: { "content-type": "text/event-stream" } });
        }
        return sseResponse([
          { choices: [{ delta: { content: "After timeout" } }] },
          { choices: [{ delta: {}, finish_reason: "stop" }] },
        ]);
      },
      onEvent: () => {},
      executeTool: async () => { throw new Error("unexpected"); },
      checkpoint: async () => {},
      complete: async (body) => {
        completed.push(body);
        return { turn: { ...prepared.turn, ...body } };
      },
    });

    expect(calls).toBe(2);
    expect(completed[0]).toMatchObject({ status: "completed", response: "After timeout" });
  });

  test("synthesizes a final text answer with toolChoice=none after reaching maxSteps", async () => {
    const prepared = {
      ...makePrepared(),
      maxSteps: 2,
      tools: [{
        name: "search_memos",
        description: "Search memos",
        inputSchema: { type: "object", properties: { q: { type: "string" } } },
      }],
    };
    const requests = [];
    const completed = [];
    let step = 0;

    await streamDirectCompanion(prepared, {
      maxRetries: 0,
      fetch: async (_url, init) => {
        step += 1;
        const body = JSON.parse(String(init?.body));
        requests.push(body);
        if (step <= 2) {
          return sseResponse([
            {
              choices: [{
                delta: {
                  tool_calls: [{
                    index: 0,
                    id: `call_${step}`,
                    type: "function",
                    function: { name: "search_memos", arguments: `{"q":"t${step}"}` },
                  }],
                },
              }],
            },
            { choices: [{ delta: {}, finish_reason: "tool_calls" }] },
          ]);
        }
        return sseResponse([
          { choices: [{ delta: { content: "Final synthesized answer." } }] },
          { choices: [{ delta: {}, finish_reason: "stop" }], usage: { prompt_tokens: 5, completion_tokens: 4 } },
        ]);
      },
      onEvent: () => {},
      executeTool: async (body) => ({
        result: { memos: [{ id: "m1", title: "Note" }] },
        tools: [{ id: `t_${step}`, name: body.name, status: "done", effects: [] }],
        todos: [],
        questions: [],
        pause: false,
      }),
      checkpoint: async () => {},
      complete: async (body) => {
        completed.push(body);
        return { turn: { ...prepared.turn, ...body } };
      },
    });

    expect(requests).toHaveLength(3);
    expect(requests[2].tool_choice).toBe("none");
    expect(completed[0]).toMatchObject({
      status: "completed",
      response: "Final synthesized answer.",
    });
  });

  test("triggers a toolChoice=none follow-up when model stops empty after tool calls", async () => {
    const prepared = {
      ...makePrepared(),
      maxSteps: 4,
      tools: [{
        name: "get_memo",
        description: "Get memo",
        inputSchema: { type: "object", properties: { id: { type: "string" } } },
      }],
    };
    const requests = [];
    const completed = [];
    let step = 0;

    await streamDirectCompanion(prepared, {
      maxRetries: 0,
      fetch: async (_url, init) => {
        step += 1;
        const body = JSON.parse(String(init?.body));
        requests.push(body);
        if (step === 1) {
          return sseResponse([
            {
              choices: [{
                delta: {
                  tool_calls: [{
                    index: 0,
                    id: "call_1",
                    type: "function",
                    function: { name: "get_memo", arguments: '{"id":"m1"}' },
                  }],
                },
              }],
            },
            { choices: [{ delta: {}, finish_reason: "tool_calls" }] },
          ]);
        }
        if (step === 2) {
          return sseResponse([
            { choices: [{ delta: {}, finish_reason: "stop" }] },
          ]);
        }
        return sseResponse([
          { choices: [{ delta: { content: "Recovered post-tool answer." } }] },
          { choices: [{ delta: {}, finish_reason: "stop" }] },
        ]);
      },
      onEvent: () => {},
      executeTool: async (body) => ({
        result: { memo: { id: "m1", title: "Note", body: "Content" } },
        tools: [{ id: "t_1", name: body.name, status: "done", effects: [] }],
        todos: [],
        questions: [],
        pause: false,
      }),
      checkpoint: async () => {},
      complete: async (body) => {
        completed.push(body);
        return { turn: { ...prepared.turn, ...body } };
      },
    });

    expect(requests).toHaveLength(3);
    expect(requests[2].tool_choice).toBe("none");
    expect(JSON.stringify(requests[2].messages)).toContain("Content");
    expect(completed[0]).toMatchObject({
      status: "completed",
      response: "Recovered post-tool answer.",
    });
  });
});
