import { describe, expect, test } from "bun:test";
import {
  convertChatCompletionsToResponsesRequest,
  convertResponsesJsonToChatCompletion,
  createResponsesToChatCompletionsStream,
  isOpenAiResponsesBaseUrl,
  resolveOpenAiResponsesEndpoint,
  stripOpenAiResponsesSuffix,
} from "./openai-responses-compat.ts";
import { streamDirectCompanion } from "./companion-direct-stream.ts";

const readStreamText = async (stream) => {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  let output = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    output += decoder.decode(value, { stream: true });
  }
  return output + decoder.decode();
};

const sseFromEvents = (events) =>
  new ReadableStream({
    start(controller) {
      const encoder = new TextEncoder();
      for (const [event, data] of events) {
        controller.enqueue(encoder.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`));
      }
      controller.close();
    },
  });

describe("openai-responses-compat URL helpers", () => {
  test("detects, strips, and resolves /responses endpoints", () => {
    expect(isOpenAiResponsesBaseUrl("https://api.openai.com/v1/responses")).toBe(true);
    expect(isOpenAiResponsesBaseUrl("https://proxy.example/v1/responses/")).toBe(true);
    expect(isOpenAiResponsesBaseUrl("https://api.openai.com/v1")).toBe(false);

    expect(stripOpenAiResponsesSuffix("https://api.openai.com/v1/responses/")).toBe("https://api.openai.com/v1");
    expect(resolveOpenAiResponsesEndpoint("https://api.openai.com/v1/responses/chat/completions", "https://api.openai.com/v1/responses"))
      .toBe("https://api.openai.com/v1/responses");
    expect(resolveOpenAiResponsesEndpoint("https://api.openai.com/v1/chat/completions", "https://api.openai.com/v1"))
      .toBeNull();
  });
});

describe("convertChatCompletionsToResponsesRequest", () => {
  test("maps messages, images, tools, tool results, max_output_tokens and json_schema", () => {
    const body = convertChatCompletionsToResponsesRequest({
      model: "gpt-5",
      stream: true,
      max_tokens: 2048,
      temperature: 0.2,
      messages: [
        { role: "system", content: "You are helpful." },
        {
          role: "user",
          content: [
            { type: "text", text: "Check this image" },
            { type: "image_url", image_url: { url: "data:image/png;base64,AQID" } },
          ],
        },
        {
          role: "assistant",
          content: "Calling tool",
          tool_calls: [{
            id: "call_1",
            type: "function",
            function: { name: "get_memo", arguments: '{"id":"memo_1"}' },
          }],
        },
        { role: "tool", tool_call_id: "call_1", content: '{"title":"Note"}' },
      ],
      tools: [{
        type: "function",
        function: {
          name: "get_memo",
          description: "Read memo",
          parameters: { type: "object", properties: { id: { type: "string" } } },
        },
      }],
      tool_choice: { type: "function", function: { name: "get_memo" } },
      response_format: {
        type: "json_schema",
        json_schema: { name: "out", strict: true, schema: { type: "object" } },
      },
    });

    expect(body.instructions).toBe("You are helpful.");
    expect(body.max_output_tokens).toBe(2048);
    expect("max_tokens" in body).toBe(false);
    expect(body.tools).toEqual([{
      type: "function",
      name: "get_memo",
      description: "Read memo",
      parameters: { type: "object", properties: { id: { type: "string" } } },
    }]);
    expect(body.tool_choice).toEqual({ type: "function", name: "get_memo" });
    expect(body.text).toEqual({
      format: { type: "json_schema", name: "out", strict: true, schema: { type: "object" } },
    });
    expect(body.input).toHaveLength(4);
    expect(body.input[0].content).toEqual([
      { type: "input_text", text: "Check this image" },
      { type: "input_image", image_url: "data:image/png;base64,AQID" },
    ]);
    expect(body.input[2]).toEqual({
      type: "function_call",
      call_id: "call_1",
      name: "get_memo",
      arguments: '{"id":"memo_1"}',
    });
    expect(body.input[3]).toEqual({
      type: "function_call_output",
      call_id: "call_1",
      output: '{"title":"Note"}',
    });
  });
});

describe("convertResponsesJsonToChatCompletion", () => {
  test("converts output text, reasoning summary, tool calls and usage", () => {
    const converted = convertResponsesJsonToChatCompletion({
      id: "resp_1",
      model: "gpt-5",
      status: "completed",
      output: [
        { type: "reasoning", summary: [{ type: "summary_text", text: "Thinking..." }] },
        { type: "message", content: [{ type: "output_text", text: "Hello" }] },
        { type: "function_call", call_id: "call_9", name: "search_memos", arguments: '{"q":"ai"}' },
      ],
      usage: { input_tokens: 10, output_tokens: 5, total_tokens: 15 },
    });
    expect(converted.choices[0].finish_reason).toBe("tool_calls");
    expect(converted.choices[0].message.content).toBe("Hello");
    expect(converted.choices[0].message.reasoning_content).toBe("Thinking...");
    expect(converted.choices[0].message.tool_calls[0].id).toBe("call_9");
    expect(converted.usage).toEqual({ prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 });
  });
});

describe("createResponsesToChatCompletionsStream", () => {
  test("streams text deltas, reasoning deltas, tool call arguments, and usage", async () => {
    const stream = createResponsesToChatCompletionsStream(sseFromEvents([
      ["response.created", { type: "response.created", response: { id: "resp_2", model: "gpt-5" } }],
      ["response.reasoning_summary_text.delta", { type: "response.reasoning_summary_text.delta", delta: "Plan: " }],
      ["response.output_text.delta", { type: "response.output_text.delta", delta: "Hi " }],
      ["response.output_text.delta", { type: "response.output_text.delta", delta: "there" }],
      ["response.completed", { type: "response.completed", response: { id: "resp_2", model: "gpt-5", status: "completed", usage: { input_tokens: 4, output_tokens: 2, total_tokens: 6 } } }],
    ]));

    const text = await readStreamText(stream);
    expect(text).toContain('"reasoning_content":"Plan: "');
    expect(text).toContain('"content":"Hi "');
    expect(text).toContain('"content":"there"');
    expect(text).toContain('"finish_reason":"stop"');
    expect(text).toContain('"prompt_tokens":4');
    expect(text).toContain("data: [DONE]");
  });

  test("does not emit fake stop or [DONE] when stream ends before response.completed", async () => {
    const stream = createResponsesToChatCompletionsStream(sseFromEvents([
      ["response.created", { type: "response.created", response: { id: "resp_3", model: "gpt-5" } }],
      ["response.output_text.delta", { type: "response.output_text.delta", delta: "Partial" }],
    ]));

    const text = await readStreamText(stream);
    expect(text).toContain('"content":"Partial"');
    expect(text).not.toContain('"finish_reason":"stop"');
    expect(text).not.toContain("[DONE]");
  });

  test("integrates with streamDirectCompanion against /responses", async () => {
    const urls = [];
    const bodies = [];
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
      model: "gpt-5",
      inputTokens: null,
      outputTokens: null,
      createdAt: "2026-01-01T00:00:00.000Z",
    };

    await streamDirectCompanion({
      turn,
      provider: "openai-compatible",
      baseUrl: "https://api.openai.com/v1/responses",
      apiKey: "test-key",
      modelId: "gpt-5",
      instructions: "Be helpful.",
      messages: [{ role: "user", content: "hi" }],
      tools: [],
      maxSteps: 4,
      maxOutputTokens: 1024,
    }, {
      fetch: async (url, init) => {
        urls.push(String(url));
        bodies.push(JSON.parse(String(init?.body)));
        return new Response(sseFromEvents([
          ["response.created", { type: "response.created", response: { id: "resp_live", model: "gpt-5" } }],
          ["response.output_text.delta", { type: "response.output_text.delta", delta: "From Responses API" }],
          ["response.completed", { type: "response.completed", response: { id: "resp_live", model: "gpt-5", status: "completed", usage: { input_tokens: 7, output_tokens: 3, total_tokens: 10 } } }],
        ]), { headers: { "content-type": "text/event-stream" } });
      },
      onEvent: () => {},
      executeTool: async () => { throw new Error("unexpected"); },
      checkpoint: async () => {},
      complete: async (body) => {
        completed.push(body);
        return { turn: { ...turn, ...body } };
      },
    });

    expect(urls).toEqual(["https://api.openai.com/v1/responses"]);
    expect(bodies[0].input).toBeDefined();
    expect("messages" in bodies[0]).toBe(false);
    expect(bodies[0].max_output_tokens).toBe(1024);
    expect(completed[0]).toMatchObject({
      status: "completed",
      response: "From Responses API",
      inputTokens: 7,
      outputTokens: 3,
    });
  });
});
