const asRecord = (value: unknown): Record<string, unknown> | null =>
  value && typeof value === "object" && !Array.isArray(value)
    ? value as Record<string, unknown>
    : null;

const stripTrailingSlashes = (value: string) => value.trim().replace(/\/+$/, "");

const pathWithoutQuery = (rawUrl: string) => (rawUrl.split("?")[0] ?? rawUrl).split("#")[0] ?? rawUrl;

export const isOpenAiResponsesBaseUrl = (baseUrl?: string): boolean => {
  if (!baseUrl) return false;
  const cleaned = stripTrailingSlashes(pathWithoutQuery(baseUrl)).toLowerCase();
  return cleaned.endsWith("/responses");
};

export const stripOpenAiResponsesSuffix = (baseUrl: string): string => {
  const cleaned = stripTrailingSlashes(baseUrl);
  return cleaned.replace(/\/responses$/i, "");
};

export const resolveOpenAiResponsesEndpoint = (url: string, baseUrl?: string): string | null => {
  const cleanedUrl = pathWithoutQuery(url);
  if (/\/responses\/chat\/completions$/i.test(cleanedUrl)) {
    return cleanedUrl.replace(/\/chat\/completions$/i, "");
  }
  if (isOpenAiResponsesBaseUrl(baseUrl) && /\/chat\/completions$/i.test(cleanedUrl)) {
    return cleanedUrl.replace(/\/chat\/completions$/i, "");
  }
  if (isOpenAiResponsesBaseUrl(cleanedUrl)) {
    return stripTrailingSlashes(cleanedUrl);
  }
  return null;
};

const extractTextFromContent = (content: unknown): string => {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((part) => {
      if (typeof part === "string") return part;
      const record = asRecord(part);
      return record?.type === "text" && typeof record.text === "string" ? record.text : "";
    })
    .filter(Boolean)
    .join("\n");
};

const convertUserContentToResponses = (content: unknown): string | Array<Record<string, unknown>> => {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return String(content ?? "");
  const converted: Array<Record<string, unknown>> = [];
  for (const item of content) {
    if (typeof item === "string") {
      converted.push({ type: "input_text", text: item });
      continue;
    }
    const part = asRecord(item);
    if (!part) continue;
    if (part.type === "text" && typeof part.text === "string") {
      converted.push({ type: "input_text", text: part.text });
    } else if (part.type === "image_url") {
      const imageUrl = typeof part.image_url === "string"
        ? part.image_url
        : asRecord(part.image_url)?.url;
      if (typeof imageUrl === "string" && imageUrl) {
        const detail = asRecord(part.image_url)?.detail;
        converted.push({
          type: "input_image",
          image_url: imageUrl,
          ...(typeof detail === "string" ? { detail } : {}),
        });
      }
    } else if (part.type === "file") {
      const file = asRecord(part.file);
      if (file) {
        converted.push({
          type: "input_file",
          ...(typeof file.filename === "string" ? { filename: file.filename } : {}),
          ...(typeof file.file_data === "string" ? { file_data: file.file_data } : {}),
          ...(typeof file.file_id === "string" ? { file_id: file.file_id } : {}),
        });
      }
    }
  }
  return converted.length ? converted : "";
};

export const convertChatCompletionsToResponsesRequest = (
  chatBody: Record<string, unknown>,
): Record<string, unknown> => {
  const instructionsParts: string[] = [];
  const input: Array<Record<string, unknown>> = [];
  const messages = Array.isArray(chatBody.messages) ? chatBody.messages : [];

  for (const rawMsg of messages) {
    const msg = asRecord(rawMsg);
    if (!msg) continue;
    const role = typeof msg.role === "string" ? msg.role : "";
    if (role === "system" || role === "developer") {
      const text = extractTextFromContent(msg.content).trim();
      if (text) instructionsParts.push(text);
      continue;
    }
    if (role === "user") {
      input.push({
        type: "message",
        role: "user",
        content: convertUserContentToResponses(msg.content),
      });
      continue;
    }
    if (role === "assistant") {
      const text = extractTextFromContent(msg.content);
      if (text) {
        input.push({
          type: "message",
          role: "assistant",
          content: [{ type: "output_text", text }],
        });
      }
      if (Array.isArray(msg.tool_calls)) {
        for (const rawCall of msg.tool_calls) {
          const call = asRecord(rawCall);
          const fn = asRecord(call?.function);
          if (!call || !fn || typeof fn.name !== "string") continue;
          const callId = typeof call.id === "string" ? call.id : "";
          const args = typeof fn.arguments === "string"
            ? fn.arguments
            : JSON.stringify(fn.arguments ?? {});
          input.push({
            type: "function_call",
            call_id: callId,
            name: fn.name,
            arguments: args,
          });
        }
      }
      continue;
    }
    if (role === "tool") {
      const callId = typeof msg.tool_call_id === "string" ? msg.tool_call_id : "";
      const output = typeof msg.content === "string"
        ? msg.content
        : JSON.stringify(msg.content ?? "");
      input.push({
        type: "function_call_output",
        call_id: callId,
        output,
      });
    }
  }

  const body: Record<string, unknown> = {
    model: chatBody.model,
    input,
  };
  if (typeof chatBody.stream === "boolean") body.stream = chatBody.stream;
  if (instructionsParts.length) body.instructions = instructionsParts.join("\n\n");

  const maxOutputTokens = typeof chatBody.max_completion_tokens === "number"
    ? chatBody.max_completion_tokens
    : typeof chatBody.max_tokens === "number"
      ? chatBody.max_tokens
      : null;
  if (maxOutputTokens !== null && maxOutputTokens > 0) {
    body.max_output_tokens = maxOutputTokens;
  }

  if (typeof chatBody.temperature === "number") body.temperature = chatBody.temperature;
  if (typeof chatBody.top_p === "number") body.top_p = chatBody.top_p;

  if (Array.isArray(chatBody.tools) && chatBody.tools.length) {
    const tools = chatBody.tools.flatMap((rawTool) => {
      const tool = asRecord(rawTool);
      const fn = asRecord(tool?.function);
      if (tool?.type !== "function" || !fn || typeof fn.name !== "string") return [];
      return [{
        type: "function",
        name: fn.name,
        ...(typeof fn.description === "string" ? { description: fn.description } : {}),
        ...(fn.parameters && typeof fn.parameters === "object" ? { parameters: fn.parameters } : {}),
        ...(typeof fn.strict === "boolean" ? { strict: fn.strict } : {}),
      }];
    });
    if (tools.length) body.tools = tools;
  }

  if (typeof chatBody.tool_choice === "string") {
    body.tool_choice = chatBody.tool_choice;
  } else {
    const choice = asRecord(chatBody.tool_choice);
    const fn = asRecord(choice?.function);
    if (choice?.type === "function" && fn && typeof fn.name === "string") {
      body.tool_choice = { type: "function", name: fn.name };
    }
  }

  const responseFormat = asRecord(chatBody.response_format);
  if (responseFormat?.type === "json_object") {
    body.text = { format: { type: "json_object" } };
  } else if (responseFormat?.type === "json_schema") {
    const schemaSpec = asRecord(responseFormat.json_schema);
    if (schemaSpec && schemaSpec.schema && typeof schemaSpec.schema === "object") {
      body.text = {
        format: {
          type: "json_schema",
          ...(typeof schemaSpec.name === "string" ? { name: schemaSpec.name } : { name: "response" }),
          schema: schemaSpec.schema,
          ...(typeof schemaSpec.strict === "boolean" ? { strict: schemaSpec.strict } : {}),
        },
      };
    }
  }

  return body;
};

const extractResponsesOutput = (payload: Record<string, unknown>) => {
  const outputItems = Array.isArray(payload.output) ? payload.output : [];
  const textParts: string[] = [];
  const reasoningParts: string[] = [];
  const toolCalls: Array<{
    id: string;
    type: "function";
    function: { name: string; arguments: string };
  }> = [];

  for (const rawItem of outputItems) {
    const item = asRecord(rawItem);
    if (!item) continue;
    if (item.type === "message" && Array.isArray(item.content)) {
      for (const rawPart of item.content) {
        const part = asRecord(rawPart);
        if (!part) continue;
        if ((part.type === "output_text" || part.type === "text") && typeof part.text === "string") {
          textParts.push(part.text);
        }
      }
    } else if (item.type === "function_call" && typeof item.name === "string") {
      toolCalls.push({
        id: typeof item.call_id === "string" && item.call_id
          ? item.call_id
          : typeof item.id === "string"
            ? item.id
            : `call_${toolCalls.length}`,
        type: "function",
        function: {
          name: item.name,
          arguments: typeof item.arguments === "string" ? item.arguments : JSON.stringify(item.arguments ?? {}),
        },
      });
    } else if (item.type === "reasoning" && Array.isArray(item.summary)) {
      for (const rawSummary of item.summary) {
        const summary = asRecord(rawSummary);
        if (summary && typeof summary.text === "string" && summary.text) {
          reasoningParts.push(summary.text);
        }
      }
    }
  }

  const text = textParts.length
    ? textParts.join("")
    : typeof payload.output_text === "string"
      ? payload.output_text
      : "";
  return { text, reasoning: reasoningParts.join(""), toolCalls };
};

const mapResponsesFinishReason = (payload: Record<string, unknown>, hasToolCalls: boolean) => {
  if (hasToolCalls) return "tool_calls";
  const incomplete = asRecord(payload.incomplete_details);
  if (payload.status === "incomplete" && incomplete?.reason === "max_output_tokens") {
    return "length";
  }
  return "stop";
};

const mapResponsesUsage = (rawUsage: unknown) => {
  const usage = asRecord(rawUsage);
  if (!usage) return undefined;
  const promptTokens = typeof usage.input_tokens === "number" ? usage.input_tokens : 0;
  const completionTokens = typeof usage.output_tokens === "number" ? usage.output_tokens : 0;
  const totalTokens = typeof usage.total_tokens === "number" ? usage.total_tokens : promptTokens + completionTokens;
  return {
    prompt_tokens: promptTokens,
    completion_tokens: completionTokens,
    total_tokens: totalTokens,
  };
};

export const convertResponsesJsonToChatCompletion = (
  payload: Record<string, unknown>,
): Record<string, unknown> => {
  const { text, reasoning, toolCalls } = extractResponsesOutput(payload);
  const usage = mapResponsesUsage(payload.usage);
  const message: Record<string, unknown> = {
    role: "assistant",
    content: text || (toolCalls.length ? null : ""),
  };
  if (reasoning) message.reasoning_content = reasoning;
  if (toolCalls.length) message.tool_calls = toolCalls;

  return {
    id: typeof payload.id === "string" ? payload.id : "resp",
    object: "chat.completion",
    created: typeof payload.created_at === "number" ? payload.created_at : Math.floor(Date.now() / 1000),
    model: typeof payload.model === "string" ? payload.model : "",
    choices: [{
      index: 0,
      message,
      finish_reason: mapResponsesFinishReason(payload, toolCalls.length > 0),
    }],
    ...(usage ? { usage } : {}),
  };
};

const extractErrorMessage = (payload: Record<string, unknown>): string => {
  const response = asRecord(payload.response);
  const error = asRecord(payload.error) ?? asRecord(response?.error);
  if (typeof error?.message === "string" && error.message.trim()) return error.message;
  if (typeof payload.message === "string" && payload.message.trim()) return payload.message;
  return "OpenAI Responses stream failed.";
};

export const createResponsesToChatCompletionsStream = (
  body: ReadableStream<Uint8Array>,
): ReadableStream<Uint8Array> => {
  const encoder = new TextEncoder();
  const decoder = new TextDecoder();
  let reader: ReadableStreamDefaultReader<Uint8Array> | null = null;
  let buffer = "";
  let responseId = "resp";
  let responseModel = "";
  let sawTextDelta = false;
  let nextToolIndex = 0;
  let finished = false;

  type ToolState = { index: number; callId: string; name: string; addedEmitted: boolean; sawArgsDelta: boolean };
  const toolsByItemId = new Map<string, ToolState>();
  const toolsByOutputIndex = new Map<number, ToolState>();

  const formatChunk = (delta: Record<string, unknown>, finishReason: string | null = null, usage?: Record<string, number>) => {
    const chunk: Record<string, unknown> = {
      id: responseId,
      object: "chat.completion.chunk",
      created: Math.floor(Date.now() / 1000),
      model: responseModel,
      choices: [{ index: 0, delta, finish_reason: finishReason }],
    };
    if (usage) chunk.usage = usage;
    return encoder.encode(`data: ${JSON.stringify(chunk)}\n\n`);
  };

  const ensureToolState = (itemId: string, outputIndex: number | undefined, callId: string, name: string): ToolState => {
    const existing = (itemId ? toolsByItemId.get(itemId) : undefined)
      ?? (outputIndex !== undefined ? toolsByOutputIndex.get(outputIndex) : undefined);
    if (existing) {
      if (callId && !existing.callId) existing.callId = callId;
      if (name && !existing.name) existing.name = name;
      return existing;
    }
    const created: ToolState = {
      index: nextToolIndex,
      callId: callId || itemId || `call_${nextToolIndex}`,
      name,
      addedEmitted: false,
      sawArgsDelta: false,
    };
    nextToolIndex += 1;
    if (itemId) toolsByItemId.set(itemId, created);
    if (outputIndex !== undefined) toolsByOutputIndex.set(outputIndex, created);
    return created;
  };

  const handleEvent = (
    eventName: string,
    rawData: string,
    controller: ReadableStreamDefaultController<Uint8Array>,
  ) => {
    const trimmed = rawData.trim();
    if (!trimmed || trimmed === "[DONE]") return;
    let payload: Record<string, unknown> | null = null;
    try {
      payload = asRecord(JSON.parse(trimmed));
    } catch {
      return;
    }
    if (!payload) return;
    const type = typeof payload.type === "string" ? payload.type : eventName;

    if (type === "response.created" || type === "response.in_progress") {
      const response = asRecord(payload.response);
      if (typeof response?.id === "string") responseId = response.id;
      if (typeof response?.model === "string") responseModel = response.model;
      return;
    }

    if (type === "response.output_text.delta") {
      const delta = typeof payload.delta === "string" ? payload.delta : "";
      if (delta) {
        sawTextDelta = true;
        controller.enqueue(formatChunk({ content: delta }));
      }
      return;
    }

    if (type === "response.output_text.done") {
      const text = typeof payload.text === "string" ? payload.text : "";
      if (!sawTextDelta && text) {
        sawTextDelta = true;
        controller.enqueue(formatChunk({ content: text }));
      }
      return;
    }

    if (type === "response.reasoning_summary_text.delta" || type === "response.reasoning_text.delta") {
      const delta = typeof payload.delta === "string" ? payload.delta : "";
      if (delta) controller.enqueue(formatChunk({ reasoning_content: delta }));
      return;
    }

    if (type === "response.output_item.added") {
      const item = asRecord(payload.item);
      if (item?.type !== "function_call") return;
      const itemId = typeof item.id === "string" ? item.id : "";
      const outputIndex = typeof payload.output_index === "number" ? payload.output_index : undefined;
      const callId = typeof item.call_id === "string" ? item.call_id : itemId;
      const name = typeof item.name === "string" ? item.name : "";
      const state = ensureToolState(itemId, outputIndex, callId, name);
      if (!state.addedEmitted) {
        state.addedEmitted = true;
        controller.enqueue(formatChunk({
          tool_calls: [{
            index: state.index,
            id: state.callId,
            type: "function",
            function: { name: state.name, arguments: "" },
          }],
        }));
      }
      return;
    }

    if (type === "response.function_call_arguments.delta") {
      const itemId = typeof payload.item_id === "string" ? payload.item_id : "";
      const outputIndex = typeof payload.output_index === "number" ? payload.output_index : undefined;
      const state = ensureToolState(itemId, outputIndex, itemId, "");
      if (!state.addedEmitted) {
        state.addedEmitted = true;
        controller.enqueue(formatChunk({
          tool_calls: [{
            index: state.index,
            id: state.callId,
            type: "function",
            function: { name: state.name, arguments: "" },
          }],
        }));
      }
      const delta = typeof payload.delta === "string" ? payload.delta : "";
      if (delta) {
        state.sawArgsDelta = true;
        controller.enqueue(formatChunk({
          tool_calls: [{ index: state.index, function: { arguments: delta } }],
        }));
      }
      return;
    }

    if (type === "response.output_item.done") {
      const item = asRecord(payload.item);
      if (item?.type !== "function_call") return;
      const itemId = typeof item.id === "string" ? item.id : "";
      const outputIndex = typeof payload.output_index === "number" ? payload.output_index : undefined;
      const callId = typeof item.call_id === "string" ? item.call_id : itemId;
      const name = typeof item.name === "string" ? item.name : "";
      const state = ensureToolState(itemId, outputIndex, callId, name);
      if (!state.addedEmitted) {
        state.addedEmitted = true;
        controller.enqueue(formatChunk({
          tool_calls: [{
            index: state.index,
            id: state.callId,
            type: "function",
            function: { name: state.name, arguments: "" },
          }],
        }));
      }
      const args = typeof item.arguments === "string" ? item.arguments : "";
      if (!state.sawArgsDelta && args) {
        state.sawArgsDelta = true;
        controller.enqueue(formatChunk({
          tool_calls: [{ index: state.index, function: { arguments: args } }],
        }));
      }
      return;
    }

    if (type === "response.completed" || type === "response.incomplete") {
      const response = asRecord(payload.response) ?? payload;
      if (typeof response.id === "string") responseId = response.id;
      if (typeof response.model === "string") responseModel = response.model;
      const extracted = extractResponsesOutput(response);
      if (!sawTextDelta && extracted.text) {
        sawTextDelta = true;
        controller.enqueue(formatChunk({ content: extracted.text }));
      }
      if (nextToolIndex === 0 && extracted.toolCalls.length) {
        for (const call of extracted.toolCalls) {
          const index = nextToolIndex;
          nextToolIndex += 1;
          controller.enqueue(formatChunk({
            tool_calls: [{
              index,
              id: call.id,
              type: "function",
              function: { name: call.function.name, arguments: call.function.arguments },
            }],
          }));
        }
      }
      const usage = mapResponsesUsage(response.usage);
      const finishReason = mapResponsesFinishReason(response, nextToolIndex > 0);
      controller.enqueue(formatChunk({}, finishReason, usage));
      controller.enqueue(encoder.encode("data: [DONE]\n\n"));
      finished = true;
      return;
    }

    if (type === "response.failed" || type === "error") {
      finished = true;
      controller.error(new Error(extractErrorMessage(payload)));
    }
  };

  const drainBlocks = (controller: ReadableStreamDefaultController<Uint8Array>, flush = false) => {
    const normalized = buffer.replace(/\r\n/g, "\n");
    const parts = normalized.split("\n\n");
    buffer = flush ? "" : (parts.pop() ?? "");
    for (const block of parts) {
      if (finished) return;
      if (!block.trim()) continue;
      let eventName = "";
      const dataLines: string[] = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
      }
      if (dataLines.length) handleEvent(eventName, dataLines.join("\n"), controller);
    }
  };

  return new ReadableStream<Uint8Array>({
    start(controller) {
      reader = body.getReader();
      const pump = async () => {
        try {
          while (!finished) {
            const { done, value } = await reader!.read();
            if (done) {
              buffer += decoder.decode();
              drainBlocks(controller, true);
              if (!finished) controller.close();
              return;
            }
            buffer += decoder.decode(value, { stream: true });
            drainBlocks(controller, false);
          }
          if (finished) {
            try { controller.close(); } catch { /* already closed or errored */ }
          }
        } catch (error) {
          if (!finished) controller.error(error);
        }
      };
      void pump();
    },
    cancel(reason) {
      finished = true;
      return reader?.cancel(reason);
    },
  });
};

export const fetchOpenAiResponsesAsChatCompletions = async (
  baseFetch: typeof fetch,
  targetUrl: string,
  init: RequestInit,
  chatPayload: Record<string, unknown>,
  options?: {
    stripTemperature?: boolean;
    onTemperatureUnsupported?: () => void;
    isTemperatureError?: (bodyText: string) => boolean;
  },
): Promise<Response> => {
  const responsesPayload = convertChatCompletionsToResponsesRequest(chatPayload);
  if (options?.stripTemperature && "temperature" in responsesPayload) {
    delete responsesPayload.temperature;
  }
  const wantsStream = responsesPayload.stream === true;
  let response = await baseFetch(targetUrl, {
    ...init,
    body: JSON.stringify(responsesPayload),
  });

  if (
    response.status === 400
    && !init.signal?.aborted
    && "temperature" in responsesPayload
    && options?.isTemperatureError
  ) {
    const raw = await response.clone().text().catch(() => "");
    if (options.isTemperatureError(raw)) {
      options.onTemperatureUnsupported?.();
      delete responsesPayload.temperature;
      await response.body?.cancel().catch(() => undefined);
      response = await baseFetch(targetUrl, {
        ...init,
        body: JSON.stringify(responsesPayload),
      });
    }
  }

  if (!response.ok) return response;

  const contentType = (response.headers.get("content-type") ?? "").toLowerCase();
  if ((wantsStream || contentType.includes("text/event-stream")) && response.body) {
    const headers = new Headers(response.headers);
    headers.set("content-type", "text/event-stream; charset=utf-8");
    headers.delete("content-length");
    return new Response(createResponsesToChatCompletionsStream(response.body), {
      status: response.status,
      headers,
    });
  }

  const rawJson = await response.json().catch(() => null);
  const record = asRecord(rawJson);
  if (!record) return response;
  const converted = convertResponsesJsonToChatCompletion(record);
  const headers = new Headers(response.headers);
  headers.set("content-type", "application/json");
  headers.delete("content-length");
  return new Response(JSON.stringify(converted), {
    status: response.status,
    headers,
  });
};
