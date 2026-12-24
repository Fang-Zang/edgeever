import { describe, expect, test } from "bun:test";
import {
  formatCompanionErrorMessage,
  mergeCompanionServerTurns,
  upsertCompanionTurn,
} from "./ai-sidebar-companion-state.ts";

const makeTurn = (id, overrides = {}) => ({
  id,
  threadId: "thread-1",
  message: `msg-${id}`,
  response: "",
  process: "",
  status: "completed",
  sources: [],
  tools: [],
  todos: [],
  questions: [],
  mentions: [],
  model: "gpt-5",
  inputTokens: null,
  outputTokens: null,
  createdAt: "2026-12-24T00:00:00.000Z",
  ...overrides,
});

describe("upsertCompanionTurn", () => {
  test("prepends new turn and replaces existing turn in place", () => {
    const existing = makeTurn("a", { response: "old" });
    const inserted = makeTurn("b", { response: "new" });
    expect(upsertCompanionTurn([existing], inserted).map((t) => t.id)).toEqual(["b", "a"]);

    const updated = makeTurn("a", { response: "updated" });
    expect(upsertCompanionTurn([inserted, existing], updated)).toEqual([inserted, updated]);
  });
});

describe("mergeCompanionServerTurns", () => {
  test("preserves in-flight active turn when server list does not include it yet", () => {
    const server = [makeTurn("old", { response: "done" })];
    const active = makeTurn("live", { status: "running", response: "streaming..." });
    const merged = mergeCompanionServerTurns(server, [active, ...server], { activeTurnId: "live" });
    expect(merged.map((t) => t.id)).toEqual(["live", "old"]);
  });

  test("preserves richer local streaming progress over lagging server snapshot", () => {
    const server = [makeTurn("live", { status: "running", response: "hi", process: "step1" })];
    const local = [makeTurn("live", { status: "running", response: "hi there, streaming", process: "step1\nstep2" })];
    const merged = mergeCompanionServerTurns(server, local, { activeTurnId: "live" });
    expect(merged[0].response).toBe("hi there, streaming");
    expect(merged[0].process).toBe("step1\nstep2");
  });

  test("keeps unpersisted failed turn so error context does not vanish on reload", () => {
    const server = [makeTurn("old", { response: "done" })];
    const failed = makeTurn("bad", { status: "failed" });
    const merged = mergeCompanionServerTurns(server, [failed, ...server], {
      failedTurnIds: new Set(["bad"]),
    });
    expect(merged.map((t) => t.id)).toEqual(["bad", "old"]);
  });

  test("drops stale local turns that are neither active nor tracked failed", () => {
    const server = [makeTurn("old", { response: "done" })];
    const stale = makeTurn("gone", { status: "completed" });
    const merged = mergeCompanionServerTurns(server, [stale, ...server], {});
    expect(merged.map((t) => t.id)).toEqual(["old"]);
  });
});

describe("formatCompanionErrorMessage", () => {
  test("drops misleading tool-calling message for non-tool parameter HTTP 400 errors", () => {
    const result = formatCompanionErrorMessage(
      "ai_provider_request_rejected",
      "默认模型拒绝了这次请求。请确认该模型支持工具调用，或更换默认模型。",
      "请求被拒绝 (HTTP 400): Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.",
      "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.",
    );
    expect(result).toBe(
      "请求被拒绝 (HTTP 400): Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.",
    );
  });

  test("keeps tool-calling hint when gateway error mentions tools", () => {
    const result = formatCompanionErrorMessage(
      "ai_provider_request_rejected",
      "默认模型拒绝了这次请求。请确认该模型支持工具调用，或更换默认模型。",
      "请求被拒绝 (HTTP 400): tools are not supported for this model",
      "tools are not supported for this model",
    );
    expect(result).toContain("请确认该模型支持工具调用");
    expect(result).toContain("tools are not supported");
  });

  test("uses detail directly for companion_generation_failed", () => {
    expect(formatCompanionErrorMessage("companion_generation_failed", "fallback", "detail", "raw")).toBe("detail");
    expect(formatCompanionErrorMessage("companion_generation_failed", "fallback", "")).toBe("fallback");
  });
});
