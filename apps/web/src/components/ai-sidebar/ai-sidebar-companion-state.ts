import type { CompanionTurn } from "@edgeever/shared";

export const upsertCompanionTurn = (turns: CompanionTurn[], turn: CompanionTurn): CompanionTurn[] => {
  const index = turns.findIndex((item) => item.id === turn.id);
  if (index < 0) return [turn, ...turns];
  const next = turns.slice();
  next[index] = turn;
  return next;
};

export const mergeCompanionServerTurns = (
  serverTurns: CompanionTurn[],
  localTurns: CompanionTurn[],
  options: {
    activeTurnId?: string | null;
    failedTurnIds?: ReadonlySet<string>;
  } = {},
): CompanionTurn[] => {
  const serverIds = new Set(serverTurns.map((turn) => turn.id));
  const merged = serverTurns.map((serverTurn) => {
    if (!options.activeTurnId || serverTurn.id !== options.activeTurnId) return serverTurn;
    const localTurn = localTurns.find((item) => item.id === serverTurn.id);
    if (!localTurn || localTurn.status !== "running") return serverTurn;
    if (
      localTurn.response.length >= serverTurn.response.length
      || localTurn.process.length > serverTurn.process.length
    ) {
      return {
        ...serverTurn,
        response: localTurn.response.length >= serverTurn.response.length ? localTurn.response : serverTurn.response,
        process: localTurn.process.length >= serverTurn.process.length ? localTurn.process : serverTurn.process,
        tools: localTurn.tools.length >= serverTurn.tools.length ? localTurn.tools : serverTurn.tools,
        todos: localTurn.todos.length >= serverTurn.todos.length ? localTurn.todos : serverTurn.todos,
        questions: localTurn.questions.length >= serverTurn.questions.length ? localTurn.questions : serverTurn.questions,
        status: localTurn.status,
      };
    }
    return serverTurn;
  });

  const extraTurns: CompanionTurn[] = [];
  for (const localTurn of localTurns) {
    if (serverIds.has(localTurn.id)) continue;
    const keepActive = Boolean(options.activeTurnId && localTurn.id === options.activeTurnId);
    const keepFailed = Boolean(options.failedTurnIds?.has(localTurn.id) && localTurn.status === "failed");
    if (keepActive || keepFailed) extraTurns.push(localTurn);
  }

  return extraTurns.length ? [...extraTurns, ...merged] : merged;
};

const TOOL_REJECTION_PATTERN = /\b(?:tool|tools|function|functions|tool_choice)\b/i;

export const formatCompanionErrorMessage = (
  code: string,
  explanation: string,
  detail: string,
  gatewayMessage?: string,
): string => {
  if (code === "companion_generation_failed") return detail || explanation;
  if (
    code === "ai_provider_request_rejected"
    && detail
    && gatewayMessage
    && !TOOL_REJECTION_PATTERN.test(gatewayMessage)
  ) {
    return detail;
  }
  return [explanation, detail].filter(Boolean).join(" ");
};
