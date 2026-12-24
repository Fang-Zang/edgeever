import { useCallback, useEffect, useRef, useState, type Dispatch, type MutableRefObject, type SetStateAction } from "react";
import type { CompanionStreamStatus } from "@edgeever/client";
import type {
  CompanionAction,
  CompanionAnswer,
  CompanionEvent,
  CompanionTurn,
} from "@edgeever/shared";
import { api, ApiRequestError } from "@/lib/api";
import { createClientUuid } from "@/lib/client-id";
import {
  formatCompanionErrorMessage,
  mergeCompanionServerTurns,
  upsertCompanionTurn,
} from "./ai-sidebar-companion-state";
import {
  attachmentServerCode,
  explainCompanionDiagnostics,
  explainCompanionError,
  readAiSidebarThread,
  writeAiSidebarThread,
  type ActiveTurn,
  type PendingAttachment,
} from "./ai-sidebar-helpers";

export type UseAiSidebarCompanionOptions = {
  companionAvailable: boolean;
  source: "builtin" | "local";
  aliveRef: MutableRefObject<boolean>;
  lockedRef: MutableRefObject<boolean>;
  activeRef: MutableRefObject<ActiveTurn | null>;
  attachmentSnapshotRef: MutableRefObject<PendingAttachment[]>;
  setBusy: Dispatch<SetStateAction<boolean>>;
  setError: Dispatch<SetStateAction<string | null>>;
  restoreAttachments: (snapshot: PendingAttachment[]) => void;
  beforeCompanionApply?: () => Promise<void>;
  onCompanionNotesChanged?: () => Promise<void>;
  t: (key: string) => string;
};

export function useAiSidebarCompanion({
  companionAvailable,
  source,
  aliveRef,
  lockedRef,
  activeRef,
  attachmentSnapshotRef,
  setBusy,
  setError,
  restoreAttachments,
  beforeCompanionApply,
  onCompanionNotesChanged,
  t,
}: UseAiSidebarCompanionOptions) {
  const [turns, setTurns] = useState<CompanionTurn[]>([]);
  const [actions, setActions] = useState<CompanionAction[]>([]);
  const [threadId, setThreadId] = useState<string>(() => readAiSidebarThread() ?? createClientUuid());
  const [conflicts, setConflicts] = useState<Record<string, string>>({});
  const [acting, setActing] = useState(false);
  const [loading, setLoading] = useState(true);
  const [turnFailures, setTurnFailures] = useState<Record<string, string>>({});
  const [liveStatuses, setLiveStatuses] = useState<Record<string, CompanionStreamStatus>>({});
  const [useMemory, setUseMemory] = useState(false);
  const threadPinnedRef = useRef(false);
  const turnFailuresRef = useRef<Record<string, string>>({});
  turnFailuresRef.current = turnFailures;

  const pendingDeltasRef = useRef(new Map<string, string>());
  const flushedFirstDeltaRef = useRef(new Set<string>());
  const flushHandleRef = useRef<{ id: number; raf: boolean } | null>(null);

  const setTurnLiveStatus = useCallback((id: string, status: CompanionStreamStatus) => {
    if (!aliveRef.current) return;
    setLiveStatuses((previous) => ({ ...previous, [id]: status }));
  }, [aliveRef]);

  const clearTurnLiveStatus = useCallback((id: string) => {
    flushedFirstDeltaRef.current.delete(id);
    if (!aliveRef.current) return;
    setLiveStatuses((previous) => {
      if (!(id in previous)) return previous;
      const next = { ...previous };
      delete next[id];
      return next;
    });
  }, [aliveRef]);

  const cancelScheduledFlush = useCallback(() => {
    const handle = flushHandleRef.current;
    if (!handle) return;
    flushHandleRef.current = null;
    if (handle.raf && typeof window !== "undefined" && typeof window.cancelAnimationFrame === "function") {
      window.cancelAnimationFrame(handle.id);
    } else if (typeof window !== "undefined") {
      window.clearTimeout(handle.id);
    }
  }, []);

  const flushPendingDeltas = useCallback(() => {
    cancelScheduledFlush();
    const pending = pendingDeltasRef.current;
    if (pending.size === 0 || !aliveRef.current) {
      pending.clear();
      return;
    }
    const batch = new Map(pending);
    pending.clear();
    setTurns((previous) => {
      let changed = false;
      const next = previous.map((turn) => {
        const delta = batch.get(turn.id);
        if (!delta) return turn;
        changed = true;
        return { ...turn, response: turn.response + delta };
      });
      return changed ? next : previous;
    });
  }, [aliveRef, cancelScheduledFlush]);

  const scheduleDeltaFlush = useCallback(() => {
    if (flushHandleRef.current) return;
    if (typeof window !== "undefined" && typeof window.requestAnimationFrame === "function") {
      flushHandleRef.current = { id: window.requestAnimationFrame(flushPendingDeltas), raf: true };
    } else if (typeof window !== "undefined") {
      flushHandleRef.current = { id: window.setTimeout(flushPendingDeltas, 16), raf: false };
    }
  }, [flushPendingDeltas]);

  useEffect(() => () => {
    cancelScheduledFlush();
    pendingDeltasRef.current.clear();
  }, [cancelScheduledFlush]);

  const explainDiagnostics = useCallback(
    (diagnostics?: Parameters<typeof explainCompanionDiagnostics>[1]) =>
      explainCompanionDiagnostics(t, diagnostics),
    [t],
  );

  const explainError = useCallback(
    (cause: unknown) => explainCompanionError(t, cause),
    [t],
  );
  const explainErrorRef = useRef(explainError);
  explainErrorRef.current = explainError;

  const reloadCompanion = useCallback(async () => {
    const [turnResult, actionResult] = await Promise.all([
      api.listCompanionTurns(),
      api.listCompanionActions(),
    ]);
    if (!aliveRef.current) return;
    const failedIds = new Set(Object.keys(turnFailuresRef.current));
    const activeTurnId = activeRef.current?.kind === "companion" ? activeRef.current.id : null;
    setTurns((localTurns) => mergeCompanionServerTurns(turnResult.turns, localTurns, {
      activeTurnId,
      failedTurnIds: failedIds,
    }));
    setActions(actionResult.actions);
    setThreadId((current) => {
      if (threadPinnedRef.current) return current;
      const stored = readAiSidebarThread();
      const ids = new Set(turnResult.turns.map((turn) => turn.threadId));
      if (stored && ids.has(stored)) return stored;
      return turnResult.turns[0]?.threadId ?? current;
    });
  }, [activeRef, aliveRef]);

  useEffect(() => {
    if (!companionAvailable || source === "local") {
      setLoading(false);
      return;
    }
    let cancelled = false;
    setLoading(true);
    void Promise.all([
      reloadCompanion(),
      api.getCompanionDiscoverySettings().then((result) => {
        if (!cancelled && aliveRef.current) setUseMemory(result.settings.useMemory === true);
      }),
    ]).catch((cause) => {
      if (!cancelled && aliveRef.current) setError(explainErrorRef.current(cause));
    }).finally(() => {
      if (!cancelled && aliveRef.current) setLoading(false);
    });
    return () => { cancelled = true; };
  }, [aliveRef, companionAvailable, reloadCompanion, setError, source]);

  const applyStreamEvent = useCallback((id: string, event: CompanionEvent) => {
    if (!aliveRef.current) return;
    if (event.type === "text-delta") {
      if (event.text && !flushedFirstDeltaRef.current.has(id)) {
        flushedFirstDeltaRef.current.add(id);
        setTurns((previous) => previous.map((turn) => (
          turn.id === id ? { ...turn, response: turn.response + event.text } : turn
        )));
        return;
      }
      pendingDeltasRef.current.set(id, (pendingDeltasRef.current.get(id) ?? "") + event.text);
      scheduleDeltaFlush();
      return;
    }
    if (event.type === "process") {
      pendingDeltasRef.current.delete(id);
      flushedFirstDeltaRef.current.delete(id);
      flushPendingDeltas();
      setTurns((previous) => previous.map((turn) => (
        turn.id === id ? { ...turn, process: event.text, response: "" } : turn
      )));
      return;
    }
    flushPendingDeltas();
    if (event.type === "tools") {
      setTurns((previous) => previous.map((turn) => (
        turn.id === id ? { ...turn, tools: event.tools, todos: event.todos, questions: event.questions } : turn
      )));
    }
    if (event.type === "done") {
      setTurns((previous) => upsertCompanionTurn(previous, event.turn));
    }
    if (event.type === "error") {
      const detail = explainDiagnostics(event.diagnostics);
      const explanation = explainError(new ApiRequestError(event.code, 0, event.code));
      const message = formatCompanionErrorMessage(
        event.code,
        explanation,
        detail,
        event.diagnostics?.gatewayMessage,
      );
      setError(message);
      setTurnFailures((previous) => ({ ...previous, [id]: message }));
      if (attachmentServerCode(event.code)) restoreAttachments(attachmentSnapshotRef.current);
    }
  }, [aliveRef, attachmentSnapshotRef, explainDiagnostics, explainError, flushPendingDeltas, restoreAttachments, scheduleDeltaFlush, setError]);

  const recoverTurn = useCallback(async (id: string) => {
    flushPendingDeltas();
    try {
      const { turn } = await api.getCompanionTurn(id);
      if (aliveRef.current) setTurns((previous) => upsertCompanionTurn(previous, turn));
    } catch {
      if (aliveRef.current) {
        turnFailuresRef.current = { ...turnFailuresRef.current, [id]: turnFailuresRef.current[id] ?? "" };
        setTurns((previous) => previous.map((item) => (
          item.id === id && item.status === "running" ? { ...item, status: "failed" } : item
        )));
      }
    }
    if (aliveRef.current) await reloadCompanion().catch(() => undefined);
    await onCompanionNotesChanged?.()?.catch(() => undefined);
  }, [aliveRef, flushPendingDeltas, onCompanionNotesChanged, reloadCompanion]);

  const resume = (turn: CompanionTurn, answers?: CompanionAnswer[]) => {
    if (lockedRef.current) return;
    const controller = new AbortController();
    lockedRef.current = true;
    setBusy(true);
    setError(null);
    activeRef.current = { id: turn.id, kind: "companion", controller, started: true };
    setTurns((previous) => previous.map((item) => (
      item.id === turn.id ? { ...item, status: "running" } : item
    )));
    setTurnLiveStatus(turn.id, { phase: "preparing", startedAt: Date.now() });
    void (async () => {
      let completed = false;
      try {
        await api.resumeCompanionTurn(turn.id, answers ? { answers } : {}, {
          signal: controller.signal,
          maxRetries: 3,
          onStatus: (status) => setTurnLiveStatus(turn.id, status),
          onEvent: (event) => {
            if (event.type === "done") completed = true;
            applyStreamEvent(turn.id, event);
          },
        });
      } catch (cause) {
        if (aliveRef.current && !controller.signal.aborted && !completed) {
          const message = explainError(cause);
          setError(message);
          setTurnFailures((previous) => ({ ...previous, [turn.id]: message }));
        }
      } finally {
        if (activeRef.current?.id === turn.id) activeRef.current = null;
        lockedRef.current = false;
        clearTurnLiveStatus(turn.id);
        if (aliveRef.current) setBusy(false);
        if (aliveRef.current) await recoverTurn(turn.id);
      }
    })();
  };

  const applyAction = async (action: CompanionAction) => {
    if (lockedRef.current) return;
    lockedRef.current = true;
    setActing(true);
    setError(null);
    try {
      await beforeCompanionApply?.();
      const result = await api.applyCompanionAction(action.id);
      if (aliveRef.current) {
        setConflicts((current) => {
          const next = { ...current };
          delete next[action.id];
          return next;
        });
        setActions((previous) => previous.map((item) => (item.id === action.id ? result.action : item)));
      }
      try {
        await onCompanionNotesChanged?.();
      } catch {
        if (aliveRef.current) setError(t("companion.actions.syncFailed"));
      }
      await reloadCompanion().catch(() => undefined);
    } catch (cause) {
      if (cause instanceof ApiRequestError && (cause.status === 409 || cause.code === "companion_action_conflict")) {
        if (aliveRef.current) {
          setConflicts((current) => ({ ...current, [action.id]: t("aiAssistant.sidebar.proposalConflict") }));
        }
        return;
      }
      if (aliveRef.current) setError(explainError(cause));
    } finally {
      lockedRef.current = false;
      if (aliveRef.current) setActing(false);
    }
  };

  const dismissAction = async (action: CompanionAction) => {
    if (lockedRef.current) return;
    lockedRef.current = true;
    setActing(true);
    try {
      await api.dismissCompanionAction(action.id);
      await reloadCompanion();
    } catch (cause) {
      if (aliveRef.current) setError(explainError(cause));
    } finally {
      lockedRef.current = false;
      if (aliveRef.current) setActing(false);
    }
  };

  const rememberThread = useCallback((id: string) => {
    threadPinnedRef.current = true;
    setThreadId(id);
    setError(null);
    writeAiSidebarThread(id);
  }, [setError]);

  const pinThread = useCallback(() => {
    threadPinnedRef.current = true;
  }, []);

  return {
    turns,
    setTurns,
    actions,
    threadId,
    rememberThread,
    pinThread,
    conflicts,
    acting,
    loading,
    turnFailures,
    setTurnFailures,
    liveStatuses,
    setTurnLiveStatus,
    clearTurnLiveStatus,
    useMemory,
    explainError,
    reloadCompanion,
    applyStreamEvent,
    recoverTurn,
    resume,
    applyAction,
    dismissAction,
  };
}
