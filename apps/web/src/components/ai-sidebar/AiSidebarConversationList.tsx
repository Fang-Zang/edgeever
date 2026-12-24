import { Fragment, memo, useCallback, useEffect, useRef, useState, type MouseEvent, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { Download, Loader2, RotateCcw, Sparkles } from "lucide-react";
import { useStickToBottomContext } from "use-stick-to-bottom";
import type { CompanionStreamStatus } from "@edgeever/client";
import type { CompanionAction, CompanionAnswer, CompanionTurn } from "@edgeever/shared";
import { Button } from "@/components/ui/button";
import {
  Conversation,
  ConversationContent,
  ConversationEmptyState,
  ConversationScrollButton,
} from "@/components/ai-elements/conversation";
import { Image } from "@/components/ai-elements/image";
import { Message, MessageContent } from "@/components/ai-elements/message";
import { Reasoning, ReasoningContent, ReasoningTrigger } from "@/components/ai-elements/reasoning";
import type { SelectionAiLanguage } from "@/lib/selection-ai";
import { CompanionCreatedNoteLinks } from "../CompanionCreatedNoteLinks";
import { CompanionQuestionForm } from "../CompanionQuestionForm";
import { AiSidebarLocalProcess } from "./AiSidebarLocalProcess";
import { AiSidebarMessage } from "./AiSidebarMessage";
import {
  AttachmentChips,
  NoteEditDiff,
  SelectionReplyActions,
} from "./AiSidebarComposer";
import {
  EMPTY_IMAGE_BYTES,
  linkedCompanionText,
  noteEditDraft,
  SIDEBAR_THREAD_CLASS_NAME,
  SIDEBAR_USER_MESSAGE_CLASS_NAME,
  type LocalTurn,
} from "./ai-sidebar-helpers";

export type AiSidebarConversationListProps = {
  menuThreadId: string;
  loading: boolean;
  visibleCompanion: boolean;
  threadTurns: CompanionTurn[];
  localThreadTurns: LocalTurn[];
  visibleTurnsLength: number;
  hasCurrentDraft: boolean;
  draftSlot: number;
  draftTurn: ReactNode;
  running: boolean;
  busy: boolean;
  acting: boolean;
  actions: CompanionAction[];
  conflicts: Record<string, string>;
  turnFailures: Record<string, string>;
  liveStatuses?: Record<string, CompanionStreamStatus>;
  selectionTurnKinds: Record<string, "explain" | "translate">;
  selectionPinned: boolean;
  onOpenLinkedNote: (
    event: MouseEvent<HTMLElement>,
    sources: Array<{ id: string; notebookId?: string }>,
  ) => void;
  onOpenCompanionNote?: (
    id: string,
    notebookId: string,
    options?: { search?: string; heading?: string | null },
  ) => void;
  onResumeTurn: (turn: CompanionTurn, answers?: CompanionAnswer[]) => void;
  onRetryTurn?: (turn: CompanionTurn) => void;
  onApplyAction: (action: CompanionAction) => void;
  onDismissAction: (action: CompanionAction) => void;
  onReplaceSelection?: (replacement: string) => boolean;
  onRetranslateSelection: (language: SelectionAiLanguage) => void;
};

const statusLabelFor = (status: CompanionStreamStatus, isZh: boolean): string => {
  switch (status.phase) {
    case "preparing":
      return isZh ? "正在准备上下文…" : "Preparing context…";
    case "waiting":
      return isZh ? "已发送请求，等待模型响应…" : "Waiting for model response…";
    case "thinking":
      return isZh ? "模型正在思考…" : "Thinking…";
    case "tooling":
      return status.toolName
        ? (isZh ? `正在调用工具 (${status.toolName})…` : `Running tool (${status.toolName})…`)
        : (isZh ? "正在调用工具…" : "Running tool…");
    case "responding":
      return isZh ? "正在生成回复…" : "Generating response…";
    case "retrying": {
      const attempt = status.attempt ?? 1;
      const maxAttempts = status.maxAttempts ?? 3;
      return isZh
        ? `连接波动，正在自动重试 (${attempt}/${maxAttempts})…`
        : `Connection interrupted, retrying (${attempt}/${maxAttempts})…`;
    }
  }
};

const CompanionLiveStatusIndicator = ({ status }: { status: CompanionStreamStatus }) => {
  const { i18n } = useTranslation();
  const [elapsed, setElapsed] = useState(() => Math.max(0, Math.floor((Date.now() - status.startedAt) / 1000)));
  useEffect(() => {
    setElapsed(Math.max(0, Math.floor((Date.now() - status.startedAt) / 1000)));
    const timer = window.setInterval(() => {
      setElapsed(Math.max(0, Math.floor((Date.now() - status.startedAt) / 1000)));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [status.startedAt]);
  const isZh = (i18n.resolvedLanguage ?? i18n.language ?? "").toLowerCase().startsWith("zh");
  const label = statusLabelFor(status, isZh);
  return (
    <p role="status" className="flex items-center gap-2 text-xs text-slate-500">
      <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" aria-hidden="true" />
      <span>{label}{elapsed >= 2 ? ` (${elapsed}s)` : ""}</span>
    </p>
  );
};

const StickToBottomOnNewTurn = ({ latestTurnId, latestTurnRunning }: { latestTurnId: string | null; latestTurnRunning: boolean }) => {
  const { scrollToBottom } = useStickToBottomContext();
  const seenTurnIdRef = useRef<string | null>(latestTurnId);
  useEffect(() => {
    if (!latestTurnId || latestTurnId === seenTurnIdRef.current) return;
    seenTurnIdRef.current = latestTurnId;
    if (latestTurnRunning) void scrollToBottom("instant");
  }, [latestTurnId, latestTurnRunning, scrollToBottom]);
  return null;
};

type CompanionTurnRowProps = {
  turn: CompanionTurn;
  actions: CompanionAction[];
  conflicts: Record<string, string>;
  failureMessage?: string;
  liveStatus?: CompanionStreamStatus;
  selectionKind?: "explain" | "translate";
  selectionPinned: boolean;
  running: boolean;
  busy: boolean;
  acting: boolean;
  onOpenLinkedNote: AiSidebarConversationListProps["onOpenLinkedNote"];
  onOpenCompanionNote?: AiSidebarConversationListProps["onOpenCompanionNote"];
  onResumeTurn: AiSidebarConversationListProps["onResumeTurn"];
  onRetryTurn?: AiSidebarConversationListProps["onRetryTurn"];
  onApplyAction: AiSidebarConversationListProps["onApplyAction"];
  onDismissAction: AiSidebarConversationListProps["onDismissAction"];
  onReplaceSelection?: AiSidebarConversationListProps["onReplaceSelection"];
  onRetranslateSelection: AiSidebarConversationListProps["onRetranslateSelection"];
};

const CompanionTurnRow = memo(function CompanionTurnRow({
  turn,
  actions,
  conflicts,
  failureMessage,
  liveStatus,
  selectionKind,
  selectionPinned,
  running,
  busy,
  acting,
  onOpenLinkedNote,
  onOpenCompanionNote,
  onResumeTurn,
  onRetryTurn,
  onApplyAction,
  onDismissAction,
  onReplaceSelection,
  onRetranslateSelection,
}: CompanionTurnRowProps) {
  const { t, i18n } = useTranslation();
  const isZh = (i18n.resolvedLanguage ?? i18n.language ?? "").toLowerCase().startsWith("zh");
  const pendingActions = actions.filter((action) => action.turnId === turn.id && action.status === "pending");

  return (
    <div className="space-y-2" onClick={(event) => onOpenLinkedNote(event, turn.sources)}>
      <Message from="user">
        <MessageContent className={SIDEBAR_USER_MESSAGE_CLASS_NAME}>
          {turn.message}
        </MessageContent>
        <AttachmentChips items={turn.attachments ?? []} />
      </Message>
      <Message from="assistant">
        {turn.process?.trim() ? (
          <Reasoning isStreaming={turn.status === "running"} className="mb-2">
            <ReasoningTrigger
              className="-ml-1 min-h-7 w-fit gap-1.5 rounded-sm px-1 py-1 text-xs leading-4 text-slate-500 hover:text-slate-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-slate-400 [&_svg]:size-3"
              getThinkingMessage={() => t("companion.process")}
            />
            <ReasoningContent className="mt-2 text-xs leading-5">
              {turn.process}
            </ReasoningContent>
          </Reasoning>
        ) : turn.status === "running" && liveStatus?.reasoning?.trim() ? (
          <Reasoning isStreaming={!turn.response} defaultOpen className="mb-2">
            <ReasoningTrigger
              className="-ml-1 min-h-7 w-fit gap-1.5 rounded-sm px-1 py-1 text-xs leading-4 text-slate-500 hover:text-slate-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-slate-400 [&_svg]:size-3"
              getThinkingMessage={() => t("companion.process")}
            />
            <ReasoningContent className="mt-2 text-xs leading-5">
              {liveStatus.reasoning}
            </ReasoningContent>
          </Reasoning>
        ) : null}
        {turn.status === "running" && (!turn.response || liveStatus?.phase === "retrying" || liveStatus?.phase === "tooling") ? (
          liveStatus ? (
            <CompanionLiveStatusIndicator status={liveStatus} />
          ) : (
            <p role="status" className="flex items-center gap-2 text-xs text-slate-500">
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
              {t("aiAssistant.sidebar.working")}
            </p>
          )
        ) : null}
        {turn.tools?.length ? (
          <ul className="space-y-1 text-xs text-slate-500">
            {turn.tools.map((tool) => (
              <li key={tool.id}>
                {t("aiAssistant.sidebar.toolProgress", {
                  name: tool.name,
                  status: tool.status,
                })}
              </li>
            ))}
          </ul>
        ) : null}
        {turn.response ? (
          <AiSidebarMessage isAnimating={turn.status === "running"}>
            {linkedCompanionText(turn.response, turn)}
          </AiSidebarMessage>
        ) : null}
        {onOpenCompanionNote ? (
          <CompanionCreatedNoteLinks
            response={turn.response}
            tools={turn.tools ?? []}
            onOpenNote={onOpenCompanionNote}
          />
        ) : null}
        {turn.status === "interrupted" && turn.questions?.length && !running ? (
          <CompanionQuestionForm
            questions={turn.questions}
            busy={busy || acting}
            onSubmit={(answers) => onResumeTurn(turn, answers)}
          />
        ) : null}
        {turn.status === "interrupted" && !turn.questions?.length && !running ? (
          <Button
            type="button"
            size="sm"
            variant="outline"
            disabled={busy || acting}
            onClick={() => onResumeTurn(turn)}
          >
            {t("companion.continue")}
          </Button>
        ) : null}
        {turn.status === "failed" || turn.status === "cancelled" ? (
          <div className="space-y-1.5">
            <p className="text-xs text-slate-500">{t(`companion.status.${turn.status}`)}</p>
            {turn.status === "failed" && failureMessage ? (
              <p className="text-xs leading-5 text-rose-700">{failureMessage}</p>
            ) : null}
            {onRetryTurn && !running ? (
              <Button
                type="button"
                size="sm"
                variant="outline"
                disabled={busy || acting}
                onClick={() => onRetryTurn(turn)}
              >
                <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                {isZh ? "重试" : "Retry"}
              </Button>
            ) : null}
          </div>
        ) : null}
        {selectionKind && turn.status === "completed" && turn.response.trim() ? (
          <SelectionReplyActions
            kind={selectionKind}
            response={turn.response}
            pinned={selectionPinned}
            busy={running || acting}
            onReplace={(replacement) => onReplaceSelection?.(replacement) ?? false}
            onRetranslate={onRetranslateSelection}
          />
        ) : null}
        {pendingActions.map((action) => {
          const draft = noteEditDraft(action);
          return (
            <div key={action.id} className="space-y-2 rounded-md border border-slate-200 p-2">
              <p className="text-xs leading-5 text-slate-600">{action.plan.reason}</p>
              {draft ? <NoteEditDiff before={draft.before} after={draft.after} /> : null}
              {conflicts[action.id] ? (
                <p role="alert" className="text-xs text-rose-700">{conflicts[action.id]}</p>
              ) : null}
              <div className="flex gap-2">
                <Button
                  type="button"
                  size="sm"
                  variant="solid"
                  className="border-slate-900 bg-slate-900 hover:border-slate-800 hover:bg-slate-800"
                  disabled={running || acting}
                  onClick={() => onApplyAction(action)}
                >
                  {t(draft ? "aiAssistant.sidebar.proposalConfirm" : "aiAssistant.sidebar.proposalConfirmOther")}
                </Button>
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  disabled={running || acting}
                  onClick={() => onDismissAction(action)}
                >
                  {t(draft ? "aiAssistant.sidebar.proposalReject" : "aiAssistant.sidebar.proposalDismiss")}
                </Button>
              </div>
            </div>
          );
        })}
      </Message>
    </div>
  );
});

type LocalTurnRowProps = {
  turn: LocalTurn;
  selectionKind?: "explain" | "translate";
  selectionPinned: boolean;
  running: boolean;
  acting: boolean;
  onOpenLinkedNote: AiSidebarConversationListProps["onOpenLinkedNote"];
  onReplaceSelection?: AiSidebarConversationListProps["onReplaceSelection"];
  onRetranslateSelection: AiSidebarConversationListProps["onRetranslateSelection"];
};

const LocalTurnRow = memo(function LocalTurnRow({
  turn,
  selectionKind,
  selectionPinned,
  running,
  acting,
  onOpenLinkedNote,
  onReplaceSelection,
  onRetranslateSelection,
}: LocalTurnRowProps) {
  const { t } = useTranslation();
  return (
    <div className="space-y-2" onClick={(event) => onOpenLinkedNote(event, [])}>
      <Message from="user">
        <MessageContent className={SIDEBAR_USER_MESSAGE_CLASS_NAME}>
          {turn.message}
        </MessageContent>
        <AttachmentChips items={turn.attachments} />
      </Message>
      <Message from="assistant">
        {turn.reasoning.trim() || turn.tools.length ? (
          <AiSidebarLocalProcess
            reasoning={turn.reasoning}
            tools={turn.tools}
            running={turn.status === "running"}
            answering={turn.response.trim().length > 0 || turn.images.length > 0}
          />
        ) : turn.status === "running" ? (
          <p role="status" className="flex items-center gap-2 text-xs text-slate-500">
            <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            {t("aiAssistant.sidebar.working")}
          </p>
        ) : null}
        {turn.images.length ? (
          <div className="flex flex-col gap-2">
            {turn.images.map((image, imageIndex) => (
              <div key={image.id} className="space-y-1">
                <Image
                  alt={t("aiAssistant.sidebar.generatedImage")}
                  base64={image.base64}
                  className="max-h-96"
                  mediaType={image.mediaType}
                  uint8Array={EMPTY_IMAGE_BYTES}
                />
                <a
                  className="inline-flex items-center gap-1 rounded px-1 py-0.5 text-xs text-slate-600 hover:text-slate-950 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-slate-400"
                  download={`edgeever-image-${turn.id.slice(0, 8)}-${imageIndex + 1}.${image.mediaType === "image/jpeg" ? "jpg" : image.mediaType === "image/webp" ? "webp" : image.mediaType === "image/gif" ? "gif" : "png"}`}
                  href={`data:${image.mediaType};base64,${image.base64}`}
                >
                  <Download className="size-3.5" aria-hidden="true" />
                  {t("aiAssistant.sidebar.downloadImage")}
                </a>
              </div>
            ))}
          </div>
        ) : null}
        {turn.response ? (
          <AiSidebarMessage isAnimating={turn.status === "running"}>
            {turn.response}
          </AiSidebarMessage>
        ) : null}
        {selectionKind && turn.status === "completed" && turn.response.trim() ? (
          <SelectionReplyActions
            kind={selectionKind}
            response={turn.response}
            pinned={selectionPinned}
            busy={running || acting}
            onReplace={(replacement) => onReplaceSelection?.(replacement) ?? false}
            onRetranslate={onRetranslateSelection}
          />
        ) : null}
        {turn.status === "failed" || turn.status === "cancelled" ? (
          <p className="text-xs text-slate-500">{t(`companion.status.${turn.status}`)}</p>
        ) : null}
      </Message>
    </div>
  );
});

export const AiSidebarConversationList = memo(function AiSidebarConversationList({
  menuThreadId,
  loading,
  visibleCompanion,
  threadTurns,
  localThreadTurns,
  visibleTurnsLength,
  hasCurrentDraft,
  draftSlot,
  draftTurn,
  running,
  busy,
  acting,
  actions,
  conflicts,
  turnFailures,
  liveStatuses,
  selectionTurnKinds,
  selectionPinned,
  onOpenLinkedNote,
  onOpenCompanionNote,
  onResumeTurn,
  onRetryTurn,
  onApplyAction,
  onDismissAction,
  onReplaceSelection,
  onRetranslateSelection,
}: AiSidebarConversationListProps) {
  const { t } = useTranslation();
  const latestTurn = visibleCompanion ? threadTurns.at(-1) : localThreadTurns.at(-1);

  return (
    <Conversation key={menuThreadId} initial="instant" resize="instant" className="min-h-0 flex-1">
      <StickToBottomOnNewTurn
        latestTurnId={latestTurn?.id ?? null}
        latestTurnRunning={latestTurn?.status === "running"}
      />
      <ConversationContent className={SIDEBAR_THREAD_CLASS_NAME}>
        {loading && visibleCompanion ? (
          <p role="status" className="text-sm text-slate-500">{t("common.loading")}</p>
        ) : null}
        {!loading && !visibleTurnsLength && !hasCurrentDraft ? (
          <ConversationEmptyState
            icon={<Sparkles className="h-6 w-6" />}
            title={t("aiAssistant.sidebar.emptyTitle")}
          />
        ) : null}
        {visibleCompanion
          ? threadTurns.map((turn, index) => (
            <Fragment key={turn.id}>
              {index === draftSlot ? draftTurn : null}
              <CompanionTurnRow
                turn={turn}
                actions={actions}
                conflicts={conflicts}
                failureMessage={turnFailures[turn.id]}
                liveStatus={liveStatuses?.[turn.id]}
                selectionKind={selectionTurnKinds[turn.id]}
                selectionPinned={selectionPinned}
                running={running}
                busy={busy}
                acting={acting}
                onOpenLinkedNote={onOpenLinkedNote}
                onOpenCompanionNote={onOpenCompanionNote}
                onResumeTurn={onResumeTurn}
                onRetryTurn={onRetryTurn}
                onApplyAction={onApplyAction}
                onDismissAction={onDismissAction}
                onReplaceSelection={onReplaceSelection}
                onRetranslateSelection={onRetranslateSelection}
              />
            </Fragment>
          ))
          : localThreadTurns.map((turn, index) => (
            <Fragment key={turn.id}>
              {index === draftSlot ? draftTurn : null}
              <LocalTurnRow
                turn={turn}
                selectionKind={selectionTurnKinds[turn.id]}
                selectionPinned={selectionPinned}
                running={running}
                acting={acting}
                onOpenLinkedNote={onOpenLinkedNote}
                onReplaceSelection={onReplaceSelection}
                onRetranslateSelection={onRetranslateSelection}
              />
            </Fragment>
          ))}
        {draftSlot >= 0 && draftSlot === visibleTurnsLength ? draftTurn : null}
      </ConversationContent>
      <ConversationScrollButton />
    </Conversation>
  );
});
