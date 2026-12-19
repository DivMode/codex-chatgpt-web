import type { CodexParsedRequest, CodexProviderConfig } from "../../types";
import { ChatGptBrowserWorker } from "./browser-worker";
import type { ChatGptTurnEnvironment } from "./environment";
import type { ChatGptWebCapabilities } from "./model";
import { resolveChatGptWebModelMode } from "./model";
import { compileChatGptWebPrompt } from "./prompt";
import type { CapturedChatGptLunaCheckpoint } from "./rolling-checkpoint";
import { TurnBroker } from "./turn-broker";
import { ChatGptTextFeed, ChatGptTraceFeed } from "./turn-execution";
import { defaultBrokerEndpoint, resolveBrokerEndpoint } from "../../config";
import { DirectTransport } from "./direct-transport";

export type ChatGptTransportKind = "browser" | "direct" | "auto";

export interface ChatGptTransportToolRequest {
  callId: string;
  wireName: string;
  freeform: boolean;
  arguments?: Record<string, unknown>;
  input?: string;
}

export interface ChatGptTransportToolResult {
  content: unknown[];
  structuredContent?: unknown;
  isError?: boolean;
  _meta?: unknown;
}

export interface ChatGptTransportFeeds {
  trace: ChatGptTraceFeed;
  text: ChatGptTextFeed;
  onObservableOutput?: () => void;
}

export interface ChatGptTransportStart {
  /** Current Codex request, including tool results replayed on continuation rounds. */
  parsed: CodexParsedRequest;
  /** Initial request snapshot used to compile the upstream prompt. */
  promptRequest: CodexParsedRequest;
  traceId: string;
  capabilities: ChatGptWebCapabilities;
  environment?: ChatGptTurnEnvironment;
  captureLunaCheckpoint?: boolean;
  onLunaCheckpoint?: (captured: CapturedChatGptLunaCheckpoint) => void;
  feeds?: ChatGptTransportFeeds;
}

export interface ChatGptTransportRuntime {
  readonly kind: ChatGptTransportKind;
  readonly mode: "tools" | "read-only";
  readonly completion: Promise<string>;
  readonly trace: ChatGptTraceFeed;
  readonly text: ChatGptTextFeed;
  readonly hasObservableOutput: () => boolean;
  cancel(): void;
  nextToolBatch(signal?: AbortSignal): Promise<ChatGptTransportToolRequest[]>;
  completeTool(callId: string, result: ChatGptTransportToolResult): Promise<void>;
  updateEnvironment(environment: ChatGptTurnEnvironment): Promise<void>;
}

export interface ChatGptTransport {
  readonly kind: ChatGptTransportKind;
  start(args: ChatGptTransportStart): ChatGptTransportRuntime;
}

function brokerSocketPath(provider: CodexProviderConfig): string {
  const configured = provider.chatgptWeb?.brokerSocketPath?.trim();
  return resolveBrokerEndpoint(configured || defaultBrokerEndpoint());
}

function deferred<T>(): { promise: Promise<T>; resolve: (value: T) => void; reject: (error: Error) => void } {
  let resolvePromise!: (value: T) => void;
  let rejectPromise!: (error: Error) => void;
  const promise = new Promise<T>((resolveDeferred, rejectDeferred) => {
    resolvePromise = resolveDeferred;
    rejectPromise = rejectDeferred;
  });
  return { promise, resolve: resolvePromise, reject: rejectPromise };
}

function pendingUntilAbort(signal?: AbortSignal): Promise<never> {
  if (signal?.aborted) return Promise.reject(new DOMException("tool wait aborted", "AbortError"));
  return new Promise<never>((_resolve, reject) => {
    if (!signal) return;
    const onAbort = () => reject(new DOMException("tool wait aborted", "AbortError"));
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

function browserCapabilities(provider: CodexProviderConfig, incoming: ChatGptWebCapabilities): ChatGptWebCapabilities {
  return {
    ...incoming,
    localToolsEnabled: provider.chatgptWeb?.localToolsEnabled === true,
  };
}

export class BrowserTransport implements ChatGptTransport {
  readonly kind = "browser" as const;
  private readonly worker: ChatGptBrowserWorker;
  private readonly broker: TurnBroker;
  private readonly timeoutMs: number | undefined;

  constructor(private readonly provider: CodexProviderConfig) {
    this.worker = ChatGptBrowserWorker.forProvider(provider);
    this.broker = TurnBroker.forSocket(brokerSocketPath(provider));
    this.timeoutMs = provider.chatgptWeb?.turnTimeoutMs;
  }

  start(args: ChatGptTransportStart): ChatGptTransportRuntime {
    const capabilities = browserCapabilities(this.provider, args.capabilities);
    const mode = resolveChatGptWebModelMode(args.parsed.modelId, args.parsed.options.reasoning, capabilities);
    const abort = new AbortController();
    const feeds = args.feeds ?? { trace: new ChatGptTraceFeed(), text: new ChatGptTextFeed() };
    let observable = false;
    const markObservable = () => {
      observable = true;
      feeds.onObservableOutput?.();
    };
    const onReasoningSummary = (text: string, continuation?: boolean) => {
      markObservable();
      feeds.trace.push({ kind: "reasoning", text, ...(continuation ? { continuation: true } : {}) });
    };
    const onCommentary = (text: string, continuation?: boolean) => {
      markObservable();
      feeds.trace.push({ kind: "commentary", text, ...(continuation ? { continuation: true } : {}) });
    };
    const onTextDelta = (text: string) => {
      markObservable();
      feeds.text.push(text);
    };

    if (!mode.localTools) {
      const completion = this.worker.run({
        traceId: args.traceId,
        modelId: args.parsed.modelId,
        reasoning: args.parsed.options.reasoning,
        capabilities,
        prepare: async () => ({
          ...compileChatGptWebPrompt(args.promptRequest, capabilities, undefined, {
            captureLunaCheckpoint: args.captureLunaCheckpoint === true,
          }),
          release: () => {},
        }),
        abortSignal: abort.signal,
        onReasoningSummary,
        onCommentary,
        onTextDelta,
        ...(args.captureLunaCheckpoint ? {
          captureLunaCheckpoint: true,
          ...(args.onLunaCheckpoint ? { onLunaCheckpoint: args.onLunaCheckpoint } : {}),
        } : {}),
      });
      return {
        kind: this.kind,
        mode: "read-only",
        completion,
        trace: feeds.trace,
        text: feeds.text,
        hasObservableOutput: () => observable,
        cancel: () => abort.abort(),
        nextToolBatch: pendingUntilAbort,
        completeTool: async () => {
          throw new Error("Read-only ChatGPT browser transport cannot complete local tool calls");
        },
        updateEnvironment: async () => {},
      };
    }

    if (!args.environment) throw new Error("Tool-capable ChatGPT browser transport requires a trusted Codex environment");
    const token = deferred<string>();
    let tokenSettled = false;
    let activeToken: string | undefined;
    const completion = this.worker.run({
      traceId: args.traceId,
      modelId: args.parsed.modelId,
      reasoning: args.parsed.options.reasoning,
      capabilities,
      prepare: async () => {
        const turnToken = await this.broker.register(
          args.environment!,
          this.timeoutMs === undefined ? undefined : this.timeoutMs + 60_000,
          args.traceId,
        );
        activeToken = turnToken;
        tokenSettled = true;
        token.resolve(turnToken);
        try {
          return {
            ...compileChatGptWebPrompt(args.promptRequest, capabilities, turnToken, {
              captureLunaCheckpoint: args.captureLunaCheckpoint === true,
            }),
            release: () => {},
          };
        } catch (error) {
          this.broker.revoke(turnToken);
          throw error;
        }
      },
      abortSignal: abort.signal,
      onReasoningSummary,
      onCommentary,
      onTextDelta,
      ...(args.captureLunaCheckpoint ? {
        captureLunaCheckpoint: true,
        ...(args.onLunaCheckpoint ? { onLunaCheckpoint: args.onLunaCheckpoint } : {}),
      } : {}),
    });
    void completion.catch(error => {
      if (!tokenSettled) {
        tokenSettled = true;
        token.reject(error instanceof Error ? error : new Error(String(error)));
      }
    });

    const getToken = () => token.promise;
    return {
      kind: this.kind,
      mode: "tools",
      completion,
      trace: feeds.trace,
      text: feeds.text,
      hasObservableOutput: () => observable,
      cancel: () => {
        abort.abort();
        if (activeToken) this.broker.revoke(activeToken);
      },
      nextToolBatch: async signal => {
        const turnToken = await getToken();
        const batch = await this.broker.nextToolBatch(turnToken, signal);
        if (batch.length > 0) markObservable();
        return batch;
      },
      completeTool: async (callId, result) => {
        this.broker.completeTool(await getToken(), callId, result);
      },
      updateEnvironment: async environment => {
        this.broker.updateEnvironment(await getToken(), environment);
      },
    };
  }
}

export function directFallbackEligible(error: unknown): boolean {
  return Boolean(
    error
    && typeof error === "object"
    && "directFallbackEligible" in error
    && (error as { directFallbackEligible?: unknown }).directFallbackEligible === true
  );
}

export class AutoTransport implements ChatGptTransport {
  readonly kind = "auto" as const;

  constructor(
    private readonly direct: ChatGptTransport,
    private readonly browser: ChatGptTransport,
  ) {}

  start(args: ChatGptTransportStart): ChatGptTransportRuntime {
    const trace = new ChatGptTraceFeed();
    const text = new ChatGptTextFeed();
    let directObservable = false;
    let cancelled = false;
    let browserRuntime: ChatGptTransportRuntime | undefined;
    let fallbackPromise: Promise<ChatGptTransportRuntime> | undefined;
    const sharedFeeds: ChatGptTransportFeeds = {
      trace,
      text,
      onObservableOutput: () => { directObservable = true; },
    };
    const directRuntime = this.direct.start({ ...args, feeds: sharedFeeds });

    const fallback = async (error: unknown): Promise<ChatGptTransportRuntime | undefined> => {
      if (!directFallbackEligible(error) || directObservable) return undefined;
      fallbackPromise ??= Promise.resolve().then(() => {
        if (cancelled) throw new DOMException("ChatGPT transport aborted", "AbortError");
        directRuntime.cancel();
        browserRuntime = this.browser.start({ ...args, feeds: { trace, text } });
        return browserRuntime;
      });
      return fallbackPromise;
    };

    const completion = (async () => {
      try {
        return await directRuntime.completion;
      } catch (error) {
        const replacement = await fallback(error);
        if (!replacement) throw error;
        return replacement.completion;
      }
    })();

    const active = () => browserRuntime ?? directRuntime;
    return {
      kind: this.kind,
      mode: directRuntime.mode,
      completion,
      trace,
      text,
      hasObservableOutput: () => directObservable || Boolean(browserRuntime?.hasObservableOutput()),
      cancel: () => {
        cancelled = true;
        directRuntime.cancel();
        browserRuntime?.cancel();
      },
      nextToolBatch: async signal => {
        try {
          return await active().nextToolBatch(signal);
        } catch (error) {
          if (active() !== directRuntime) throw error;
          const replacement = await fallback(error);
          if (!replacement) throw error;
          return replacement.nextToolBatch(signal);
        }
      },
      completeTool: async (callId, result) => active().completeTool(callId, result),
      updateEnvironment: async environment => active().updateEnvironment(environment),
    };
  }
}

export function createChatGptTransport(provider: CodexProviderConfig): ChatGptTransport {
  const kind = provider.chatgptWeb?.transport ?? "browser";
  if (kind === "browser") return new BrowserTransport(provider);
  if (kind === "direct") return new DirectTransport(provider);
  return new AutoTransport(new DirectTransport(provider), new BrowserTransport(provider));
}
