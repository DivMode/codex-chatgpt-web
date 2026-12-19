import { namespacedToolName, type CodexContentPart, type CodexTool } from "../../types";
import { parseDataUrl } from "../image";
import { ChatGptWebAdapterError } from "./adapter-error";
import { resolveChatGptWebModelMode } from "./model";
import { compileChatGptWebPrompt, type ChatGptWebPromptImage } from "./prompt";
import { chatGptAccountRateGate, type ChatGptAccountRateGate } from "./rate-limit-gate";
import { ChatGptTextFeed, ChatGptTraceFeed } from "./turn-execution";
import type {
  ChatGptTransport,
  ChatGptTransportRuntime,
  ChatGptTransportStart,
  ChatGptTransportToolRequest,
  ChatGptTransportToolResult,
} from "./transport";
import type { CodexProviderConfig } from "../../types";

interface DirectTransportDependencies {
  fetch?: (input: string | URL | Request, init?: RequestInit) => Promise<Response>;
  rateGate?: Pick<ChatGptAccountRateGate, "run">;
}

interface OpenAiToolCall {
  id: string;
  type: "function";
  function: { name: string; arguments: string };
}

interface PendingToolCall {
  request: ChatGptTransportToolRequest;
  wire: OpenAiToolCall;
  resolve: (result: ChatGptTransportToolResult) => void;
  reject: (error: Error) => void;
  promise: Promise<ChatGptTransportToolResult>;
}

interface DirectRound {
  answer: string;
  toolCalls: OpenAiToolCall[];
}

class DirectProtocolError extends ChatGptWebAdapterError {
  readonly directFallbackEligible = true;

  constructor(message: string, status = 502, code = "direct_protocol_incompatible") {
    super(message, { status, errorType: "server_error", code, retryable: false });
    this.name = "DirectProtocolError";
  }
}

function directHttpError(status: number, body: string): ChatGptWebAdapterError & { directFallbackEligible?: boolean } {
  const eligible = status === 401 || status === 403;
  const error = new ChatGptWebAdapterError(
    `Direct ChatGPT bridge returned HTTP ${status}${body.trim() ? `: ${body.trim().slice(0, 300)}` : ""}`,
    {
      status,
      errorType: status === 429 ? "rate_limit_error" : status >= 500 ? "server_error" : "invalid_request_error",
      code: status === 429 ? "rate_limit_exceeded" : "direct_bridge_http_error",
      retryable: status === 429 || status >= 500,
    },
  ) as ChatGptWebAdapterError & { directFallbackEligible?: boolean };
  if (eligible) error.directFallbackEligible = true;
  return error;
}

function localhostBaseUrl(provider: CodexProviderConfig): string {
  const raw = provider.chatgptWeb?.directBaseUrl?.trim();
  if (!raw) throw new DirectProtocolError("Direct ChatGPT transport requires chatgptWeb.directBaseUrl pointing at a localhost OpenAI-compatible bridge");
  const url = new URL(raw);
  if (url.protocol !== "http:" && url.protocol !== "https:") {
    throw new DirectProtocolError("Direct ChatGPT bridge URL must use HTTP or HTTPS");
  }
  if (!["127.0.0.1", "localhost", "::1", "[::1]"].includes(url.hostname)) {
    throw new DirectProtocolError("Direct ChatGPT transport currently allows only localhost bridge URLs");
  }
  return raw.replace(/\/$/, "");
}

function strictParameters(tool: CodexTool): Record<string, unknown> {
  if (tool.freeform) {
    return {
      type: "object",
      properties: { input: { type: "string" } },
      required: ["input"],
      additionalProperties: false,
    };
  }
  const parameters = { ...tool.parameters };
  if (parameters.type === undefined) parameters.type = "object";
  if (parameters.type === "object" && parameters.additionalProperties === undefined) parameters.additionalProperties = false;
  return parameters;
}

function compileTools(tools: readonly CodexTool[]): unknown[] {
  return tools.map(tool => ({
    type: "function",
    function: {
      name: namespacedToolName(tool.namespace, tool.name),
      description: tool.description,
      parameters: strictParameters(tool),
      strict: true,
    },
  }));
}

function schemaMatches(value: unknown, schema: unknown): boolean {
  if (!schema || typeof schema !== "object" || Array.isArray(schema)) return true;
  const rule = schema as Record<string, unknown>;
  if (Array.isArray(rule.enum) && !rule.enum.some(candidate => Object.is(candidate, value))) return false;
  if ("const" in rule && !Object.is(rule.const, value)) return false;
  if (Array.isArray(rule.allOf) && !rule.allOf.every(inner => schemaMatches(value, inner))) return false;
  if (Array.isArray(rule.anyOf) && !rule.anyOf.some(inner => schemaMatches(value, inner))) return false;
  if (Array.isArray(rule.oneOf) && rule.oneOf.filter(inner => schemaMatches(value, inner)).length !== 1) return false;

  const types = Array.isArray(rule.type) ? rule.type : rule.type === undefined ? [] : [rule.type];
  if (types.length > 0) {
    const matchesType = types.some(type => {
      if (type === "null") return value === null;
      if (type === "array") return Array.isArray(value);
      if (type === "object") return value !== null && typeof value === "object" && !Array.isArray(value);
      if (type === "integer") return Number.isInteger(value);
      if (type === "number") return typeof value === "number" && Number.isFinite(value);
      return typeof value === type;
    });
    if (!matchesType) return false;
  }

  if (typeof value === "string") {
    if (typeof rule.minLength === "number" && value.length < rule.minLength) return false;
    if (typeof rule.maxLength === "number" && value.length > rule.maxLength) return false;
    if (typeof rule.pattern === "string" && !new RegExp(rule.pattern).test(value)) return false;
  }
  if (typeof value === "number") {
    if (typeof rule.minimum === "number" && value < rule.minimum) return false;
    if (typeof rule.maximum === "number" && value > rule.maximum) return false;
  }
  if (Array.isArray(value)) {
    if (typeof rule.minItems === "number" && value.length < rule.minItems) return false;
    if (typeof rule.maxItems === "number" && value.length > rule.maxItems) return false;
    if (rule.items !== undefined && !value.every(item => schemaMatches(item, rule.items))) return false;
  }
  if (value !== null && typeof value === "object" && !Array.isArray(value)) {
    const objectValue = value as Record<string, unknown>;
    const properties = rule.properties && typeof rule.properties === "object" && !Array.isArray(rule.properties)
      ? rule.properties as Record<string, unknown>
      : {};
    const required = Array.isArray(rule.required) ? rule.required.filter(item => typeof item === "string") as string[] : [];
    if (required.some(name => !(name in objectValue))) return false;
    for (const [name, child] of Object.entries(objectValue)) {
      if (name in properties) {
        if (!schemaMatches(child, properties[name])) return false;
      } else if (rule.additionalProperties === false) {
        return false;
      } else if (rule.additionalProperties && typeof rule.additionalProperties === "object") {
        if (!schemaMatches(child, rule.additionalProperties)) return false;
      }
    }
  }
  return true;
}

function parseToolRequest(call: OpenAiToolCall, tools: readonly CodexTool[]): ChatGptTransportToolRequest {
  const tool = tools.find(candidate => namespacedToolName(candidate.namespace, candidate.name) === call.function.name);
  if (!tool) throw new DirectProtocolError(`Direct ChatGPT bridge requested an unadvertised tool: ${call.function.name}`, 400, "invalid_tool_name");
  let parsed: unknown;
  try {
    parsed = JSON.parse(call.function.arguments || "{}");
  } catch {
    throw new DirectProtocolError(`Direct ChatGPT tool ${call.function.name} returned invalid JSON arguments`, 400, "invalid_tool_arguments");
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed) || !schemaMatches(parsed, strictParameters(tool))) {
    throw new DirectProtocolError(`Direct ChatGPT tool ${call.function.name} arguments do not match the advertised Codex schema`, 400, "invalid_tool_arguments");
  }
  const args = parsed as Record<string, unknown>;
  if (tool.freeform) {
    if (typeof args.input !== "string") {
      throw new DirectProtocolError(`Direct ChatGPT freeform tool ${call.function.name} requires a string input`, 400, "invalid_tool_arguments");
    }
    return { callId: call.id, wireName: call.function.name, freeform: true, input: args.input };
  }
  return { callId: call.id, wireName: call.function.name, freeform: false, arguments: args };
}

function promptContent(text: string, images: ChatGptWebPromptImage[]): unknown {
  if (images.length === 0) return text;
  const content: unknown[] = [{ type: "text", text }];
  for (const image of images) {
    const parsed = parseDataUrl(image.imageUrl);
    if (!parsed && !/^https:\/\//i.test(image.imageUrl)) {
      throw new DirectProtocolError(`Direct ChatGPT transport cannot send image ${image.ref}: only data: and https: image URLs are supported`, 415, "direct_image_unsupported");
    }
    content.push({ type: "text", text: `[${image.ref}]` });
    content.push({ type: "image_url", image_url: { url: image.imageUrl, ...(image.detail ? { detail: image.detail } : {}) } });
  }
  return content;
}

function resultText(result: ChatGptTransportToolResult): string {
  if (typeof result.structuredContent === "object" && result.structuredContent !== null) {
    return JSON.stringify({ content: result.content, structuredContent: result.structuredContent, isError: result.isError === true });
  }
  if (result.content.length === 1) {
    const only = result.content[0];
    if (only && typeof only === "object" && "type" in only && "text" in only
      && (only as { type?: unknown }).type === "text" && typeof (only as { text?: unknown }).text === "string") {
      return (only as { text: string }).text;
    }
  }
  return JSON.stringify({ content: result.content, isError: result.isError === true });
}

function abortError(): DOMException {
  return new DOMException("Direct ChatGPT transport aborted", "AbortError");
}

async function readSse(response: Response, onEvent: (payload: unknown) => void): Promise<void> {
  if (!response.body) throw new DirectProtocolError("Direct ChatGPT bridge returned an empty streaming body");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value ?? new Uint8Array(), { stream: !done });
    let boundary: number;
    while ((boundary = buffer.indexOf("\n\n")) >= 0) {
      const frame = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      for (const line of frame.split(/\r?\n/)) {
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (!data || data === "[DONE]") continue;
        try {
          onEvent(JSON.parse(data));
        } catch {
          throw new DirectProtocolError("Direct ChatGPT bridge returned malformed SSE JSON");
        }
      }
    }
    if (done) break;
  }
}

export class DirectTransport implements ChatGptTransport {
  readonly kind = "direct" as const;
  private readonly fetchImpl: (input: string | URL | Request, init?: RequestInit) => Promise<Response>;
  private readonly rateGate: Pick<ChatGptAccountRateGate, "run">;
  private readonly baseUrl: string;

  constructor(private readonly provider: CodexProviderConfig, dependencies: DirectTransportDependencies = {}) {
    this.fetchImpl = dependencies.fetch ?? fetch;
    this.rateGate = dependencies.rateGate ?? chatGptAccountRateGate;
    this.baseUrl = localhostBaseUrl(provider);
  }

  start(args: ChatGptTransportStart): ChatGptTransportRuntime {
    const abort = new AbortController();
    const feeds = args.feeds ?? { trace: new ChatGptTraceFeed(), text: new ChatGptTextFeed() };
    let observable = false;
    const markObservable = () => {
      observable = true;
      feeds.onObservableOutput?.();
    };
    const tools = args.parsed._compactionRequest ? [] : args.parsed.context.tools ?? [];
    const capabilities = { ...args.capabilities, localToolsEnabled: tools.length > 0 };
    resolveChatGptWebModelMode(args.parsed.modelId, args.parsed.options.reasoning, capabilities);
    const compiled = compileChatGptWebPrompt(args.promptRequest, capabilities, undefined, {
      captureLunaCheckpoint: args.captureLunaCheckpoint === true,
      directTools: tools.length > 0,
    });
    const messages: Array<Record<string, unknown>> = [
      { role: "user", content: promptContent(compiled.text, compiled.images) },
    ];
    const pending = new Map<string, PendingToolCall>();
    const batches: ChatGptTransportToolRequest[][] = [];
    const batchWaiters: Array<{ resolve: (batch: ChatGptTransportToolRequest[]) => void; reject: (error: Error) => void }> = [];

    const enqueueBatch = (batch: ChatGptTransportToolRequest[]) => {
      const waiter = batchWaiters.shift();
      if (waiter) waiter.resolve(batch);
      else batches.push(batch);
    };

    const completion = (async () => {
      for (;;) {
        if (abort.signal.aborted) throw abortError();
        const round = await this.rateGate.run(
          () => this.runRound(args, messages, tools, feeds, markObservable, abort.signal),
          abort.signal,
        );
        if (round.toolCalls.length === 0) return round.answer;

        const requests: ChatGptTransportToolRequest[] = [];
        for (const call of round.toolCalls) {
          const request = parseToolRequest(call, tools);
          if (pending.has(request.callId)) throw new DirectProtocolError(`Direct ChatGPT bridge reused tool call id ${request.callId}`);
          let resolveResult!: (result: ChatGptTransportToolResult) => void;
          let rejectResult!: (error: Error) => void;
          const promise = new Promise<ChatGptTransportToolResult>((resolve, reject) => {
            resolveResult = resolve;
            rejectResult = reject;
          });
          pending.set(request.callId, { request, wire: call, resolve: resolveResult, reject: rejectResult, promise });
          requests.push(request);
        }
        markObservable();
        enqueueBatch(requests);
        const calls = round.toolCalls;
        messages.push({ role: "assistant", content: round.answer || null, tool_calls: calls });
        const results = await Promise.all(calls.map(call => pending.get(call.id)!.promise));
        for (let index = 0; index < calls.length; index += 1) {
          const call = calls[index]!;
          const result = results[index]!;
          messages.push({ role: "tool", tool_call_id: call.id, content: resultText(result) });
          pending.delete(call.id);
        }
      }
    })();

    void completion.catch(error => {
      const normalized = error instanceof Error ? error : new Error(String(error));
      while (batchWaiters.length > 0) batchWaiters.shift()!.reject(normalized);
      for (const call of pending.values()) call.reject(normalized);
      pending.clear();
    });

    return {
      kind: this.kind,
      mode: tools.length > 0 ? "tools" : "read-only",
      completion,
      trace: feeds.trace,
      text: feeds.text,
      hasObservableOutput: () => observable,
      cancel: () => abort.abort(),
      nextToolBatch: signal => {
        const batch = batches.shift();
        if (batch) return Promise.resolve(batch);
        if (signal?.aborted) return Promise.reject(new DOMException("tool wait aborted", "AbortError"));
        return new Promise<ChatGptTransportToolRequest[]>((resolve, reject) => {
          const waiter = { resolve, reject: (error: Error) => reject(error) };
          batchWaiters.push(waiter);
          if (signal) {
            signal.addEventListener("abort", () => {
              const index = batchWaiters.indexOf(waiter);
              if (index >= 0) batchWaiters.splice(index, 1);
              reject(new DOMException("tool wait aborted", "AbortError"));
            }, { once: true });
          }
        });
      },
      completeTool: async (callId, result) => {
        const call = pending.get(callId);
        if (!call) throw new Error(`Direct ChatGPT tool result does not match an outstanding call: ${callId}`);
        call.resolve(result);
      },
      updateEnvironment: async () => {},
    };
  }

  private async runRound(
    args: ChatGptTransportStart,
    messages: Array<Record<string, unknown>>,
    tools: readonly CodexTool[],
    feeds: { trace: ChatGptTraceFeed; text: ChatGptTextFeed },
    markObservable: () => void,
    signal: AbortSignal,
  ): Promise<DirectRound> {
    const response = await this.fetchImpl(`${this.baseUrl}/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      signal,
      body: JSON.stringify({
        model: args.parsed.modelId,
        stream: true,
        messages,
        ...(tools.length > 0 ? {
          tools: compileTools(tools),
          tool_choice: "auto",
          parallel_tool_calls: args.parsed.options.parallelToolCalls !== false,
        } : {}),
      }),
    });
    if (!response.ok) throw directHttpError(response.status, await response.text());
    const contentType = response.headers.get("content-type") ?? "";
    if (!contentType.toLowerCase().includes("text/event-stream")) {
      throw new DirectProtocolError(`Direct ChatGPT bridge returned unsupported content type ${JSON.stringify(contentType)}`);
    }

    let answer = "";
    let seenReasoning = false;
    let seenCommentary = false;
    const streamed = new Map<number, { id?: string; name: string; arguments: string }>();
    await readSse(response, payload => {
      if (!payload || typeof payload !== "object" || Array.isArray(payload)) return;
      const choices = (payload as { choices?: unknown }).choices;
      if (!Array.isArray(choices)) return;
      for (const choice of choices) {
        if (!choice || typeof choice !== "object" || Array.isArray(choice)) continue;
        const delta = (choice as { delta?: unknown }).delta;
        if (!delta || typeof delta !== "object" || Array.isArray(delta)) continue;
        const record = delta as Record<string, unknown>;
        const reasoning = typeof record.reasoning_content === "string"
          ? record.reasoning_content
          : typeof record.reasoning === "string" ? record.reasoning : undefined;
        if (reasoning) {
          markObservable();
          feeds.trace.push({ kind: "reasoning", text: reasoning, ...(seenReasoning ? { continuation: true } : {}) });
          seenReasoning = true;
        }
        if (typeof record.commentary === "string" && record.commentary) {
          markObservable();
          feeds.trace.push({ kind: "commentary", text: record.commentary, ...(seenCommentary ? { continuation: true } : {}) });
          seenCommentary = true;
        }
        if (typeof record.content === "string" && record.content) {
          markObservable();
          answer += record.content;
          feeds.text.push(record.content);
        }
        if (Array.isArray(record.tool_calls)) {
          for (const toolDelta of record.tool_calls) {
            if (!toolDelta || typeof toolDelta !== "object" || Array.isArray(toolDelta)) continue;
            const item = toolDelta as Record<string, unknown>;
            const index = typeof item.index === "number" ? item.index : 0;
            const current = streamed.get(index) ?? { name: "", arguments: "" };
            if (typeof item.id === "string") current.id = (current.id ?? "") + item.id;
            const fn = item.function;
            if (fn && typeof fn === "object" && !Array.isArray(fn)) {
              const functionDelta = fn as Record<string, unknown>;
              if (typeof functionDelta.name === "string") current.name += functionDelta.name;
              if (typeof functionDelta.arguments === "string") current.arguments += functionDelta.arguments;
            }
            streamed.set(index, current);
          }
        }
      }
    });
    const toolCalls = [...streamed.entries()].sort(([a], [b]) => a - b).map(([_index, call]) => {
      if (!call.id || !call.name) throw new DirectProtocolError("Direct ChatGPT bridge returned an incomplete tool call");
      return { id: call.id, type: "function" as const, function: { name: call.name, arguments: call.arguments } };
    });
    if (toolCalls.length === 0 && answer.length === 0) {
      throw new DirectProtocolError("Direct ChatGPT bridge completed without text or tool calls");
    }
    return { answer, toolCalls };
  }
}
