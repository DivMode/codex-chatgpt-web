import { afterEach, describe, expect, test } from "bun:test";
import { DirectTransport } from "../src/adapters/chatgpt-web/direct-transport";
import { AutoTransport, type ChatGptTransport, type ChatGptTransportRuntime } from "../src/adapters/chatgpt-web/transport";
import { ChatGptAccountRateGate } from "../src/adapters/chatgpt-web/rate-limit-gate";
import { CHATGPT_WEB_MODEL_ID } from "../src/adapters/chatgpt-web/model";
import type { CodexParsedRequest, CodexProviderConfig, CodexTool } from "../src/types";

const tools: CodexTool[] = [
  {
    name: "exec_command",
    description: "Run a command",
    parameters: {
      type: "object",
      properties: { cmd: { type: "string" } },
      required: ["cmd"],
      additionalProperties: false,
    },
  },
  {
    name: "apply_patch",
    description: "Apply a patch",
    parameters: {},
    freeform: true,
  },
];

function request(): CodexParsedRequest {
  return {
    modelId: CHATGPT_WEB_MODEL_ID,
    stream: true,
    context: {
      tools,
      systemPrompt: ["Be concise."],
      messages: [{ role: "user", content: "Inspect the project", timestamp: 1 }],
    },
    options: { reasoning: "high", parallelToolCalls: true },
  };
}

function provider(baseUrl: string): CodexProviderConfig {
  return {
    adapter: "chatgpt-web",
    baseUrl: "https://chatgpt.com",
    chatgptWeb: {
      transport: "direct",
      directBaseUrl: baseUrl,
      localToolsEnabled: false,
      solAvailable: true,
      proAvailable: true,
    },
  };
}

function sse(...chunks: unknown[]): Response {
  return new Response(
    `${chunks.map(chunk => `data: ${JSON.stringify(chunk)}\n\n`).join("")}data: [DONE]\n\n`,
    { headers: { "content-type": "text/event-stream" } },
  );
}

function start(transport: ChatGptTransport, parsed = request()): ChatGptTransportRuntime {
  return transport.start({
    parsed,
    promptRequest: parsed,
    traceId: "direct-test",
    capabilities: { localToolsEnabled: true, solAvailable: true, proAvailable: true },
  });
}

function direct(baseUrl: string, fetchImpl?: (input: string | URL | Request, init?: RequestInit) => Promise<Response>): DirectTransport {
  return new DirectTransport(provider(baseUrl), {
    ...(fetchImpl ? { fetch: fetchImpl } : {}),
    rateGate: new ChatGptAccountRateGate({ minIntervalMs: 0, jitterRatio: 0 }),
  });
}

const servers: Array<ReturnType<typeof Bun.serve>> = [];
afterEach(() => {
  for (const server of servers.splice(0)) server.stop(true);
});

function serve(handler: (request: Request) => Response | Promise<Response>): string {
  const server = Bun.serve({ hostname: "127.0.0.1", port: 0, fetch: handler });
  servers.push(server);
  return `http://127.0.0.1:${server.port}/v1`;
}

describe("DirectTransport", () => {
  test("streams a direct final answer through the transport feeds", async () => {
    let body: Record<string, unknown> | undefined;
    const baseUrl = serve(async req => {
      body = await req.json() as Record<string, unknown>;
      return sse(
        { choices: [{ delta: { reasoning_content: "Checked inputs. " } }] },
        { choices: [{ delta: { commentary: "Working. " } }] },
        { choices: [{ delta: { content: "Done" }, finish_reason: "stop" }] },
      );
    });
    const runtime = start(direct(baseUrl));

    await expect(runtime.completion).resolves.toBe("Done");
    expect(runtime.trace.drain()).toEqual([
      { kind: "reasoning", text: "Checked inputs." },
      { kind: "commentary", text: "Working." },
    ]);
    expect(runtime.text.drain()).toEqual(["Done"]);
    expect(body).toMatchObject({ model: CHATGPT_WEB_MODEL_ID, stream: true, parallel_tool_calls: true });
    expect((body?.tools as unknown[])).toHaveLength(2);
    expect(JSON.stringify(body)).not.toContain("turn_token");
  });

  test("delivers one validated native tool call and resumes with its Codex result", async () => {
    const bodies: Record<string, unknown>[] = [];
    const baseUrl = serve(async req => {
      bodies.push(await req.json() as Record<string, unknown>);
      if (bodies.length === 1) {
        return sse({
          choices: [{
            delta: {
              tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: "exec_command", arguments: "{\"cmd\":\"pwd\"}" } }],
            },
            finish_reason: "tool_calls",
          }],
        });
      }
      return sse({ choices: [{ delta: { content: "Finished" }, finish_reason: "stop" }] });
    });
    const runtime = start(direct(baseUrl));

    await expect(runtime.nextToolBatch()).resolves.toEqual([
      { callId: "call_1", wireName: "exec_command", freeform: false, arguments: { cmd: "pwd" } },
    ]);
    runtime.completeTool("call_1", { content: [{ type: "text", text: "/tmp/project" }] });
    await expect(runtime.completion).resolves.toBe("Finished");

    const secondMessages = bodies[1]!.messages as Array<Record<string, unknown>>;
    expect(secondMessages.at(-2)).toMatchObject({ role: "assistant" });
    expect(secondMessages.at(-1)).toEqual({ role: "tool", tool_call_id: "call_1", content: "/tmp/project" });
  });

  test("continues across multiple tool rounds including freeform tools", async () => {
    let round = 0;
    const baseUrl = serve(async () => {
      round += 1;
      if (round === 1) {
        return sse({ choices: [{ delta: { tool_calls: [{ index: 0, id: "call_1", function: { name: "exec_command", arguments: "{\"cmd\":\"pwd\"}" } }] }, finish_reason: "tool_calls" }] });
      }
      if (round === 2) {
        return sse({ choices: [{ delta: { tool_calls: [{ index: 0, id: "call_2", function: { name: "apply_patch", arguments: "{\"input\":\"*** Begin Patch\"}" } }] }, finish_reason: "tool_calls" }] });
      }
      return sse({ choices: [{ delta: { content: "All done" }, finish_reason: "stop" }] });
    });
    const runtime = start(direct(baseUrl));

    expect((await runtime.nextToolBatch())[0]).toMatchObject({ callId: "call_1", wireName: "exec_command" });
    runtime.completeTool("call_1", { content: [{ type: "text", text: "/repo" }] });
    expect((await runtime.nextToolBatch())[0]).toEqual({ callId: "call_2", wireName: "apply_patch", freeform: true, input: "*** Begin Patch" });
    runtime.completeTool("call_2", { content: [{ type: "text", text: "Done!" }] });
    await expect(runtime.completion).resolves.toBe("All done");
  });

  test("rejects tool calls whose name or arguments are outside the advertised Codex schema", async () => {
    const badName = serve(async () => sse({ choices: [{ delta: { tool_calls: [{ index: 0, id: "call_x", function: { name: "shell", arguments: "{}" } }] }, finish_reason: "tool_calls" }] }));
    await expect(start(direct(badName)).completion).rejects.toThrow("unadvertised tool");

    const badArgs = serve(async () => sse({ choices: [{ delta: { tool_calls: [{ index: 0, id: "call_y", function: { name: "exec_command", arguments: "{\"cmd\":17}" } }] }, finish_reason: "tool_calls" }] }));
    await expect(start(direct(badArgs)).completion).rejects.toThrow("arguments do not match");
  });

  test("abort cancels an in-flight direct request", async () => {
    const controller = new AbortController();
    const transport = direct("http://127.0.0.1:9/v1", (_input, init) => new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")), { once: true });
      }));
    const runtime = transport.start({
      parsed: request(),
      promptRequest: request(),
      traceId: "abort-test",
      capabilities: { localToolsEnabled: true, solAvailable: true, proAvailable: true },
    });
    controller.signal.addEventListener("abort", () => runtime.cancel());
    controller.abort();
    await expect(runtime.completion).rejects.toMatchObject({ name: "AbortError" });
  });
});

describe("AutoTransport", () => {
  class BrowserStub implements ChatGptTransport {
    readonly kind = "browser" as const;
    starts = 0;
    start(args: Parameters<ChatGptTransport["start"]>[0]): ChatGptTransportRuntime {
      this.starts += 1;
      return direct(
        "http://127.0.0.1:9/v1",
        async () => sse({ choices: [{ delta: { content: "browser fallback" }, finish_reason: "stop" }] }),
      ).start(args);
    }
  }

  test.each([401, 403])("falls back to browser on direct HTTP %d before output", async status => {
    const directTransport = direct("http://127.0.0.1:9/v1", async () => new Response("denied", { status }));
    const browser = new BrowserStub();
    const runtime = start(new AutoTransport(directTransport, browser));
    await expect(runtime.completion).resolves.toBe("browser fallback");
    expect(browser.starts).toBe(1);
  });

  test("does not fall back to browser on direct HTTP 429", async () => {
    const passThroughRateGate = { run: <T>(submission: () => Promise<T>) => submission() };
    const directTransport = new DirectTransport(provider("http://127.0.0.1:9/v1"), {
      fetch: async () => new Response("slow down", { status: 429 }),
      rateGate: passThroughRateGate,
    });
    const browser = new BrowserStub();
    const runtime = start(new AutoTransport(directTransport, browser));
    await expect(runtime.completion).rejects.toMatchObject({ status: 429 });
    expect(browser.starts).toBe(0);
  });
});
