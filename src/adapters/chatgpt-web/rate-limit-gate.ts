import { ChatGptWebAdapterError } from "./adapter-error";

export const MIN_CHATGPT_TURN_INTERVAL_MS = 10_000;
export const RATE_LIMIT_INITIAL_BACKOFF_MS = 60_000;
export const RATE_LIMIT_MAX_BACKOFF_MS = 600_000;
export const RATE_LIMIT_JITTER_RATIO = 0.2;

function abortError(): DOMException {
  return new DOMException("ChatGPT account rate gate aborted", "AbortError");
}

function isRateLimit(error: unknown): boolean {
  return error instanceof ChatGptWebAdapterError
    ? error.status === 429
    : Boolean(error && typeof error === "object" && "status" in error && (error as { status?: unknown }).status === 429);
}

function defaultSleep(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.reject(abortError());
  return new Promise<void>((resolveSleep, rejectSleep) => {
    const timer = setTimeout(resolveSleep, ms);
    const onAbort = () => {
      clearTimeout(timer);
      rejectSleep(abortError());
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

export interface ChatGptAccountRateGateOptions {
  minIntervalMs?: number;
  initialBackoffMs?: number;
  maxBackoffMs?: number;
  jitterRatio?: number;
  now?: () => number;
  sleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
  random?: () => number;
}

/**
 * One process owns one signed-in ChatGPT account. Serialize every upstream submission here so
 * browser and direct transports cannot independently burst the same account.
 */
export class ChatGptAccountRateGate {
  private tail: Promise<void> = Promise.resolve();
  private nextAllowedAt = 0;
  private consecutiveRateLimits = 0;
  private readonly minIntervalMs: number;
  private readonly initialBackoffMs: number;
  private readonly maxBackoffMs: number;
  private readonly jitterRatio: number;
  private readonly now: () => number;
  private readonly sleep: (ms: number, signal?: AbortSignal) => Promise<void>;
  private readonly random: () => number;

  constructor(options: ChatGptAccountRateGateOptions = {}) {
    this.minIntervalMs = options.minIntervalMs ?? MIN_CHATGPT_TURN_INTERVAL_MS;
    this.initialBackoffMs = options.initialBackoffMs ?? RATE_LIMIT_INITIAL_BACKOFF_MS;
    this.maxBackoffMs = options.maxBackoffMs ?? RATE_LIMIT_MAX_BACKOFF_MS;
    this.jitterRatio = options.jitterRatio ?? RATE_LIMIT_JITTER_RATIO;
    this.now = options.now ?? Date.now;
    this.sleep = options.sleep ?? defaultSleep;
    this.random = options.random ?? Math.random;
  }

  run<T>(submission: () => Promise<T>, signal?: AbortSignal): Promise<T> {
    let resolveResult!: (value: T | PromiseLike<T>) => void;
    let rejectResult!: (reason?: unknown) => void;
    const result = new Promise<T>((resolve, reject) => {
      resolveResult = resolve;
      rejectResult = reject;
    });

    const queued = this.tail.then(async () => {
      try {
        resolveResult(await this.runQueued(submission, signal));
      } catch (error) {
        rejectResult(error);
      }
    });
    this.tail = queued.then(() => undefined, () => undefined);
    return result;
  }

  private async runQueued<T>(submission: () => Promise<T>, signal?: AbortSignal): Promise<T> {
    for (;;) {
      if (signal?.aborted) throw abortError();
      const spacing = this.nextAllowedAt - this.now();
      if (spacing > 0) await this.sleep(spacing, signal);
      try {
        const value = await submission();
        this.consecutiveRateLimits = 0;
        this.nextAllowedAt = this.now() + this.minIntervalMs;
        return value;
      } catch (error) {
        if (!isRateLimit(error)) throw error;
        this.consecutiveRateLimits += 1;
        const base = Math.min(
          this.initialBackoffMs * 2 ** (this.consecutiveRateLimits - 1),
          this.maxBackoffMs,
        );
        const jitter = Math.round(base * this.jitterRatio * this.random());
        const delay = Math.min(this.maxBackoffMs, base + jitter);
        this.nextAllowedAt = this.now() + delay;
        console.warn(`[chatgpt-web] rate limited; pausing account submissions for ${delay}ms before retrying`);
      }
    }
  }
}

export const chatGptAccountRateGate = new ChatGptAccountRateGate();
