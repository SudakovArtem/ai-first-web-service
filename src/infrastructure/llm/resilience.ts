import { setTimeout as delay } from 'node:timers/promises';
import { LLMUnavailableError } from '../../domain/triage-classifier.ts';
import type { LlmConfig, LlmProvider } from '../config.ts';
import { HttpStatusError } from './provider-error.ts';

const transientNetworkErrors = new Set([
  'ABORT_ERR', 'EAI_AGAIN', 'ECONNREFUSED', 'ECONNRESET', 'EHOSTUNREACH',
  'ENETDOWN', 'ENETUNREACH', 'EPIPE', 'ETIMEDOUT',
]);

function transient(error: unknown) {
  if (error instanceof HttpStatusError) return [429, 502, 503, 504].includes(error.status);
  return error instanceof Error && (error.name === 'TimeoutError' ||
    ('code' in error && typeof error.code === 'string' && transientNetworkErrors.has(error.code)));
}

export type Circuit = 'CLOSED' | 'OPEN' | 'HALF_OPEN';
type Attempt<T> = (target: LlmProvider, circuit: Circuit) => Promise<{ reply: T; cacheHit: boolean }>;

function retryDelay(error: unknown, attempt: number, timeoutMs: number) {
  if (attempt >= 2 || !transient(error)) throw error;
  const wait = error instanceof HttpStatusError ? (error.retryAfter ?? 0) * 1000 : 0;
  if (wait >= timeoutMs || (error instanceof HttpStatusError && error.dailyLimit)) throw error;
  return Math.max(250 * 2 ** attempt + Math.random() * 100, wait);
}

export class ResilientLLMAdapter {
  #failures = 0;
  #openUntil = 0;
  #probing = false;
  #epoch = 0;
  readonly #now: () => number;

  constructor(now: () => number) {
    this.#now = now;
  }

  get circuit(): Circuit {
    if (!this.#openUntil) return 'CLOSED';
    if (this.#probing || this.#now() < this.#openUntil) return 'OPEN';
    return 'HALF_OPEN';
  }

  async #retry<T>(config: LlmConfig, attempt: Attempt<T>, signal?: AbortSignal) {
    const epoch = this.#epoch;
    for (let count = 0; ; count++) {
      signal?.throwIfAborted();
      try {
        return await attempt(config, 'CLOSED');
      } catch (error) {
        signal?.throwIfAborted();
        if (epoch !== this.#epoch) throw error;
        await delay(retryDelay(error, count, config.timeoutMs), undefined, { signal });
        if (epoch !== this.#epoch) throw error;
      }
    }
  }

  #record(epoch: number, success: boolean) {
    if (epoch !== this.#epoch) return;
    if (success) {
      this.#failures = 0;
      this.#openUntil = 0;
    } else if (++this.#failures >= 2 || this.#probing) {
      this.#epoch++;
      this.#openUntil = this.#now() + 30_000;
    }
  }

  async run<T>(config: LlmConfig, attempt: Attempt<T>, signal?: AbortSignal) {
    signal?.throwIfAborted();
    const circuit = this.circuit;
    if (circuit === 'OPEN') return this.#fallback(config, attempt);
    const epoch = this.#epoch;
    const probe = circuit === 'HALF_OPEN';
    this.#probing = probe;
    try {
      const result = await (probe ? attempt(config, circuit) : this.#retry(config, attempt, signal));
      if (!result.cacheHit) this.#record(epoch, true);
      return result.reply;
    } catch (error) {
      signal?.throwIfAborted();
      if (!transient(error)) throw error;
      this.#record(epoch, false);
      return this.#fallback(config, attempt, error);
    } finally {
      if (probe) this.#probing = false;
    }
  }

  async #fallback<T>(config: LlmConfig, attempt: Attempt<T>, error?: unknown) {
    if (!config.fallback) throw error instanceof HttpStatusError ? error : new LLMUnavailableError();
    return (await attempt(config.fallback, this.circuit)).reply;
  }
}
