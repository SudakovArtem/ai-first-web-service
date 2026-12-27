import { z } from 'zod';
import { LLMContractError, LLMUnavailableError } from '../../domain/triage-classifier.ts';
import { readProviderJson } from '../provider-json.ts';

const errorSchema = z.object({
  error: z.object({
    message: z.string().optional(),
    code: z.string().nullish(),
    failed_generation: z.unknown().optional(),
  }),
});

function seconds(value: string | string[] | undefined) {
  if (typeof value !== 'string' || !/^\d+(?:\.\d+)?$/.test(value)) return;
  const n = Math.ceil(Number(value));
  return Number.isSafeInteger(n) ? n : undefined;
}

function rateLimit(message: string, remaining: string | string[] | undefined) {
  if (remaining === '0' || /requests per day/i.test(message)) return 'requests_per_day';
  if (/tokens per day/i.test(message)) return 'tokens_per_day';
  if (/tokens per minute/i.test(message)) return 'tokens_per_minute';
  if (/requests per minute/i.test(message)) return 'requests_per_minute';
  return 'rate_limit_exceeded';
}

function failedFinal(value: unknown) {
  if (typeof value === 'string') {
    return /(?:<function=|"name"\s*:\s*")(?:final_)?answer\b/.test(value);
  }
  return z.object({ name: z.enum(['answer', 'final_answer']) }).safeParse(value).success;
}

function badRequest({ code, message = '', failed_generation }: z.infer<typeof errorSchema>['error']) {
  if (code === 'json_validate_failed') return 'json_validate_failed';
  if (/did not call a tool|tool choice is required/i.test(message)) return 'tool_required';
  if (code !== 'tool_use_failed' && !failed_generation) return 'bad_request';
  if (failedFinal(failed_generation)) return 'invalid_final_call';
  return 'tool_use_failed';
}

type Failure = ReturnType<typeof badRequest | typeof rateLimit>;

export class HttpStatusError extends LLMUnavailableError {
  readonly status: number;
  readonly reason?: Failure;
  readonly retryAfter?: number;

  constructor(status: number, reason?: Failure, retryAfter?: number) {
    super();
    this.status = status;
    this.reason = reason;
    this.retryAfter = retryAfter;
  }

  get dailyLimit() {
    return this.reason === 'requests_per_day' || this.reason === 'tokens_per_day';
  }
}

type ErrorResponse = AsyncIterable<Uint8Array> & {
  headers: Record<string, string | string[] | undefined>;
  destroy(): void;
};

export async function providerError(status: number, response: ErrorResponse) {
  const retryAfter = seconds(response.headers['retry-after']);
  if (status !== 400 && status !== 429) {
    response.destroy();
    return new HttpStatusError(status, undefined, retryAfter);
  }
  let body: unknown;
  try {
    body = await readProviderJson(response);
  } catch (error) {
    if (!(error instanceof LLMContractError)) throw error;
  }
  const details = errorSchema.safeParse(body).data?.error ?? {};
  if (status === 400) return new HttpStatusError(status, badRequest(details));
  const remaining = response.headers['x-ratelimit-remaining-requests'];
  const reason = rateLimit(details.message ?? '', remaining);
  return new HttpStatusError(status, reason, retryAfter);
}
