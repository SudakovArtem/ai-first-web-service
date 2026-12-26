import { request as httpRequest, type IncomingMessage } from 'node:http';
import { request as httpsRequest } from 'node:https';
import { setTimeout as delay } from 'node:timers/promises';
import { z } from 'zod';
import { LLMContractError, LLMUnavailableError } from '../../domain/triage-classifier.ts';
import type { LlmConfig } from '../config.ts';
import { readProviderJson } from '../provider-json.ts';
import { HttpStatusError, providerError } from './provider-error.ts';

export { HttpStatusError };

const toolCallSchema = z.object({
  id: z.string().min(1).max(128),
  type: z.literal('function'),
  function: z.object({ name: z.string().min(1).max(128), arguments: z.string() }),
});

const completionSchema = z.object({
  choices: z.array(z.object({
    finish_reason: z.string(),
    message: z.object({
      content: z.string().nullish(),
      refusal: z.string().nullish(),
      tool_calls: z.array(toolCallSchema).nullish(),
    }),
  })).nonempty(),
  usage: z.object({
    prompt_tokens: z.number().int().nonnegative(),
    completion_tokens: z.number().int().nonnegative(),
  }).nullish(),
});

export type ToolCall = z.infer<typeof toolCallSchema>;
export type ChatMessage =
  | { role: 'system' | 'user'; content: string }
  | { role: 'assistant'; content: null; tool_calls: ToolCall[] }
  | { role: 'tool'; tool_call_id: string; content: string };

type ChatRequest = {
  messages: ChatMessage[];
  tools?: { type: 'function'; function: { name: string; description: string; parameters: object; strict?: boolean } }[];
  tool_choice?: 'required';
  parallel_tool_calls?: false;
  response_format?: { type: 'json_schema'; json_schema: { name: string; strict: true; schema: object } };
};

export type CompleteChat = (
  payload: ChatRequest,
  signal?: AbortSignal,
) => Promise<z.infer<typeof completionSchema>['choices'][number]>;

const toolTokenLimit = 1536;
const classificationTokenLimit = 3072;
const maxTransportRetries = 2;
const transientNetworkErrors = new Set([
  'ABORT_ERR',
  'EAI_AGAIN',
  'ECONNREFUSED',
  'ECONNRESET',
  'EHOSTUNREACH',
  'ENETDOWN',
  'ENETUNREACH',
  'EPIPE',
  'ETIMEDOUT',
]);

function canRetry(error: unknown): boolean {
  if (error instanceof HttpStatusError) {
    return error.status === 429 || (error.status >= 500 && error.status < 600);
  }

  return error instanceof Error && 'code' in error &&
    typeof error.code === 'string' && transientNetworkErrors.has(error.code);
}

async function readJson(response: IncomingMessage): Promise<unknown> {
  const status = response.statusCode ?? 0;
  if (status < 200 || status >= 300) {
    throw await providerError(status, response);
  }

  return readProviderJson(response);
}

function requestJson(config: LlmConfig, body: string, signal?: AbortSignal): Promise<unknown> {
  return new Promise((resolve, reject) => {
    const secure = config.endpoint.protocol === 'https:';
    const request = secure ? httpsRequest : httpRequest;
    const deadline = AbortSignal.timeout(config.timeoutMs);
    const req = request(config.endpoint, {
      method: 'POST',
      agent: false,
      signal: signal ? AbortSignal.any([signal, deadline]) : deadline,
      headers: {
        'Content-Type': 'application/json',
        'Content-Length': Buffer.byteLength(body),
        ...(config.apiKey ? { Authorization: `Bearer ${config.apiKey.reveal()}` } : {}),
      },
    }, (response) => void readJson(response).then(resolve, reject));

    const connectTimer = setTimeout(() => {
      req.destroy(Object.assign(new Error('LLM connection timed out'), { code: 'ETIMEDOUT' }));
    }, Math.min(5000, config.timeoutMs));
    req.once('socket', (socket) => {
      socket.once(secure ? 'secureConnect' : 'connect', () => clearTimeout(connectTimer));
    });
    req.once('close', () => clearTimeout(connectTimer));
    req.once('error', reject);
    req.end(body);
  });
}

function failureDetails(error: unknown, signal?: AbortSignal) {
  if (signal?.aborted) {
    return { failure: 'cancelled' };
  }
  if (error instanceof HttpStatusError) {
    return { failure: error.status, reason: error.reason, retry_after_seconds: error.retryAfter };
  }
  return { failure: error instanceof LLMContractError ? 'contract' : 'network' };
}

async function completeAttempt(config: LlmConfig, send: typeof requestJson, body: string, signal?: AbortSignal) {
  const start = performance.now();
  let usage: z.infer<typeof completionSchema>['usage'];
  let details: ReturnType<typeof failureDetails> | undefined;
  try {
    const response = completionSchema.safeParse(await send(config, body, signal));
    if (!response.success) {
      throw new LLMContractError('invalid_output');
    }
    usage = response.data.usage;
    return { choice: response.data.choices[0], usage };
  } catch (error) {
    details = failureDetails(error, signal);
    throw error;
  } finally {
    console.info(JSON.stringify({
      model: config.model,
      latency_ms: Math.round(performance.now() - start),
      input_tokens: usage?.prompt_tokens ?? null,
      output_tokens: usage?.completion_tokens ?? null,
      ...details,
    }));
  }
}

function retryDelay(error: unknown, attempt: number, timeoutMs: number) {
  if (error instanceof LLMContractError) throw error;
  const failure = error instanceof HttpStatusError ? error : new LLMUnavailableError();
  if (!canRetry(error) || attempt === maxTransportRetries) throw failure;
  const backoff = 250 * 2 ** attempt;
  if (!(error instanceof HttpStatusError)) return backoff;
  const wait = (error.retryAfter ?? 0) * 1000;
  if (error.dailyLimit || wait >= timeoutMs) throw error;
  return Math.max(backoff, wait);
}

export function createMeteredChatClient(config: LlmConfig, send = requestJson, beforeAttempt?: () => void) {
  return async (payload: ChatRequest, signal?: AbortSignal, remainingTokens = Infinity) => {
    const limit = payload.response_format ? classificationTokenLimit : toolTokenLimit;
    const body = JSON.stringify({ model: config.model, max_tokens: Math.min(limit, remainingTokens), temperature: 0, ...payload });
    for (let attempt = 0; ; attempt += 1) {
      signal?.throwIfAborted();
      beforeAttempt?.();
      try {
        return await completeAttempt(config, send, body, signal);
      } catch (error) {
        signal?.throwIfAborted();
        await delay(retryDelay(error, attempt, config.timeoutMs), undefined, { signal });
      }
    }
  };
}

export function createChatClient(config: LlmConfig, send = requestJson): CompleteChat {
  const complete = createMeteredChatClient(config, send);
  return async (payload, signal) => (await complete(payload, signal)).choice;
}
