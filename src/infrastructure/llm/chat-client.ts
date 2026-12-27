import { request as httpRequest, type IncomingMessage } from 'node:http';
import { request as httpsRequest } from 'node:https';
import { z } from 'zod';
import { LLMContractError, LLMUnavailableError } from '../../domain/triage-classifier.ts';
import { type ApiKeys, type LlmConfig, type LlmProvider, providerKeys } from '../config.ts';
import { GuardrailError, guardContext, guardOutput, redact } from '../guardrails.ts';
import { type Attributes, currentScope, span } from '../telemetry.ts';
import { CostWindow, ExactCache, type TokenUsage } from './cost-control.ts';
import { type Circuit, ResilientLLMAdapter } from './resilience.ts';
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
    prompt_tokens_details: z.object({ cached_tokens: z.number().int().nonnegative().optional() }).nullish(),
  }).nullish(),
});

export type ToolCall = z.infer<typeof toolCallSchema>;
export type ChatMessage =
  | { role: 'system' | 'user'; content: string }
  | { role: 'assistant'; content: null; tool_calls: ToolCall[] }
  | { role: 'tool'; tool_call_id: string; content: string };

type ChatRequest = {
  messages: ChatMessage[];
  temperature?: number;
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
    const req = request(config.endpoint, {
      method: 'POST',
      agent: false,
      signal,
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
  if (error instanceof GuardrailError) return { failure: 'guardrail', guardrail_rule_id: error.rule };
  return { failure: error instanceof LLMContractError ? 'contract' : 'network' };
}

type Completion = z.infer<typeof completionSchema>;
type Reply = { choice: Completion['choices'][number]; usage: Completion['usage'] };
export type Transport = typeof requestJson;

async function timedRequest(config: LlmConfig, send: Transport, body: string, signal?: AbortSignal) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(new DOMException('LLM timeout', 'TimeoutError')), config.timeoutMs);
  const combined = signal ? AbortSignal.any([signal, controller.signal]) : controller.signal;
  const { promise, reject } = Promise.withResolvers<never>();
  const abort = () => reject(combined.reason);
  combined.addEventListener('abort', abort, { once: true });
  try {
    return await Promise.race([send(config, body, combined), promise]);
  } finally {
    clearTimeout(timer);
    combined.removeEventListener('abort', abort);
  }
}

function inspectOutput(choice: Reply['choice'], system: string | undefined, keys: ApiKeys) {
  const { message } = choice;
  guardOutput(message, system, keys);
  for (const raw of [message.content, ...(message.tool_calls ?? []).map((call) => call.function.arguments)]) {
    if (!raw || !/^\s*[{[]/.test(raw)) continue;
    try {
      guardOutput(JSON.parse(raw), system, keys);
    } catch (error) {
      if (!(error instanceof SyntaxError)) throw error;
    }
  }
}

function safeMessages(messages: ChatMessage[], keys: ApiKeys) {
  return messages.map((message) => {
    if (message.role === 'assistant') {
      guardOutput(message.tool_calls, undefined, keys);
      return message;
    }
    const scrub = message.role === 'system' ? redact : guardContext;
    return { ...message, content: scrub(message.content, keys).trim() };
  });
}

function transportError(error: unknown) {
  if (error instanceof LLMContractError || error instanceof HttpStatusError || error instanceof GuardrailError) return error;
  if (error instanceof Error && error.name === 'TimeoutError') return Object.assign(new LLMUnavailableError(), { code: 'ETIMEDOUT' });
  if (error instanceof Error && 'code' in error && typeof error.code === 'string') {
    return Object.assign(new LLMUnavailableError(), { code: error.code });
  }
  return new LLMUnavailableError();
}

type MeterOptions = {
  now?: () => number;
  allowFallback?: boolean;
  onUsage?: (usage: TokenUsage, costUsd: number, estimated: boolean) => void;
};

type Attempt = {
  keys: ApiKeys;
  onUsage?: MeterOptions['onUsage'];
  provider: LlmConfig;
  send: Transport;
  body: string;
  signal?: AbortSignal;
  system?: string;
  data: Attributes;
  settle: ReturnType<CostWindow['reserve']>;
};

async function instrumentedAttempt(attempt: Attempt): Promise<Reply> {
  const { provider, send, body, signal, system, data } = attempt;
  const start = performance.now();
  let usage: Completion['usage'];
  try {
    const response = completionSchema.safeParse(await timedRequest(provider, send, body, signal));
    if (!response.success) throw new LLMContractError('invalid_output');
    usage = response.data.usage;
    const choice = response.data.choices[0];
    data.finish_reason = ['tool_calls', 'stop', 'length', 'content_filter'].includes(choice.finish_reason)
      ? choice.finish_reason : 'other';
    inspectOutput(choice, system, attempt.keys);
    return { choice, usage };
  } catch (error) {
    Object.assign(data, failureDetails(error, signal));
    signal?.throwIfAborted();
    throw transportError(error);
  } finally {
    recordUsage(attempt, usage);
    if (!currentScope()) console.info(JSON.stringify({ ...data, latency_ms: Math.round(performance.now() - start) }));
  }
}

function recordUsage({ data, provider, settle, onUsage }: Attempt, usage: Completion['usage']) {
  const tokens = { input: 0, output: 0, cached: 0 };
  if (typeof data.failure === 'number') {
    settle(tokens);
    data.cost_estimated = false;
    return;
  }
  if (usage) {
    tokens.input = usage.prompt_tokens;
    tokens.output = usage.completion_tokens;
    tokens.cached = Math.min(tokens.input, usage.prompt_tokens_details?.cached_tokens ?? 0);
    Object.assign(data, { input_tokens: tokens.input, output_tokens: tokens.output, cached_tokens: tokens.cached });
  }
  data.cost_estimated = !usage || !provider.rates;
  data.cost_usd = settle(usage ? tokens : undefined);
  onUsage?.(tokens, data.cost_usd, data.cost_estimated);
}

function cacheable({ choice }: Reply) {
  return !choice.message.refusal && ['stop', 'tool_calls'].includes(choice.finish_reason);
}

export function createMeteredChatClient(
  config: LlmConfig, send = requestJson, beforeAttempt?: () => void, { now = Date.now, onUsage, allowFallback = true }: MeterOptions = {},
) {
  const keys = providerKeys(config);
  const { fallback, ...primary } = config;
  const routing = allowFallback ? config : primary;
  const budget = new CostWindow();
  const cache = new ExactCache<Reply>();
  const resilient = new ResilientLLMAdapter(now);

  return async (payload: ChatRequest, signal?: AbortSignal, remainingTokens = Infinity) => {
    signal?.throwIfAborted();
    const scope = currentScope();
    const account = scope ?? { tenantId: 'local', root: { total_cost_usd: 0 }, tokens: { input: 0, output: 0 } };
    const limit = payload.response_format ? classificationTokenLimit : toolTokenLimit;
    const { messages, temperature = 0, ...options } = payload;
    const safe = safeMessages(messages, keys);
    const system = safe.find((message) => message.role === 'system')?.content ?? undefined;
    const deterministic = temperature === 0 && config.cache !== false;
    const maxOutput = config.maxOutputTokens ?? 12000;
    const attempt = async (target: LlmProvider, circuit: Circuit) => {
      const { model, endpoint, apiKey, rates } = target;
      const provider = { ...primary, model, endpoint, apiKey, rates };
      const max_tokens = Math.min(maxOutput - account.tokens.output, limit, remainingTokens);
      const body = JSON.stringify({ model, max_tokens, temperature, ...options, messages: safe });
      const key = deterministic ? cache.key(account.tenantId, endpoint, body) : undefined;
      const cached = key && circuit !== 'HALF_OPEN' ? cache.get(key, now()) : undefined;
      const attributes = {
        model: redact(model, keys), circuit, fallback_used: target === fallback, cache_hit: Boolean(cached),
        input_tokens: null, output_tokens: null, cached_tokens: 0, cost_usd: 0, finish_reason: null,
      };
      if (cached && scope) {
        scope.root.cache_hits++;
        return span('llm.generation', {
          ...attributes, input_tokens: 0, output_tokens: 0, finish_reason: cached.choice.finish_reason,
        }, async () => ({ reply: cached, cacheHit: true }));
      }
      const settle = budget.reserve(provider, body, max_tokens, account, now(), beforeAttempt);
      const reply = await span('llm.generation', attributes, (data) =>
        instrumentedAttempt({ provider, keys, send, body, signal, data, system, settle, onUsage }));
      if (key && cacheable(reply)) scope?.onSuccess.push(() => cache.set(key, reply, now()));
      return { reply, cacheHit: false };
    };
    return resilient.run(routing, attempt, signal);
  };
}

export function createChatClient(config: LlmConfig, send = requestJson): CompleteChat {
  const complete = createMeteredChatClient(config, send);
  return async (payload, signal) => (await complete(payload, signal)).choice;
}
