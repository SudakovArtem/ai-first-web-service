import { presetRates, type TokenRates } from './llm/pricing.ts';

class Secret {
  #value: string;

  constructor(value: string) {
    this.#value = value;
  }

  reveal() {
    return this.#value;
  }

  toJSON() {
    return this.toString();
  }

  toString() {
    return '[REDACTED]';
  }
}

export class ConfigError extends Error {}

export type LlmProvider = {
  endpoint: URL;
  apiKey?: Secret;
  model: string;
  rates?: TokenRates;
};

export type LlmConfig = LlmProvider & {
  timeoutMs: number;
  fallback?: LlmProvider;
  maxInputTokens?: number;
  maxOutputTokens?: number;
  maxRequestCostUsd?: number;
  maxWindowCostUsd?: number;
  cache?: boolean;
};

export type ApiKeys = readonly (Secret | undefined)[];

export function providerKeys(config?: LlmConfig): ApiKeys {
  return [config?.apiKey, config?.fallback?.apiKey];
}

function isLoopback(url: URL) {
  return ['localhost', '127.0.0.1', '[::1]'].includes(url.hostname);
}

function parseProviderUrl(value: string, name: string): URL {
  const baseUrl = URL.parse(value);
  if (!baseUrl || baseUrl.username || baseUrl.password || baseUrl.search || baseUrl.hash) {
    throw new ConfigError(`${name} requires an explicit URL without credentials, query or fragment`);
  }

  if (baseUrl.protocol !== 'https:' && !(baseUrl.protocol === 'http:' && isLoopback(baseUrl))) {
    throw new ConfigError(`${name} requires HTTPS or loopback HTTP`);
  }
  return baseUrl;
}

export function localEmbeddingEndpoint(origin = 'http://127.0.0.1:11434') {
  const url = parseProviderUrl(origin, 'Ollama');
  if (!isLoopback(url)) {
    throw new ConfigError('Ollama embeddings require a loopback address');
  }
  url.pathname = '/api/embed';
  return url.href;
}

function limit(env: NodeJS.ProcessEnv, name: string, fallback: number, integer = false) {
  const value = Number(env[name] || fallback);
  if (!(value > 0) || !Number.isFinite(value) || (integer && !Number.isSafeInteger(value))) {
    throw new ConfigError(`${name} requires a positive ${integer ? 'integer' : 'number'}`);
  }
  return value;
}

export function agentRequestLimit(env: NodeJS.ProcessEnv = process.env) {
  return env.AGENT_MAX_REQUESTS ? limit(env, 'AGENT_MAX_REQUESTS', 6, true) : Infinity;
}

function rate(value: string | undefined, name: string) {
  const price = Number(value);
  if (!value?.trim() || !Number.isFinite(price) || price < 0) {
    throw new ConfigError(`${name} requires a non-negative number`);
  }
  return price;
}

type Prefix = 'LLM_' | 'LLM_FALLBACK_';

function customRates(env: NodeJS.ProcessEnv, prefix: Prefix) {
  const inputName = `${prefix}INPUT_USD_PER_MILLION`;
  const outputName = `${prefix}OUTPUT_USD_PER_MILLION`;
  const cachedName = `${prefix}CACHED_INPUT_USD_PER_MILLION`;
  if (!env[inputName] && !env[outputName] && !env[cachedName]) return;
  const input = rate(env[inputName], inputName);
  return {
    input, output: rate(env[outputName], outputName),
    cached: env[cachedName] ? rate(env[cachedName], cachedName) : input,
  };
}

function modelId(env: NodeJS.ProcessEnv, prefix: Prefix) {
  const model = env[`${prefix}MODEL`] ?? '';
  if (!/^[\w][\w./:-]{0,127}$/.test(model)) throw new ConfigError(`${prefix}MODEL must be a model identifier`);
  return model;
}

function chatEndpoint(value: string, name: string) {
  const endpoint = parseProviderUrl(value, name);
  endpoint.pathname = `${endpoint.pathname.replace(/\/+$/, '')}/chat/completions`;
  return endpoint;
}

function hasFallback(env: NodeJS.ProcessEnv) {
  return Object.keys(env).some((name) => name.startsWith('LLM_FALLBACK_') && env[name]);
}

function fallbackProvider(env: NodeJS.ProcessEnv, primary: LlmProvider): LlmProvider | undefined {
  if (!hasFallback(env)) return;
  const url = env.LLM_FALLBACK_BASE_URL;
  const key = env.LLM_FALLBACK_API_KEY;
  const sharedKey = url ? undefined : primary.apiKey;
  const rates = customRates(env, 'LLM_FALLBACK_');
  const model = modelId(env, 'LLM_FALLBACK_');
  const endpoint = url ? chatEndpoint(url, 'LLM_FALLBACK_BASE_URL') : primary.endpoint;
  if (model === primary.model && endpoint.href === primary.endpoint.href) {
    throw new ConfigError('LLM_FALLBACK_MODEL must identify a different model or endpoint');
  }
  return {
    model, endpoint, apiKey: key ? new Secret(key) : sharedKey,
    rates: rates ?? presetRates(endpoint, model),
  };
}

function loadLlmConfig(env: NodeJS.ProcessEnv, apiKey: Secret | undefined): LlmConfig {
  const model = modelId(env, 'LLM_');
  const timeoutSeconds = Number(env.LLM_TIMEOUT_SECONDS || '30');
  if (!Number.isInteger(timeoutSeconds) || timeoutSeconds < 1 || timeoutSeconds > 120) {
    throw new ConfigError('LLM_TIMEOUT_SECONDS must be an integer between 1 and 120');
  }

  const endpoint = chatEndpoint(env.LLM_BASE_URL ?? '', 'LLM_BASE_URL');
  const rates = customRates(env, 'LLM_') ?? presetRates(endpoint, model);
  const primary = { endpoint, apiKey, model, rates };
  return {
    ...primary,
    fallback: fallbackProvider(env, primary),
    timeoutMs: timeoutSeconds * 1000,
    maxInputTokens: limit(env, 'LLM_MAX_INPUT_TOKENS', 32768, true),
    maxOutputTokens: limit(env, 'LLM_MAX_OUTPUT_TOKENS', 12000, true),
    maxRequestCostUsd: limit(env, 'LLM_MAX_REQUEST_COST_USD', 0.05),
    maxWindowCostUsd: limit(env, 'LLM_MAX_WINDOW_COST_USD', 1),
  };
}

export function embeddingModel(env: NodeJS.ProcessEnv = process.env) {
  const model = env.RAG_EMBEDDING || 'local';
  if (model !== 'local' && model !== 'bge-m3') {
    throw new ConfigError('RAG_EMBEDDING must be local or bge-m3');
  }
  return model;
}

export function loadConfig(env: NodeJS.ProcessEnv = process.env) {
  const rawPort = env.PORT ?? '3000';
  const port = Number(rawPort);

  if (!/^\d+$/.test(rawPort) || port > 65_535) {
    throw new ConfigError('PORT must be a decimal integer between 0 and 65535');
  }

  const llmApiKey = env.LLM_API_KEY ? new Secret(env.LLM_API_KEY) : undefined;
  const enabled = env.LLM_MODEL || env.LLM_BASE_URL || hasFallback(env);
  return {
    port,
    llmApiKey,
    ...(enabled ? { llm: loadLlmConfig(env, llmApiKey) } : {}),
  };
}
