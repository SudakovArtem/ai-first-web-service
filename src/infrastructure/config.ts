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

export type LlmConfig = {
  endpoint: URL;
  apiKey?: Secret;
  model: string;
  timeoutMs: number;
};

function parseLlmEndpoint(value: string): URL {
  const baseUrl = URL.parse(value);
  if (!baseUrl || baseUrl.username || baseUrl.password || baseUrl.search || baseUrl.hash) {
    throw new Error('LLM_BASE_URL requires an explicit URL without credentials, query or fragment');
  }

  const loopback = ['localhost', '127.0.0.1', '[::1]'].includes(baseUrl.hostname);
  if (baseUrl.protocol !== 'https:' && !(baseUrl.protocol === 'http:' && loopback)) {
    throw new Error('LLM_BASE_URL requires HTTPS or loopback HTTP');
  }
  baseUrl.pathname = `${baseUrl.pathname.replace(/\/+$/, '')}/chat/completions`;
  return baseUrl;
}

function loadLlmConfig(env: NodeJS.ProcessEnv, apiKey: Secret | undefined): LlmConfig {
  const model = env.LLM_MODEL ?? '';
  if (!/^[\w][\w./:-]{0,127}$/.test(model)) {
    throw new Error('LLM_MODEL must be a model identifier');
  }

  const timeoutSeconds = Number(env.LLM_TIMEOUT_SECONDS || '30');
  if (!Number.isInteger(timeoutSeconds) || timeoutSeconds < 1 || timeoutSeconds > 120) {
    throw new Error('LLM_TIMEOUT_SECONDS must be an integer between 1 and 120');
  }

  return {
    endpoint: parseLlmEndpoint(env.LLM_BASE_URL ?? ''),
    apiKey,
    model,
    timeoutMs: timeoutSeconds * 1000,
  };
}

export function embeddingModel(env: NodeJS.ProcessEnv = process.env) {
  const model = env.RAG_EMBEDDING || 'local';
  if (model !== 'local' && model !== 'bge-m3') {
    throw new Error('RAG_EMBEDDING must be local or bge-m3');
  }
  return model;
}

export function loadConfig(env: NodeJS.ProcessEnv = process.env) {
  const rawPort = env.PORT ?? '3000';
  const port = Number(rawPort);

  if (!/^\d+$/.test(rawPort) || port > 65_535) {
    throw new Error('PORT must be a decimal integer between 0 and 65535');
  }

  const llmApiKey = env.LLM_API_KEY ? new Secret(env.LLM_API_KEY) : undefined;
  return {
    port,
    llmApiKey,
    ...(env.LLM_MODEL || env.LLM_BASE_URL ? { llm: loadLlmConfig(env, llmApiKey) } : {}),
  };
}
