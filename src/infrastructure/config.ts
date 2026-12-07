class Secret {
  #value: string;

  constructor(value: string) {
    this.#value = value;
  }

  reveal() {
    return this.#value;
  }

  toJSON() {
    return '[REDACTED]';
  }
}

export function loadConfig(env: NodeJS.ProcessEnv = process.env) {
  const rawPort = env.PORT ?? '3000';
  const port = Number(rawPort);

  if (!/^\d+$/.test(rawPort) || port > 65_535) {
    throw new Error('PORT must be a decimal integer between 0 and 65535');
  }

  return {
    port,
    llmApiKey: env.LLM_API_KEY ? new Secret(env.LLM_API_KEY) : undefined,
  };
}
