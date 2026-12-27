export type TokenRates = { input: number; output: number; cached: number };

const presets = new Map<string, TokenRates>([
  ['api.groq.com/openai/gpt-oss-20b', { input: 0.17, cached: 0.09, output: 0.36 }],
  ['api.groq.com/openai/gpt-oss-120b', { input: 0.33, cached: 0.17, output: 0.71 }],
]);

export const estimatedRates: TokenRates = { input: 2.5, cached: 2.5, output: 10 };

export function presetRates(endpoint: URL, model: string) {
  return presets.get(`${endpoint.host}/${model}`);
}
