import { createHash } from 'node:crypto';
import { z } from 'zod';
import type { EmbeddingPort } from '../../domain/retrieval.ts';
import { LLMContractError, LLMUnavailableError } from '../../domain/triage-classifier.ts';
import { localEmbeddingEndpoint } from '../config.ts';
import { readProviderJson } from '../provider-json.ts';

const concepts = [
  /^(настройк|параметр|preferences|settings)/,
  /^(сохран|запис|save)/,
  /^(перезагруз|обновлен|reload|refresh)/,
  /^(стар|устар|прежн|stale|old)/,
  /^(подключен|соединен|коннект|connection)/,
  /^(исчерп|законч|exhaust)/,
  /^(сесси|session)/,
  /^(истек|истеч|expired)/,
];

export const localEmbedding: EmbeddingPort = {
  model: 'triage-random-indexing-v2',
  dimensions: 256,
  async embed(text) {
    const words = text.toLowerCase().match(/[\p{L}\p{N}_]{3,}/gu) ?? [];
    const vector = Array<number>(this.dimensions).fill(0);
    for (const word of new Set(words.length ? words : [text])) {
      const concept = concepts.findIndex((pattern) => pattern.test(word));
      const key = concept < 0 ? word : `concept:${concept}`;
      const bits = createHash('sha256').update(key).digest();
      for (let i = 0; i < vector.length; i++) {
        vector[i] += (bits[i >> 3] & (1 << (i % 8)) ? 1 : -1) * (concept < 0 ? 1 : 2);
      }
    }
    return vector;
  },
};

export const ollamaEmbedding: EmbeddingPort = {
  model: 'bge-m3',
  dimensions: 1024,
  async embed(text, signal) {
    const deadline = AbortSignal.timeout(30000);
    const response = await fetch(localEmbeddingEndpoint(), {
      method: 'POST',
      redirect: 'error',
      credentials: 'omit',
      signal: signal ? AbortSignal.any([signal, deadline]) : deadline,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: this.model, input: text, truncate: false }),
    });
    if (!response.ok || !response.body) {
      await response.body?.cancel();
      throw new LLMUnavailableError();
    }
    const result = z.object({
      embeddings: z.array(z.array(z.number()).length(this.dimensions)).length(1),
    }).safeParse(await readProviderJson(response.body));
    if (!result.success) {
      throw new LLMContractError('invalid_output');
    }
    return result.data.embeddings[0];
  },
};
