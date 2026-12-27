import { z } from 'zod';
import { guardContext } from '../guardrails.ts';

export const groundedAnswerSchema = z.strictObject({
  answer: z.string().max(600),
  citations: z.array(z.strictObject({
    chunk_id: z.string().min(1).max(300),
    quote: z.string().min(1).max(300),
  })).max(3),
  insufficient_evidence: z.boolean(),
});

export function untrustedData(value: unknown) {
  return JSON.stringify(value, (_, field) => typeof field === 'string' ? guardContext(field) : field)
    .replaceAll('<', '\\u003c').replaceAll('>', '\\u003e');
}

export function untrusted(value: unknown) {
  return `<untrusted_data>${untrustedData(value)}</untrusted_data>`;
}
