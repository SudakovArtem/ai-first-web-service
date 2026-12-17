import { z } from 'zod';

export const groundedAnswerSchema = z.strictObject({
  answer: z.string().max(600),
  citations: z.array(z.strictObject({
    chunk_id: z.string().min(1).max(300),
    quote: z.string().min(1).max(300),
  })).max(3),
  insufficient_evidence: z.boolean(),
});

export function untrustedData(value: unknown) {
  return JSON.stringify(value).replaceAll('<', '\\u003c').replaceAll('>', '\\u003e');
}
