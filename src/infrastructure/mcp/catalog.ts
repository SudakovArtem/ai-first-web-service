import { z } from 'zod';
import { normalizeTicketText } from '../../domain/ticket.ts';

const chunkId = z.string().max(300).regex(/^[^/\\:\p{Cc}]+\.md:[a-f0-9]{12}:[1-9]\d*$/u);
const read = { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false };

function text(limit: number) {
  return z.string().min(1).max(limit).refine((value) => normalizeTicketText(value).length > 0).trim();
}

export const catalog = {
  search_incidents: {
    description: 'Search web incidents and runbooks by error code or symptoms. Use the best matching chunk_id with get_runbook_steps.',
    schema: z.strictObject({
      query: text(240),
      limit: z.number().int().min(1).max(5).default(3),
    }),
    annotations: read,
  },
  get_runbook_steps: {
    description: 'Read diagnostic instructions for a chunk_id from search_incidents.',
    schema: z.strictObject({ chunk_id: chunkId }),
    annotations: read,
  },
  propose_ticket_update: {
    description: 'Propose a diagnostic plan for the current ticket based on a runbook chunk_id. Requires human approval. Preview only.',
    schema: z.strictObject({ chunk_id: chunkId, plan: text(600) }),
    annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: false, openWorldHint: false },
  },
};

export function toolDefinitions() {
  return Object.entries(catalog).map(([name, { description, schema, annotations }]) => {
    const inputSchema = z.toJSONSchema(schema, { io: 'input' });
    delete inputSchema.$schema;
    return { name, description, annotations, inputSchema: { ...inputSchema, type: 'object' as const } };
  });
}
