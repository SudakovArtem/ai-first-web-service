import { randomUUID } from 'node:crypto';
import { PassThrough } from 'node:stream';
import Fastify from 'fastify';
import { classifyTicket, knowledgeScope } from './application/classify-ticket.ts';
import type { RetrieverPort } from './domain/retrieval.ts';
import { type NewTicket, TICKET_TEXT_PATTERN } from './domain/ticket.ts';
import { LLMContractError, LLMUnavailableError, type TriageClassifierPort } from './domain/triage-classifier.ts';
import { createTicketStore } from './infrastructure/ticket-store.ts';
import { guardInput, guardOutput, GuardrailError } from './infrastructure/guardrails.ts';
import { BudgetExceededError } from './infrastructure/llm/cost-control.ts';
import { currentScope, Telemetry, tracedRetriever } from './infrastructure/telemetry.ts';

const newTicketSchema = {
  type: 'object',
  required: ['title', 'description'],
  additionalProperties: false,
  properties: {
    title: { type: 'string', maxLength: 160, pattern: TICKET_TEXT_PATTERN },
    description: { type: 'string', maxLength: 2000, pattern: TICKET_TEXT_PATTERN },
  },
};

const ticketIdSchema = {
  type: 'object',
  properties: {
    id: { type: 'string', format: 'uuid', maxLength: 36 },
  },
};

export function buildApp(
  ticketStore = createTicketStore(), classifier?: TriageClassifierPort, retriever?: RetrieverPort, telemetry = new Telemetry(),
) {
  const app = Fastify({
    genReqId: () => randomUUID(),
    requestIdHeader: false,
    ajv: { customOptions: { coerceTypes: false, removeAdditional: false } },
    bodyLimit: 32 * 1024,
  });

  app.removeContentTypeParser('text/plain');
  app.addHook('onRequest', async (request, reply) => {
    reply.header('X-Trace-Id', request.id);
  });

  app.get('/health', () => ({ status: 'ok' }));
  app.get('/metrics', () => telemetry.metrics());

  app.get('/tickets', () => ({ tickets: ticketStore.list() }));

  app.get<{ Params: { id: string } }>(
    '/tickets/:id/status',
    { schema: { params: ticketIdSchema } },
    async ({ params }, reply) => {
      const status = ticketStore.getStatus(params.id);

      if (!status) {
        return reply.code(404).send({ error: 'Ticket not found' });
      }

      return status;
    },
  );

  app.post<{ Body: NewTicket }>(
    '/tickets',
    { schema: { body: newTicketSchema } },
    async ({ body }, reply) => reply.code(201).send(ticketStore.create(body)),
  );

  app.post<{ Params: { id: string } }>(
    '/tickets/:id/triage',
    { schema: { params: ticketIdSchema } },
    async ({ params, id }, reply) => {
      const ticket = ticketStore.get(params.id);
      if (!ticket) {
        return reply.code(404).send({ error: 'Ticket not found' });
      }
      if (!classifier) {
        return reply.code(503).send({ error: 'Triage is not configured' });
      }

      const stream = new PassThrough();
      const controller = new AbortController();
      stream.once('close', () => controller.abort());
      const write = (event: string, data: object) => {
        if (!controller.signal.aborted) {
          stream.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
        }
      };

      write('started', {});
      void telemetry.run('rag.answer', {
        traceId: id, tenantId: knowledgeScope.tenant_id, input: `${ticket.title}\n${ticket.description}`,
      }, async () => {
        const keys = currentScope()?.apiKeys;
        const safe = { title: guardInput(ticket.title, keys), description: guardInput(ticket.description, keys) };
        const result = await classifyTicket(safe, classifier, {
          retriever: retriever && tracedRetriever(retriever),
          signal: controller.signal,
          onProgress: ({ event, ...data }) => write(event, data),
        });
        guardOutput(result, undefined, keys);
        write('done', result);
      }).catch((error) => {
        const code = error instanceof LLMContractError ? error.code
          : error instanceof GuardrailError ? 'guardrail_blocked'
          : error instanceof BudgetExceededError ? 'budget_exceeded'
          : error instanceof LLMUnavailableError ? 'provider_unavailable' : 'triage_failed';
        write('error', error instanceof LLMUnavailableError ? { code, status: 'degraded' } : { code });
      }).finally(() => stream.end());

      return reply.type('text/event-stream; charset=utf-8').header('Cache-Control', 'no-store').send(stream);
    },
  );

  return app;
}
