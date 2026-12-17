import { PassThrough } from 'node:stream';
import Fastify from 'fastify';
import { classifyTicket } from './application/classify-ticket.ts';
import type { RetrieverPort } from './domain/retrieval.ts';
import { type NewTicket, TICKET_TEXT_PATTERN } from './domain/ticket.ts';
import { LLMContractError, LLMUnavailableError, type TriageClassifierPort } from './domain/triage-classifier.ts';
import { createTicketStore } from './infrastructure/ticket-store.ts';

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

export function buildApp(ticketStore = createTicketStore(), classifier?: TriageClassifierPort, retriever?: RetrieverPort) {
  const app = Fastify({
    ajv: { customOptions: { coerceTypes: false, removeAdditional: false } },
    bodyLimit: 32 * 1024,
  });

  app.removeContentTypeParser('text/plain');

  app.get('/health', () => ({ status: 'ok' }));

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
    async ({ params }, reply) => {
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
      void (async () => {
        try {
          const result = await classifyTicket(ticket, classifier, {
            retriever,
            signal: controller.signal,
            onProgress: ({ event, ...data }) => write(event, data),
          });
          write('done', result);
        } catch (error) {
          const code = error instanceof LLMContractError ? error.code
            : error instanceof LLMUnavailableError ? 'provider_unavailable' : 'triage_failed';
          write('error', { code });
        } finally {
          stream.end();
        }
      })();

      return reply.type('text/event-stream; charset=utf-8').header('Cache-Control', 'no-store').send(stream);
    },
  );

  return app;
}
