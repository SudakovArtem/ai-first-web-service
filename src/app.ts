import Fastify from 'fastify';
import { type NewTicket, TICKET_TEXT_PATTERN } from './domain/ticket.ts';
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

export function buildApp(ticketStore = createTicketStore()) {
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

  return app;
}
