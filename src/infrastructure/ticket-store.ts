import { randomUUID } from 'node:crypto';
import { type NewTicket, normalizeTicketText, type Ticket, type TicketStatus } from '../domain/ticket.ts';

export function createTicketStore(tickets = new Map<string, Ticket>()) {
  return {
    create(input: NewTicket): Ticket {
      const ticket: Ticket = {
        id: randomUUID(),
        title: normalizeTicketText(input.title),
        description: normalizeTicketText(input.description),
        createdAt: new Date().toISOString(),
      };

      tickets.set(ticket.id, ticket);

      return { ...ticket };
    },

    list(): Ticket[] {
      return Array.from(tickets.values(), (ticket) => ({ ...ticket }));
    },

    getStatus(id: string): TicketStatus | undefined {
      const ticket = tickets.get(id.toLowerCase());

      if (!ticket) {
        return undefined;
      }

      return { id: ticket.id, status: 'received' };
    },
  };
}
