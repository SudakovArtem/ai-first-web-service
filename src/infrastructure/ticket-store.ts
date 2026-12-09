import { randomUUID } from 'node:crypto';
import { type NewTicket, normalizeTicketText, type Ticket, type TicketStatus } from '../domain/ticket.ts';

export function createTicketStore(tickets = new Map<string, Ticket>()) {
  function get(id: string): Ticket | undefined {
    const ticket = tickets.get(id.toLowerCase());
    return ticket ? { ...ticket } : undefined;
  }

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

    get,

    getStatus(id: string): TicketStatus | undefined {
      const ticket = get(id);

      if (!ticket) {
        return undefined;
      }

      return { id: ticket.id, status: 'received' };
    },
  };
}
