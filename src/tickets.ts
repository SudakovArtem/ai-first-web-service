import { randomUUID } from 'node:crypto';

export type NewTicket = {
  title: string;
  description: string;
};

type Ticket = NewTicket & {
  id: string;
  createdAt: string;
};

type TicketStatus = {
  id: string;
  status: 'received';
};

export function createTicketStore() {
  const tickets = new Map<string, Ticket>();

  return {
    create(input: NewTicket): Ticket {
      const ticket: Ticket = {
        id: randomUUID(),
        title: input.title.trim(),
        description: input.description.trim(),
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
