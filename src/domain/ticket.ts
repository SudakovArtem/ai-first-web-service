const whitespaceCharacters = '\\p{White_Space}\\uFEFF';
const whitespace = `[${whitespaceCharacters}]`;

export const TICKET_TEXT_PATTERN = `[^${whitespaceCharacters}]`;

const edgeWhitespace = new RegExp(`^${whitespace}+|(?<=${TICKET_TEXT_PATTERN})${whitespace}+$`, 'gu');

export type NewTicket = {
  title: string;
  description: string;
};

export type Ticket = NewTicket & {
  id: string;
  createdAt: string;
};

export type TicketStatus = {
  id: string;
  status: 'received';
};

export function normalizeTicketText(text: string): string {
  return text.replace(edgeWhitespace, '');
}
