import assert from 'node:assert/strict';
import { test } from 'node:test';
import fc from 'fast-check';
import { buildApp } from '../src/app.ts';
import type { Ticket } from '../src/domain/ticket.ts';
import { createTicketStore } from '../src/infrastructure/ticket-store.ts';

const whitespaceCharacters = [
  '\t',
  '\n',
  '\v',
  '\f',
  '\r',
  ' ',
  '\u0085',
  '\u00a0',
  '\u1680',
  '\u2000',
  '\u2001',
  '\u2002',
  '\u2003',
  '\u2004',
  '\u2005',
  '\u2006',
  '\u2007',
  '\u2008',
  '\u2009',
  '\u200a',
  '\u2028',
  '\u2029',
  '\u202f',
  '\u205f',
  '\u3000',
  '\ufeff',
] as const;
const whitespace = fc.constantFrom(...whitespaceCharacters);
const padding = fc.string({ unit: whitespace, maxLength: 8 });
const unicodeText = fc.string({ unit: 'binary', maxLength: 40 }).map((text) => `[${text}]`);

test('POST /tickets rejects fields made entirely of Unicode whitespace', async (t) => {
  const app = buildApp();
  t.after(() => app.close());

  await fc.assert(
    fc.asyncProperty(
      fc.constantFrom('title', 'description'),
      fc.string({ unit: whitespace, minLength: 1, maxLength: 24 }),
      async (field, blankText) => {
        const response = await app.inject({
          method: 'POST',
          url: '/tickets',
          payload: { title: 'Settings disappear', description: 'Old values return.', [field]: blankText },
        });

        assert.equal(response.statusCode, 400);
      },
    ),
    { numRuns: 200, examples: whitespaceCharacters.map((character) => ['title', character]) },
  );

  const list = await app.inject({ method: 'GET', url: '/tickets' });
  assert.deepEqual(list.json(), { tickets: [] });
});

test('tickets preserve Unicode text between the first and last non-whitespace characters', async (t) => {
  const tickets = new Map<string, Ticket>();
  const app = buildApp(createTicketStore(tickets));
  t.after(() => app.close());

  await fc.assert(
    fc.asyncProperty(
      fc.record({ title: unicodeText, description: unicodeText }),
      padding,
      padding,
      async (expectedText, leading, trailing) => {
        tickets.clear();
        const created = await app.inject({
          method: 'POST',
          url: '/tickets',
          headers: { 'content-type': 'application/json' },
          payload: JSON.stringify({
            title: `${leading}${expectedText.title}${trailing}`,
            description: `${leading}${expectedText.description}${trailing}`,
          }),
        });

        assert.equal(created.statusCode, 201);
        const ticket = created.json();
        const expected = { ...expectedText, id: ticket.id, createdAt: ticket.createdAt };
        assert.deepEqual(ticket, expected);

        const list = await app.inject({ method: 'GET', url: '/tickets' });
        assert.equal(list.statusCode, 200);
        assert.deepEqual(list.json(), { tickets: [expected] });
      },
    ),
    {
      numRuns: 200,
      examples: [[{ title: '[Settings\nreset]', description: '[Values\u0085return]' }, '\u0085', '\ufeff']],
    },
  );
});
