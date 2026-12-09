import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createTicketStore } from '../src/infrastructure/ticket-store.ts';

test('ticket storage trims Unicode whitespace at the edges of text', () => {
  const store = createTicketStore();

  const ticket = store.create({
    title: '\u0085 Settings disappear \u0085',
    description: '\u00a0Old values return.\u0085\u3000',
  });

  assert.equal(ticket.title, 'Settings disappear');
  assert.equal(ticket.description, 'Old values return.');
});

test('ticket storage keeps its contents when returned tickets are changed', () => {
  const store = createTicketStore();
  const created = store.create({ title: 'Settings disappear', description: 'Old values return.' });
  const saved = { ...created };
  const second = store.create({ title: 'Page is blank', description: 'No content appears.' });

  created.id = 'changed';
  created.title = 'changed';
  const listed = store.list();
  listed[0].description = 'changed';
  listed.reverse();

  assert.deepEqual(store.list(), [saved, second]);
  assert.deepEqual(store.getStatus(saved.id), { id: saved.id, status: 'received' });
  assert.equal(store.getStatus(created.id), undefined);
});
