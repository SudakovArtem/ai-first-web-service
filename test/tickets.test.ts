import assert from 'node:assert/strict';
import { test } from 'node:test';
import { buildApp } from '../src/app.ts';

test('POST /tickets creates a ticket that GET /tickets returns', async (t) => {
  const app = buildApp();
  t.after(() => app.close());

  const created = await app.inject({
    method: 'POST',
    url: '/tickets',
    payload: {
      title: ' Saved settings disappear ',
      description: ' Old values are displayed after reloading the page. ',
    },
  });

  assert.equal(created.statusCode, 201);
  const ticket = created.json();
  assert.equal(ticket.title, 'Saved settings disappear');
  assert.equal(ticket.description, 'Old values are displayed after reloading the page.');
  assert.ok(ticket.id);
  assert.ok(ticket.createdAt);

  const list = await app.inject({ method: 'GET', url: '/tickets' });

  assert.equal(list.statusCode, 200);
  assert.deepEqual(list.json(), { tickets: [ticket] });
});

test('POST /tickets rejects an invalid ticket without storing it', async (t) => {
  const app = buildApp();
  t.after(() => app.close());

  const response = await app.inject({
    method: 'POST',
    url: '/tickets',
    payload: { title: '   ', description: 'Old values are displayed after reloading.' },
  });

  assert.equal(response.statusCode, 400);

  const list = await app.inject({ method: 'GET', url: '/tickets' });

  assert.equal(list.statusCode, 200);
  assert.deepEqual(list.json(), { tickets: [] });
});

test('GET /tickets/:id/status reports that a stored ticket was received', async (t) => {
  const app = buildApp();
  t.after(() => app.close());

  const created = await app.inject({
    method: 'POST',
    url: '/tickets',
    payload: {
      title: 'Settings do not persist',
      description: 'The previous settings return after reloading the page.',
    },
  });
  assert.equal(created.statusCode, 201);
  const { id } = created.json();

  const response = await app.inject({ method: 'GET', url: `/tickets/${id}/status` });

  assert.equal(response.statusCode, 200);
  assert.deepEqual(response.json(), { id, status: 'received' });
});

test('GET /tickets/:id/status returns 404 for an unknown UUID', async (t) => {
  const app = buildApp();
  t.after(() => app.close());

  const response = await app.inject({
    method: 'GET',
    url: '/tickets/00000000-0000-4000-8000-000000000001/status',
  });

  assert.equal(response.statusCode, 404);
  assert.deepEqual(response.json(), { error: 'Ticket not found' });
});

test('GET /tickets/:id/status rejects an invalid UUID', async (t) => {
  const app = buildApp();
  t.after(() => app.close());

  const response = await app.inject({ method: 'GET', url: '/tickets/not-a-uuid/status' });

  assert.equal(response.statusCode, 400);
});
