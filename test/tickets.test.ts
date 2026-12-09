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
  assert.match(ticket.id, /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/);
  assert.equal(new Date(ticket.createdAt).toISOString(), ticket.createdAt);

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

test('POST /tickets rejects a title made of NEL and a space', async (t) => {
  const app = buildApp();
  t.after(() => app.close());

  const response = await app.inject({
    method: 'POST',
    url: '/tickets',
    payload: { title: '\u0085 ', description: 'Old values return after reloading.' },
  });

  assert.equal(response.statusCode, 400);
});

for (const [field, limit] of [['title', 160], ['description', 2000]] as const) {
  test(`POST /tickets accepts ${field} at ${limit} Unicode code points and rejects one more`, async (t) => {
    const app = buildApp();
    t.after(() => app.close());

    const atLimit = '🧪'.repeat(limit);
    const payload = { title: 'Settings disappear', description: 'Old values return.', [field]: atLimit };
    const accepted = await app.inject({ method: 'POST', url: '/tickets', payload });
    const rejected = await app.inject({
      method: 'POST',
      url: '/tickets',
      payload: { ...payload, [field]: `${atLimit} ` },
    });

    assert.equal(accepted.statusCode, 201);
    assert.equal(accepted.json()[field], atLimit);
    assert.equal(rejected.statusCode, 400);
  });
}

test('POST /tickets rejects missing, extra, and non-string fields', async (t) => {
  const app = buildApp();
  t.after(() => app.close());
  const title = 'Settings disappear';
  const description = 'Old values return.';

  const cases = [
    { name: 'missing title', payload: { description } },
    { name: 'missing description', payload: { title } },
    { name: 'extra field', payload: { title, description, priority: 'high' } },
    { name: 'numeric title', payload: { title: 42, description } },
    { name: 'numeric description', payload: { title, description: 42 } },
  ];

  for (const { name, payload } of cases) {
    const response = await app.inject({ method: 'POST', url: '/tickets', payload });
    assert.equal(response.statusCode, 400, name);
  }

  const list = await app.inject({ method: 'GET', url: '/tickets' });
  assert.deepEqual(list.json(), { tickets: [] });
});

test('POST /tickets rejects text/plain', async (t) => {
  const app = buildApp();
  t.after(() => app.close());

  const response = await app.inject({
    method: 'POST',
    url: '/tickets',
    headers: { 'content-type': 'text/plain' },
    payload: 'Settings disappear after reloading.',
  });

  assert.equal(response.statusCode, 415);
});

test('POST /tickets rejects a body over 32 KiB before saving a ticket', async (t) => {
  const app = buildApp();
  t.after(() => app.close());

  const ticket = JSON.stringify({ title: 'Settings disappear', description: 'Old values return.' });
  const response = await app.inject({
    method: 'POST',
    url: '/tickets',
    headers: { 'content-type': 'application/json' },
    payload: ticket.padEnd(32 * 1024 + 1),
  });

  assert.equal(response.statusCode, 413);
  const list = await app.inject({ method: 'GET', url: '/tickets' });
  assert.deepEqual(list.json(), { tickets: [] });
});

test('GET /tickets/:id/status reports that a stored ticket was received regardless of UUID casing', async (t) => {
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

  for (const requestedId of [id, id.toUpperCase()]) {
    const response = await app.inject({ method: 'GET', url: `/tickets/${requestedId}/status` });
    assert.equal(response.statusCode, 200);
    assert.deepEqual(response.json(), { id, status: 'received' });
  }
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
