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
