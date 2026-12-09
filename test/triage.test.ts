import assert from 'node:assert/strict';
import { test } from 'node:test';
import { classifyTicket } from '../src/application/classify-ticket.ts';

const ticket = {
  id: '00000000-0000-4000-8000-000000000001',
  createdAt: '2026-12-07T10:00:00.000Z',
  title: 'Settings disappear',
  description: 'Old values return after reloading the page.',
};

test('ticket classification sends only untrusted text to the provider', async () => {
  const fakeClassifier = {
    async classify(input: unknown) {
      assert.deepEqual(input, {
        untrustedTicket: {
          title: 'Settings disappear',
          description: 'Old values return after reloading the page.',
        },
      });
      return { category: 'frontend' };
    },
  };

  assert.deepEqual(await classifyTicket(ticket, fakeClassifier), { category: 'frontend' });
});

test('ticket classification accepts backend and needs-investigation categories', async () => {
  const backendClassifier = { classify: async () => ({ category: 'backend' }) };
  const undecidedClassifier = { classify: async () => ({ category: 'needs-investigation' }) };

  assert.deepEqual(await classifyTicket(ticket, backendClassifier), { category: 'backend' });
  assert.deepEqual(await classifyTicket(ticket, undecidedClassifier), { category: 'needs-investigation' });
});

test('ticket classification rejects invalid provider output', async () => {
  const invalidOutputs = [
    null,
    true,
    [],
    { action: 'unexpected' },
    { category: 'urgent' },
    { category: 'backend', action: 'unexpected' },
  ];

  for (const output of invalidOutputs) {
    const fakeClassifier = { classify: async () => output };

    await assert.rejects(classifyTicket(ticket, fakeClassifier), {
      message: 'Invalid ticket classification',
    });
  }
});
