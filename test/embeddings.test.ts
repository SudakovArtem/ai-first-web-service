import assert from 'node:assert/strict';
import { test } from 'node:test';
import { ollamaEmbedding } from '../src/infrastructure/retrieval/embeddings.ts';

test('Ollama receives the input without chat credentials and returns a single 1024-dimensional vector', async (t) => {
  const vector = Array(1024).fill(0.25);
  t.mock.method(globalThis, 'fetch', async (url: string, init: RequestInit) => {
    assert.equal(url, 'http://127.0.0.1:11434/api/embed');
    assert.equal(init.redirect, 'error');
    assert.equal(init.credentials, 'omit');
    assert.equal(new Headers(init.headers).has('authorization'), false);
    assert.deepEqual(JSON.parse(String(init.body)), { model: 'bge-m3', input: 'ERR_POOL_429', truncate: false });
    assert.ok(init.signal);
    return Response.json({ embeddings: [vector] });
  });
  assert.deepEqual(await ollamaEmbedding.embed('ERR_POOL_429', new AbortController().signal), vector);
});

test('Ollama rejects HTTP errors, malformed responses, wrong dimensions and oversized valid JSON', async (t) => {
  const responses = [
    new Response('unavailable', { status: 503 }),
    new Response('{'),
    Response.json({ embeddings: [[1, 2]] }),
    Response.json({ embeddings: [Array(1024).fill(1)], padding: 'x'.repeat(128 * 1024) }),
  ];
  t.mock.method(globalThis, 'fetch', async () => responses.shift());
  await assert.rejects(ollamaEmbedding.embed('ticket'), { name: 'LLMUnavailableError' });
  while (responses.length) {
    await assert.rejects(ollamaEmbedding.embed('ticket'), { code: 'invalid_output' });
  }
});
