import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { EmbeddingPort } from '../src/domain/retrieval.ts';
import { chunkMarkdown } from '../src/infrastructure/retrieval/chunking.ts';
import { localEmbedding } from '../src/infrastructure/retrieval/embeddings.ts';
import { openKnowledgeBase } from '../src/infrastructure/retrieval/knowledge-base.ts';
import { reciprocalRankFusion, SqliteHybridRetriever } from '../src/infrastructure/retrieval/sqlite.ts';

const filters = { tenant_id: 'A', service_name: 'web' };
const query = { text: 'ERR_POOL_429', top_k: 3, filters };

const embeddings: EmbeddingPort = {
  model: 'fake',
  dimensions: 2,
  async embed(text) {
    if (text.includes('orthogonal')) {
      return [0, 1];
    }
    return text.includes('relevant') ? [3, 4] : [1, 0];
  },
};

test('RRF uses one-based positions and rewards agreement between channels', () => {
  assert.deepEqual(reciprocalRankFusion(['lexical', 'both'], ['both', 'dense']), [
    ['both', 1 / 62 + 1 / 61],
    ['lexical', 1 / 61],
    ['dense', 1 / 62],
  ]);
});

test('headings keep their parents, and long sections overlap without losing the tail', () => {
  const [first, second, third] = chunkMarkdown('doc', 'web',
    `# A\r\n## B\r\n### C\r\n${'x'.repeat(1400)}${'y'.repeat(200)}end\n## D\nlast`);
  assert.match(first, /Section: A > B > C/);
  assert.equal(first.slice(-200), 'y'.repeat(200));
  assert.equal(second.split('\n')[1], `${'y'.repeat(200)}end`);
  assert.equal(third, '[Doc: doc | Section: A > D | Service: web]\nlast');
  const unicode = chunkMarkdown('doc', 'web', `x${'🔧'.repeat(1600)}`);
  assert.ok(unicode.every((part) => part.isWellFormed()));
  const [bounded] = chunkMarkdown('doc', 'web', `# ${'x'.repeat(159)}🔧${'x'.repeat(2000)}\nbody`);
  assert.equal(bounded, `[Doc: doc | Section: ${'x'.repeat(159)} | Service: web]\nbody`);
});

test('each channel filters tenant and service before its candidate limit', async (t) => {
  const db = new SqliteHybridRetriever(':memory:', embeddings);
  t.after(() => db.close());
  const outsiders = new Map(Array.from({ length: 30 }, (_, index) =>
    [`private-${index}`, 'ERR_POOL_429 ERR_POOL_429 ERR_POOL_429'] as const));
  await db.sync({ ...filters, tenant_id: 'B' }, outsiders);
  await db.sync({ ...filters, service_name: 'admin' }, outsiders);
  await db.sync(filters, new Map([['allowed', 'relevant incident ERR_POOL_429 with slow requests']]));
  const results = await db.retrieve({ ...query, top_k: 1 });
  assert.deepEqual(results.map(({ doc_id, score, metadata }) => ({ doc_id, score, metadata })), [
    { doc_id: 'allowed', score: 2 / 61, metadata: filters },
  ]);
  assert.deepEqual(await db.retrieve({ ...query, filters: { ...filters, tenant_id: 'C' } }), []);
});

test('FTS treats punctuation and operators as data, and cosine finds a lexical miss', async (t) => {
  const db = new SqliteHybridRetriever(':memory:', embeddings);
  t.after(() => db.close());
  await db.sync(filters, new Map([
    ['lexical', 'orthogonal ERR_POOL_429'],
    ['dense', 'relevant connection exhaustion'],
    ['other', 'orthogonal ERR_POOL_500'],
  ]));
  const results = await db.retrieve({ ...query, text: '"ERR_POOL_429": -(AND OR) *' });
  assert.deepEqual(results.map(({ doc_id }) => doc_id).sort(), ['dense', 'lexical']);
  assert.deepEqual(results.map(({ score }) => score), [1 / 61, 1 / 61]);
});

test('sync skips unchanged documents and replaces or removes both channels atomically', async (t) => {
  const embed = t.mock.fn(embeddings.embed);
  const db = new SqliteHybridRetriever(':memory:', { ...embeddings, embed });
  t.after(() => db.close());
  const initial = new Map([['guide', '# One\nERR_POOL_429\n## Two\nother']]);
  await db.sync(filters, initial);
  await db.sync(filters, initial);
  assert.equal(embed.mock.callCount(), 2);
  const original = await db.retrieve(query);
  assert.equal(original.length, 2);
  assert.equal(original[0].score, 2 / 61);

  embed.mock.mockImplementationOnce(async () => [0, 0]);
  const changed = new Map([['guide', 'orthogonal ERR_NEW']]);
  await assert.rejects(db.sync(filters, changed), /Invalid embedding/);
  assert.deepEqual(await db.retrieve(query), original);
  await db.sync(filters, changed);
  assert.deepEqual(await db.retrieve(query), []);
  const updated = await db.retrieve({ ...query, text: 'ERR_NEW' });
  assert.equal(updated.length, 1);
  assert.notEqual(updated[0].chunk_id, original[0].chunk_id);
  await db.sync(filters, new Map());
  assert.deepEqual(await db.retrieve({ ...query, text: 'orthogonal ERR_NEW' }), []);
});

test('local embeddings match a paraphrase without an exact token match', async (t) => {
  const db = new SqliteHybridRetriever(':memory:', localEmbedding);
  t.after(() => db.close());
  await db.sync(filters, new Map([['guide', 'Подключения исчерпаны']]));
  const results = await db.retrieve({ ...query, text: 'connection exhausted' });
  assert.equal(results[0]?.doc_id, 'guide');
  assert.equal(results[0].score, 1 / 61);
});

test('the example corpus keeps late error codes searchable and ignores matches on prepositions alone', async (t) => {
  const db = await openKnowledgeBase(filters, 'local', ':memory:');
  t.after(() => db.close());
  const prefix = Array.from({ length: 70 }, (_, i) => String.fromCharCode(0x4e00 + i)).join(' ');
  const [incident] = await db.retrieve({ ...query, text: `${prefix} ERR_POOL_429` });
  assert.match(incident.content, /ERR_POOL_429/);
  assert.deepEqual(await db.retrieve({ ...query, text: 'Файл не скачивается в Safari' }), []);
});

test('a late index writer cannot restore an older revision after another commit', async (t) => {
  const wait = Promise.withResolvers<void>();
  const db = new SqliteHybridRetriever(':memory:', {
    ...embeddings,
    async embed(text) {
      if (text.includes('OLD_RULE')) {
        await wait.promise;
      }
      return embeddings.embed(text);
    },
  });
  t.after(() => db.close());
  const update = (content: string) => db.sync(filters, new Map([['guide', content]]));
  const pending = update('OLD_RULE');
  await update('CURRENT_RULE');
  wait.resolve();
  await assert.rejects(pending, /changed during sync/);
  const results = await db.retrieve({ ...query, text: 'OLD_RULE CURRENT_RULE' });
  assert.equal(results.length, 1);
  assert.match(results[0].content, /CURRENT_RULE/);
  await update('FINAL_RULE');
  assert.match((await db.retrieve(query))[0].content, /FINAL_RULE/);
});

test('top_k limits the fused results and invalid queries do not request embeddings', async (t) => {
  const embed = t.mock.fn(embeddings.embed);
  const db = new SqliteHybridRetriever(':memory:', { ...embeddings, embed });
  t.after(() => db.close());
  for (const top_k of [0, -1, 1.5]) {
    assert.deepEqual(await db.retrieve({ ...query, top_k }), []);
  }
  assert.deepEqual(await db.retrieve({ ...query, text: '  ' }), []);
  await assert.rejects(db.retrieve(query, AbortSignal.abort()), { name: 'AbortError' });
  assert.equal(embed.mock.callCount(), 0);
  await db.sync(filters, new Map([['first', 'ERR_POOL_429'], ['second', 'relevant'], ['last', 'orthogonal ERR_POOL_429']]));
  const results = await db.retrieve({ ...query, top_k: 1 });
  assert.deepEqual(results.map(({ doc_id }) => doc_id), ['first']);
});

test('changing the embedding model or dimensions invalidates unchanged Markdown', async (t) => {
  const provider = {
    model: 'first',
    dimensions: 2,
    async embed() { return Array(provider.dimensions).fill(1); },
  };
  const db = new SqliteHybridRetriever(':memory:', provider);
  t.after(() => db.close());
  const documents = new Map([['guide', 'ERR_POOL_429']]);
  await db.sync(filters, documents);
  for (const change of [{ model: 'second' }, { dimensions: 3 }]) {
    Object.assign(provider, change);
    assert.deepEqual(await db.retrieve(query), []);
    await db.sync(filters, documents);
    assert.deepEqual((await db.retrieve(query)).map(({ score }) => score), [2 / 61]);
  }
});
