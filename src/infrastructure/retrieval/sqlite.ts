import { createHash } from 'node:crypto';
import { DatabaseSync, type SQLOutputValue } from 'node:sqlite';
import { isDeepStrictEqual } from 'node:util';
import type { EmbeddingPort, RetrievedChunk, RetrieverPort, SearchFilters, SearchQuery } from '../../domain/retrieval.ts';
import { chunkMarkdown } from './chunking.ts';

const schema = `
  CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    tenant_id TEXT NOT NULL, service_name TEXT NOT NULL,
    doc_id TEXT NOT NULL, content_hash TEXT NOT NULL, chunk_id TEXT NOT NULL,
    content TEXT NOT NULL, embedding BLOB NOT NULL,
    embedding_model TEXT NOT NULL, embedding_dim INTEGER NOT NULL,
    UNIQUE (tenant_id, service_name, chunk_id)
  );
  CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(content, tokenize = "unicode61 tokenchars '_'");
  CREATE TRIGGER IF NOT EXISTS insert_fts AFTER INSERT ON chunks BEGIN
    INSERT INTO chunk_fts(rowid, content) VALUES (new.id, new.content);
  END;
  CREATE TRIGGER IF NOT EXISTS delete_fts AFTER DELETE ON chunks BEGIN
    DELETE FROM chunk_fts WHERE rowid = old.id;
  END;
`;

function normalize(values: number[], dimensions: number) {
  const norm = Math.sqrt(values.reduce((sum, value) => sum + value * value, 0));
  if (values.length !== dimensions || !Number.isFinite(norm) || norm === 0) {
    throw new Error('Invalid embedding');
  }
  return new Uint8Array(Float32Array.from(values, (value) => value / norm).buffer);
}

function cosine(left: SQLOutputValue, right: SQLOutputValue) {
  if (!(left instanceof Uint8Array) || !(right instanceof Uint8Array) || left.byteLength !== right.byteLength) {
    throw new Error('Incompatible vectors');
  }
  const a = new Float32Array(left.buffer, left.byteOffset, left.byteLength / 4);
  const b = new Float32Array(right.buffer, right.byteOffset, right.byteLength / 4);
  let score = 0;
  for (let i = 0; i < a.length; i++) {
    score += a[i] * b[i];
  }
  return score;
}

const stopWords = new Set(['в', 'на', 'и', 'с', 'к', 'из', 'что', 'не', 'при', 'но', 'после', 'the', 'a', 'an', 'in', 'on', 'and', 'or']);

function ftsQuery(text: string) {
  const words = text.toLowerCase().match(/[\p{L}\p{N}_]+/gu) ?? [];
  const terms = [...new Set(words)].filter((word) => !stopWords.has(word));
  const identifiers = terms.filter((word) => /[_0-9]/.test(word));
  return [...new Set([...identifiers, ...terms])].slice(0, 64).map((word) => `"${word}"`).join(' OR ');
}

export function reciprocalRankFusion(...channels: string[][]) {
  const scores = new Map<string, number>();
  for (const channel of channels) {
    channel.forEach((id, index) => {
      scores.set(id, (scores.get(id) ?? 0) + 1 / (60 + index + 1));
    });
  }
  return [...scores].sort((a, b) => b[1] - a[1]);
}

export class SqliteHybridRetriever implements RetrieverPort {
  readonly #db: DatabaseSync;
  readonly #embeddings: EmbeddingPort;

  constructor(path: string, embeddings: EmbeddingPort) {
    this.#embeddings = embeddings;
    this.#db = new DatabaseSync(path);
    this.#db.exec(schema);
    this.#db.function('cosine', { deterministic: true }, cosine);
  }

  close() {
    this.#db.close();
  }

  readChunk({ tenant_id, service_name }: SearchFilters, chunkId: string) {
    const row = this.#db.prepare(`
      SELECT doc_id, content FROM chunks
      WHERE tenant_id = ? AND service_name = ? AND chunk_id = ?
    `).get(tenant_id, service_name, chunkId);
    return row && { chunk_id: chunkId, doc_id: String(row.doc_id), content: String(row.content) };
  }

  stats({ tenant_id, service_name }: SearchFilters) {
    return this.#db.prepare(`
      SELECT count(DISTINCT doc_id) AS documents, count(*) AS chunks FROM chunks
      WHERE tenant_id = ? AND service_name = ?
    `).get(tenant_id, service_name);
  }

  async #prepareChanges(service: string, documents: ReadonlyMap<string, string>, previous: Record<string, SQLOutputValue>[]) {
    const { model, dimensions } = this.#embeddings;
    const stale = new Map(previous.map((row) => [String(row.doc_id), row]));
    const pending = [];
    for (const [docId, markdown] of documents) {
      const hash = createHash('sha256').update(markdown).digest('hex');
      const old = stale.get(docId);
      if (old?.content_hash === hash && old.embedding_model === model && old.embedding_dim === dimensions) {
        stale.delete(docId);
        continue;
      }
      for (const [index, content] of chunkMarkdown(docId, service, markdown).entries()) {
        const chunkId = `${docId}:${hash.slice(0, 12)}:${index + 1}`;
        const vector = normalize(await this.#embeddings.embed(content), dimensions);
        pending.push({ docId, hash, chunkId, content, vector });
      }
    }
    return { stale, pending };
  }

  async sync({ tenant_id, service_name }: SearchFilters, documents: ReadonlyMap<string, string>) {
    const snapshot = this.#db.prepare(`
      SELECT DISTINCT doc_id, content_hash, embedding_model, embedding_dim FROM chunks
      WHERE tenant_id = ? AND service_name = ? ORDER BY doc_id
    `);
    const previous = snapshot.all(tenant_id, service_name);
    const { stale, pending } = await this.#prepareChanges(service_name, documents, previous);
    if (!stale.size && !pending.length) {
      return;
    }

    const { model, dimensions } = this.#embeddings;
    const remove = this.#db.prepare('DELETE FROM chunks WHERE tenant_id = ? AND service_name = ? AND doc_id = ?');
    const insert = this.#db.prepare(`
      INSERT INTO chunks(tenant_id, service_name, doc_id, content_hash, chunk_id, content, embedding, embedding_model, embedding_dim)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);
    this.#db.exec('BEGIN IMMEDIATE');
    try {
      if (!isDeepStrictEqual(previous, snapshot.all(tenant_id, service_name))) {
        throw new Error('Knowledge index changed during sync');
      }
      for (const id of stale.keys()) {
        remove.run(tenant_id, service_name, id);
      }
      for (const row of pending) {
        insert.run(tenant_id, service_name, row.docId, row.hash, row.chunkId, row.content, row.vector, model, dimensions);
      }
      this.#db.exec('COMMIT');
    } catch (error) {
      this.#db.exec('ROLLBACK');
      throw error;
    }
  }

  async retrieve({ text, filters, top_k }: SearchQuery, signal?: AbortSignal): Promise<RetrievedChunk[]> {
    signal?.throwIfAborted();
    if (!text.trim() || !Number.isSafeInteger(top_k) || top_k < 1) {
      return [];
    }
    const { model, dimensions } = this.#embeddings;
    const vector = normalize(await this.#embeddings.embed(text, signal), dimensions);
    signal?.throwIfAborted();
    const scope = [filters.tenant_id, filters.service_name, model, dimensions];
    const limit = Math.max(20, top_k);
    const match = ftsQuery(text);
    const lexical = match ? this.#db.prepare(`
      SELECT c.chunk_id, c.doc_id, c.content FROM chunk_fts JOIN chunks c ON c.id = chunk_fts.rowid
      WHERE tenant_id = ? AND service_name = ? AND embedding_model = ? AND embedding_dim = ?
        AND chunk_fts MATCH ?
      ORDER BY bm25(chunk_fts), c.chunk_id LIMIT ?
    `).all(...scope, match, limit) : [];
    const dense = this.#db.prepare(`
      WITH scoped AS MATERIALIZED (
        SELECT id, cosine(embedding, ?) AS similarity FROM chunks
        WHERE tenant_id = ? AND service_name = ? AND embedding_model = ? AND embedding_dim = ?
      )
      SELECT chunk_id, doc_id, content FROM scoped JOIN chunks USING (id)
      WHERE similarity >= 0.25
      ORDER BY similarity DESC, chunk_id LIMIT ?
    `).all(vector, ...scope, limit);
    const ranked = reciprocalRankFusion(
      lexical.map((row) => String(row.chunk_id)),
      dense.map((row) => String(row.chunk_id)),
    );
    const candidates = new Map([...lexical, ...dense].map((row) => [String(row.chunk_id), row]));
    return ranked.slice(0, top_k).map(([chunk_id, score]) => {
      const row = candidates.get(chunk_id);
      if (!row) {
        throw new Error('Missing indexed chunk');
      }
      return { chunk_id, score, doc_id: String(row.doc_id), content: String(row.content), metadata: filters };
    });
  }
}
