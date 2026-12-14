import { mkdir, readdir, readFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import type { SearchFilters } from '../../domain/retrieval.ts';
import { localEmbedding, ollamaEmbedding } from './embeddings.ts';
import { SqliteHybridRetriever } from './sqlite.ts';

export async function openKnowledgeBase(filters: SearchFilters, embedding: 'local' | 'bge-m3', path: string) {
  const files = await readdir('knowledge', { withFileTypes: true });
  const documents = new Map<string, string>();
  for (const file of files) {
    if (file.isFile() && file.name.endsWith('.md')) {
      documents.set(file.name, await readFile(join('knowledge', file.name), 'utf8'));
    }
  }
  if (path !== ':memory:') {
    await mkdir(dirname(path), { recursive: true });
  }
  const retriever = new SqliteHybridRetriever(path, embedding === 'bge-m3' ? ollamaEmbedding : localEmbedding);
  try {
    await retriever.sync(filters, documents);
    return retriever;
  } catch (error) {
    retriever.close();
    throw error;
  }
}
