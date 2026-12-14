import { knowledgeScope } from './application/classify-ticket.ts';
import { embeddingModel } from './infrastructure/config.ts';
import { openKnowledgeBase } from './infrastructure/retrieval/knowledge-base.ts';

const text = process.argv.slice(2).join(' ').trim();
if (!text) {
  throw new Error('Usage: npm run search -- "ERR_POOL_429"');
}
const retriever = await openKnowledgeBase(knowledgeScope, embeddingModel(), ':memory:');
try {
  const chunks = await retriever.retrieve({ text, filters: knowledgeScope, top_k: 3 });
  console.log(JSON.stringify(chunks, null, 2));
} finally {
  retriever.close();
}
