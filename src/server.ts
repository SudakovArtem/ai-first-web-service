import { buildApp } from './app.ts';
import { knowledgeScope } from './application/classify-ticket.ts';
import { embeddingModel, loadConfig } from './infrastructure/config.ts';
import { createChatClient } from './infrastructure/llm/chat-client.ts';
import { createTriageClassifier } from './infrastructure/llm/triage-classifier.ts';
import { openKnowledgeBase } from './infrastructure/retrieval/knowledge-base.ts';

const { port, llm } = loadConfig();
const classifier = llm ? createTriageClassifier(createChatClient(llm)) : undefined;
const retriever = llm ? await openKnowledgeBase(knowledgeScope, embeddingModel(), '.data/triage.sqlite') : undefined;
const app = buildApp(undefined, classifier, retriever);
app.addHook('onClose', async () => retriever?.close());
const address = await app.listen({
  host: '127.0.0.1',
  port,
});

console.log(`Bug Triage API is listening at ${address}`);
