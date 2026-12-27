import { buildApp } from './app.ts';
import { knowledgeScope } from './application/classify-ticket.ts';
import { embeddingModel, loadConfig, providerKeys } from './infrastructure/config.ts';
import { createChatClient } from './infrastructure/llm/chat-client.ts';
import { createTriageClassifier } from './infrastructure/llm/triage-classifier.ts';
import { openKnowledgeBase } from './infrastructure/retrieval/knowledge-base.ts';
import { Telemetry } from './infrastructure/telemetry.ts';

const { port, llm } = loadConfig();
const classifier = llm ? createTriageClassifier(createChatClient(llm)) : undefined;
const retriever = llm ? await openKnowledgeBase(knowledgeScope, embeddingModel(), '.data/triage.sqlite') : undefined;
const telemetry = new Telemetry(undefined, process.env.TRACE_CONTENT_ENABLED === 'true', providerKeys(llm));
const app = buildApp(undefined, classifier, retriever, telemetry);
app.addHook('onClose', async () => retriever?.close());
const address = await app.listen({
  host: '127.0.0.1',
  port,
});

console.log(`Bug Triage API is listening at ${address}`);
