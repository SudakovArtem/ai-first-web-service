import { buildApp } from './app.ts';
import { loadConfig } from './infrastructure/config.ts';
import { createChatClient } from './infrastructure/llm/chat-client.ts';
import { createTriageClassifier } from './infrastructure/llm/triage-classifier.ts';

const { port, llm } = loadConfig();
const classifier = llm ? createTriageClassifier(createChatClient(llm)) : undefined;
const app = buildApp(undefined, classifier);
const address = await app.listen({
  host: '127.0.0.1',
  port,
});

console.log(`Bug Triage API is listening at ${address}`);
