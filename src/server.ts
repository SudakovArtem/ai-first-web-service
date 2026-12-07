import { buildApp } from './app.ts';
import { loadConfig } from './infrastructure/config.ts';

const { port } = loadConfig();
const app = buildApp();
const address = await app.listen({
  host: '127.0.0.1',
  port,
});

console.log(`Bug Triage API is listening at ${address}`);
