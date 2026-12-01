import { buildApp } from './app.ts';

const app = buildApp();
const address = await app.listen({
  host: '127.0.0.1',
  port: Number(process.env.PORT ?? 3000),
});

console.log(`Bug Triage API is listening at ${address}`);
