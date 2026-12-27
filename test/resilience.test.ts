import assert from 'node:assert/strict';
import { test } from 'node:test';
import { agentRequestLimit, type LlmConfig, loadConfig } from '../src/infrastructure/config.ts';
import { createMeteredChatClient, HttpStatusError } from '../src/infrastructure/llm/chat-client.ts';
import { BudgetExceededError } from '../src/infrastructure/llm/cost-control.ts';
import { Telemetry, type Trace } from '../src/infrastructure/telemetry.ts';

const primary = 'openai/gpt-oss-120b';
const secondary = 'openai/gpt-oss-20b';
const { llm: config } = loadConfig({
  LLM_BASE_URL: 'https://api.groq.com/openai/v1', LLM_MODEL: primary,
  LLM_FALLBACK_MODEL: secondary, LLM_TIMEOUT_SECONDS: '2',
});
assert.ok(config);
const request = { messages: [{ role: 'user' as const, content: 'Synthetic incident' }] };
const response = {
  choices: [{ finish_reason: 'stop', message: { content: 'READY' } }],
  usage: { prompt_tokens: 100, completion_tokens: 10, prompt_tokens_details: { cached_tokens: 50 } },
};
const tick = () => new Promise((resolve) => setImmediate(resolve));

test('each generation records actual token charges and exporter failures do not affect the answer', async () => {
  const traces: Trace[] = [];
  const telemetry = new Telemetry((trace) => { traces.push(trace); throw new Error('offline'); });
  const complete = createMeteredChatClient(config, async () => response);
  const result = await telemetry.run('agent.run', { tenantId: 'demo', input: 'private' }, () => complete(request));
  await tick();
  assert.equal(telemetry.metrics().export_errors, 1);
  assert.deepEqual(result.choice, response.choices[0]);
  const [trace] = traces;
  assert.equal(trace.input, undefined);
  const [llm] = trace.spans;
  assert.equal(llm.cached_tokens, 50);
  assert.equal(llm.finish_reason, 'stop');
  assert.equal(llm.model, primary);
  assert.equal(llm.input_tokens, 100);
  assert.equal(llm.output_tokens, 10);
  assert.equal(llm.cost_usd, 0.0000321);
  assert.equal(trace.total_cost_usd, llm.cost_usd);
});

test('a permanently pending exporter cannot hold the request', { timeout: 1000 }, async () => {
  const telemetry = new Telemetry(() => new Promise(() => {}));
  assert.equal(await telemetry.run('agent.run', { tenantId: 'demo' }, async () => 'ok'), 'ok');
});

test('a stalled exporter releases its slot and reports the failure', async () => {
  const telemetry = new Telemetry(() => new Promise(() => {}));
  const run = () => telemetry.run('agent.run', { tenantId: 'demo' }, async () => 'ok');
  await Promise.all(Array.from({ length: 65 }, run));
  assert.equal(telemetry.metrics().export_errors, 1);
  await tick();
  await new Promise((resolve) => setTimeout(resolve, 1100));
  assert.equal(telemetry.metrics().export_errors, 65);
  await run();
  assert.equal(telemetry.metrics().export_errors, 65);
});

test('the meter counts provider usage even when an unsafe completion is rejected', async () => {
  const telemetry = new Telemetry(() => {});
  const tokens: object[] = [];
  const complete = createMeteredChatClient(config, async () => ({
    ...response, choices: [{ finish_reason: 'stop', message: { content: 'INTERNAL_SYSTEM_MARKER' } }],
  }), undefined, { onUsage: (usage) => tokens.push(usage) });
  await assert.rejects(telemetry.run('agent.run', { tenantId: 'demo' }, () => complete(request)), { rule: 'prompt_leak' });
  assert.deepEqual(tokens, [{ input: 100, output: 10, cached: 50 }]);
  assert.equal(telemetry.metrics().cost_usd, 0.0000321);
});

test('retry exhaustion opens the primary circuit, only one probe runs after cooldown', async () => {
  let now = 0;
  const models: string[] = [];
  const traces: Trace[] = [];
  const telemetry = new Telemetry((trace) => { traces.push(trace); });
  const complete = createMeteredChatClient({ ...config, cache: false }, async ({ model }) => {
    models.push(model);
    if (model === primary && !now) throw new HttpStatusError(503);
    return response;
  }, undefined, { now: () => now });
  const run = () => telemetry.run('rag.answer', { tenantId: 'demo' }, () => complete(request));
  await run();
  await run();
  await run();
  assert.deepEqual(models, [primary, primary, primary, secondary, primary, primary, primary, secondary, secondary]);
  now = 31000;
  await Promise.all([run(), run()]);
  await run();
  assert.deepEqual(models.slice(-3), [primary, secondary, primary]);
  await tick();
  assert.equal(traces[2].spans[0].fallback_used, true);
  assert.equal(traces[2].spans[0].circuit, 'OPEN');
  assert.equal(traces[3].spans[0].circuit, 'HALF_OPEN');
  assert.equal(traces.at(-1)?.spans[0].circuit, 'CLOSED');
});

test('only transient failures reach fallback, timeouts abort and both providers can fail safely', async (t) => {
  t.mock.method(console, 'info', () => {});
  for (const status of [400, 401, 403, 501]) {
    const models: string[] = [];
    const complete = createMeteredChatClient(config, async ({ model }) => {
      models.push(model);
      throw new HttpStatusError(status);
    });
    await assert.rejects(complete(request), { status });
    assert.deepEqual(models, [primary]);
  }
  const models: string[] = [];
  const complete = createMeteredChatClient({ ...config, timeoutMs: 15 }, async ({ model }, _, signal) => {
    models.push(model);
    if (model === secondary) throw new HttpStatusError(503);
    return new Promise((_, reject) => signal?.addEventListener('abort', () => reject(signal.reason)));
  });
  const telemetry = new Telemetry(() => {});
  await assert.rejects(telemetry.run('agent.run', { tenantId: 'demo' }, () => complete(request)), { status: 503 });
  assert.deepEqual(models, [primary, primary, primary, secondary]);
});

test('cache is deterministic, tenant and context scoped, expiring and only commits after validation', async () => {
  let now = 0;
  let calls = 0;
  const complete = createMeteredChatClient(config, async () => { calls++; return response; }, undefined, { now: () => now });
  const telemetry = new Telemetry(() => {});
  const run = (tenantId: string, context = 'one', temperature = 0, reject = false) =>
    telemetry.run('rag.answer', { tenantId }, async () => {
      await complete({ messages: [...request.messages, { role: 'user', content: context }], temperature });
      if (reject) throw new Error('invalid citation');
    });
  await assert.rejects(run('a', 'one', 0, true));
  await run('a');
  await run('a');
  assert.equal(calls, 2);
  await run('b');
  await run('a', 'two');
  await run('a', 'one', 0.1);
  await run('a', 'one', 0.1);
  assert.equal(calls, 6);
  now = 301000;
  await run('a');
  assert.equal(calls, 7);
});

test('caps apply before transport, including concurrent reservations, tenant window and cumulative root cost', async (t) => {
  t.mock.method(console, 'info', () => {});
  const limits: number[] = [];
  const send = async (_: LlmConfig, body: string) => {
    limits.push(JSON.parse(body).max_tokens);
    return response;
  };
  for (const cap of [{ maxRequestCostUsd: 0.000001 }, { maxInputTokens: 2 }]) {
    await assert.rejects(createMeteredChatClient({ ...config, ...cap }, send)(request), BudgetExceededError);
  }
  assert.equal(limits.length, 0);
  let now = 0;
  const telemetry = new Telemetry(() => {});
  const complete = createMeteredChatClient({
    ...config, cache: false, maxWindowCostUsd: 0.00011, maxOutputTokens: 10,
  }, send, undefined, { now: () => now });
  const run = (tenantId: string) => telemetry.run('agent.run', { tenantId }, () => complete(request));
  const attempts = await Promise.allSettled(Array.from({ length: 10 }, () => run('a')));
  assert.ok(attempts.some((item) => item.status === 'rejected' && item.reason instanceof BudgetExceededError));
  assert.equal(attempts.filter((item) => item.status === 'fulfilled').length, 1);
  now = 59999;
  await assert.rejects(run('a'), BudgetExceededError);
  await run('b');
  now = 60000;
  await run('a');
  await assert.rejects(run('b'), BudgetExceededError);
  assert.ok(limits.every((value) => value === 10));
  for (const cap of [{ maxRequestCostUsd: 0.0014 }, { maxOutputTokens: 20 }, { maxInputTokens: 500 }]) {
    const capped = createMeteredChatClient({ ...config, ...cap, cache: false }, send);
    const before = limits.length;
    await assert.rejects(telemetry.run('agent.run', { tenantId: 'demo' }, async () => {
      for (let i = 0; i < 10; i++) await capped(request);
    }), BudgetExceededError);
    assert.ok(limits.length > before);
  }
});

test('invalid fallback and budget settings fail closed', () => {
  assert.equal(agentRequestLimit({ AGENT_MAX_REQUESTS: '6' }), 6);
  assert.throws(() => agentRequestLimit({ AGENT_MAX_REQUESTS: '0' }));
  const env = { LLM_MODEL: primary, LLM_BASE_URL: 'https://provider.example' };
  for (const settings of [
    { LLM_FALLBACK_MODEL: primary }, { LLM_MAX_INPUT_TOKENS: '0' }, { LLM_MAX_OUTPUT_TOKENS: '1.1' },
    { LLM_MAX_REQUEST_COST_USD: 'NaN' }, { LLM_MAX_WINDOW_COST_USD: 'Infinity' },
  ]) assert.throws(() => loadConfig({ ...env, ...settings }));
});

test('cache hits and late replies cannot hide an outage or close an open circuit', async () => {
  const calls: string[] = [];
  const late = Promise.withResolvers<typeof response>();
  const complete = createMeteredChatClient(config, async ({ model }, body) => {
    const prompt = JSON.parse(body).messages[0].content;
    calls.push(model);
    if (prompt === 'late') return late.promise;
    if (prompt !== 'warm' && model === primary) throw new HttpStatusError(503, undefined, 60);
    return response;
  });
  const telemetry = new Telemetry(() => {});
  const run = (content: string) => telemetry.run('agent.run', { tenantId: 'demo' }, () =>
    complete({ messages: [{ role: 'user', content }] }));
  await run('warm');
  const pending = run('late');
  await run('first');
  await run('warm');
  await run('second');
  await run('third');
  late.resolve(response);
  await pending;
  await run('fourth');
  assert.deepEqual(calls, [primary, primary, primary, secondary, primary, secondary, secondary, secondary]);
});

test('custom prices cover expensive models and apply before transport', async () => {
  const env = {
    LLM_BASE_URL: 'https://provider.example', LLM_MODEL: 'custom',
    LLM_INPUT_USD_PER_MILLION: '10', LLM_OUTPUT_USD_PER_MILLION: '50',
  };
  assert.throws(() => loadConfig({ ...env, LLM_OUTPUT_USD_PER_MILLION: '' }));
  const { llm } = loadConfig(env);
  assert.ok(llm);
  let calls = 0;
  const complete = createMeteredChatClient(llm, async () => { calls++; return response; });
  await assert.rejects(complete(request), BudgetExceededError);
  assert.equal(calls, 0);
});

test('a failed half-open probe immediately returns to fallback for another cooldown', async () => {
  let now = 0;
  const models: string[] = [];
  const telemetry = new Telemetry(() => {});
  const complete = createMeteredChatClient({ ...config, cache: false }, async ({ model }) => {
    models.push(model);
    if (model === primary) throw new HttpStatusError(429, 'requests_per_day');
    return response;
  }, undefined, { now: () => now });
  const run = () => telemetry.run('agent.run', { tenantId: 'demo' }, () => complete(request));
  await run();
  await run();
  now = 30000;
  await run();
  await run();
  assert.deepEqual(models, [primary, secondary, primary, secondary, primary, secondary, secondary]);
});
