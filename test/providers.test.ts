import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createEvalProvider } from '../evals/provider.ts';
import { loadConfig, providerKeys } from '../src/infrastructure/config.ts';
import { createMeteredChatClient, HttpStatusError } from '../src/infrastructure/llm/chat-client.ts';
import { BudgetExceededError } from '../src/infrastructure/llm/cost-control.ts';
import { Telemetry, type Trace } from '../src/infrastructure/telemetry.ts';

const primary = {
  LLM_BASE_URL: 'https://first.example/v1', LLM_MODEL: 'shared-model', LLM_API_KEY: 'opaque-first-secret',
  LLM_INPUT_USD_PER_MILLION: '1', LLM_OUTPUT_USD_PER_MILLION: '2', LLM_CACHED_INPUT_USD_PER_MILLION: '0.5',
};
const alternate = {
  LLM_FALLBACK_BASE_URL: 'https://second.example/api', LLM_FALLBACK_MODEL: primary.LLM_MODEL,
  LLM_FALLBACK_API_KEY: 'opaque-second-secret', LLM_FALLBACK_INPUT_USD_PER_MILLION: '3',
  LLM_FALLBACK_OUTPUT_USD_PER_MILLION: '4', LLM_FALLBACK_CACHED_INPUT_USD_PER_MILLION: '1',
};

function settings(overrides: NodeJS.ProcessEnv = {}) {
  const { llm } = loadConfig({ ...primary, ...overrides });
  assert.ok(llm);
  return llm;
}

const request = { messages: [{ role: 'user' as const, content: 'Synthetic incident' }] };
const response = {
  choices: [{ finish_reason: 'stop', message: { content: 'READY' } }],
  usage: { prompt_tokens: 100, completion_tokens: 10, prompt_tokens_details: { cached_tokens: 40 } },
};

test('a local provider accepts explicit zero prices while budget limits stay positive', async () => {
  const local = settings({
    LLM_BASE_URL: 'http://localhost:11434/v1', LLM_API_KEY: '', LLM_INPUT_USD_PER_MILLION: '0',
    LLM_OUTPUT_USD_PER_MILLION: '0', LLM_CACHED_INPUT_USD_PER_MILLION: '', LLM_MAX_REQUEST_COST_USD: '0.000001',
  });
  const complete = createMeteredChatClient(local, async () => response);
  const telemetry = new Telemetry(() => {});
  await telemetry.run('agent.run', { tenantId: 'demo' }, async (root) => {
    await complete(request);
    assert.equal(root.spans[0].cost_estimated, false);
    assert.equal(root.spans[0].cost_usd, 0);
    assert.equal(root.total_cost_usd, 0);
  });
  assert.throws(() => settings({ LLM_MAX_WINDOW_COST_USD: '0' }));
});

test('fallback and price settings reject incomplete, unsafe or invalid values without exposing secrets', () => {
  for (const overrides of [
    { LLM_FALLBACK_API_KEY: alternate.LLM_FALLBACK_API_KEY },
    { LLM_FALLBACK_BASE_URL: alternate.LLM_FALLBACK_BASE_URL },
    { LLM_FALLBACK_INPUT_USD_PER_MILLION: '1' },
    { ...alternate, LLM_FALLBACK_OUTPUT_USD_PER_MILLION: '' },
    { ...alternate, LLM_FALLBACK_BASE_URL: 'http://second.example/v1' },
    { ...alternate, LLM_FALLBACK_BASE_URL: 'https://opaque-second-secret@second.example/v1' },
    { ...alternate, LLM_FALLBACK_BASE_URL: primary.LLM_BASE_URL + '/' },
    { ...alternate, LLM_FALLBACK_CACHED_INPUT_USD_PER_MILLION: '-1' },
    { LLM_CACHED_INPUT_USD_PER_MILLION: 'Infinity' },
    { LLM_INPUT_USD_PER_MILLION: ' ' }, { LLM_OUTPUT_USD_PER_MILLION: 'NaN' },
  ]) assert.throws(() => settings(overrides), (error) => error instanceof Error && !error.message.includes('opaque'));
});

test('a second endpoint never inherits the primary key, model-only fallback keeps the existing endpoint and key', async () => {
  const local = { LLM_FALLBACK_MODEL: 'local', LLM_FALLBACK_BASE_URL: 'http://127.0.0.1:11434/v1' };
  const telemetry = new Telemetry(() => {});
  for (const env of [local, { LLM_FALLBACK_MODEL: 'secondary' }]) {
    const complete = createMeteredChatClient(settings(env), async (provider) => {
      if (provider.model === primary.LLM_MODEL) throw new HttpStatusError(503, undefined, 60);
      assert.equal(provider.apiKey?.reveal(), env === local ? undefined : primary.LLM_API_KEY);
      assert.equal(provider.endpoint.hostname, env === local ? '127.0.0.1' : 'first.example');
      return response;
    });
    await telemetry.run('agent.run', { tenantId: 'demo' }, () => complete(request));
  }
});

test('fallback uses its own price and cannot bypass the shared budget', async () => {
  const config = settings({ ...alternate, LLM_MAX_REQUEST_COST_USD: '0.005' });
  let calls = 0;
  const complete = createMeteredChatClient(config, async () => {
    calls++;
    throw new HttpStatusError(503, undefined, 60);
  });
  const telemetry = new Telemetry(() => {});
  await assert.rejects(telemetry.run('agent.run', { tenantId: 'demo' }, () => complete(request)), BudgetExceededError);
  assert.equal(calls, 1);
});

test('a shared model id on two endpoints isolates credentials, cached replies and costs', async () => {
  const config = settings(alternate);
  const traces: Trace[] = [];
  const telemetry = new Telemetry((trace) => { traces.push(trace); }, true, providerKeys(config));
  const input = [primary.LLM_API_KEY, alternate.LLM_FALLBACK_API_KEY].join(' ');
  const endpoints: string[] = [];
  const complete = createMeteredChatClient(config, async (provider, body) => {
    endpoints.push(provider.endpoint.href);
    const first = provider.endpoint.hostname === 'first.example';
    assert.equal(provider.apiKey?.reveal(), first ? primary.LLM_API_KEY : alternate.LLM_FALLBACK_API_KEY);
    assert.equal(JSON.parse(body).model, primary.LLM_MODEL);
    assert.doesNotMatch(body, /opaque/);
    if (first && endpoints.length === 1) throw new HttpStatusError(503, undefined, 60);
    return response;
  });
  const run = () => telemetry.run('agent.run', { tenantId: 'demo', input }, () =>
    complete({ messages: [{ role: 'user', content: input }] }));
  await run();
  await run();
  await run();
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(endpoints, ['https://first.example/v1/chat/completions', 'https://second.example/api/chat/completions',
    'https://first.example/v1/chat/completions']);
  assert.deepEqual(traces.map((trace) => trace.total_cost_usd), [0.00026, 0.0001, 0]);
  assert.deepEqual(traces.map((trace) => trace.cache_hits), [0, 0, 1]);
  assert.equal(traces[0].spans[1].fallback_used, true);
  assert.equal(traces[1].spans[0].fallback_used, false);
  assert.equal(traces[0].input, '[REDACTED_SECRET] [REDACTED_SECRET]');
  assert.doesNotMatch(JSON.stringify({ traces, config }), /opaque/);
});

test('a response disclosing either configured credential is rejected before caching', async () => {
  const telemetry = new Telemetry(() => {});
  for (const content of [primary.LLM_API_KEY, alternate.LLM_FALLBACK_API_KEY]) {
    const complete = createMeteredChatClient(settings(alternate), async () => ({
      ...response, choices: [{ finish_reason: 'stop', message: { content } }],
    }));
    await assert.rejects(telemetry.run('agent.run', { tenantId: 'demo' }, () => complete(request)), { rule: 'sensitive_output' });
  }
});

test('Evals uses the same charges as traces and overrides presets with explicit prices', async (t) => {
  t.mock.method(console, 'info', () => {});
  const config = settings({ LLM_BASE_URL: 'https://api.groq.com/openai/v1', LLM_MODEL: 'openai/gpt-oss-120b' });
  const provider = createEvalProvider(config, 2, async () => ({
    ...response, choices: [{ finish_reason: 'stop', message: { content: JSON.stringify({ verdict: 'PASS', reasoning: 'OK' }) } }],
  }));
  const grade = () => provider.judge.grade({ query: 'Synthetic incident', rubric: 'Check status', answer: 'Check status', context: [] });
  await provider.telemetry.run('agent.run', { tenantId: 'demo' }, async (root) => {
    await grade();
    await grade();
    assert.equal(root.total_cost_usd, 0.0002);
    assert.equal(provider.stats().cost_usd, root.total_cost_usd);
    assert.equal(root.spans.length, 2);
    assert.equal(root.cache_hits, 0);
  });
  assert.deepEqual(provider.stats(), {
    model: config.model, usage: { input: 200, output: 20, cached: 80 }, requests: 2, cost_usd: 0.0002, cost_estimated: false,
  });
});

test('Evals keeps a single provider, reports missing usage as an estimate and never calls the fallback', async (t) => {
  t.mock.method(console, 'info', () => {});
  const config = settings(alternate);
  const hosts: string[] = [];
  const provider = createEvalProvider(config, 4, async ({ endpoint }) => {
    hosts.push(endpoint.hostname);
    if (hosts.length === 1) throw new HttpStatusError(503, undefined, 60);
    return { choices: response.choices };
  });
  const grade = () => provider.judge.grade({ query: 'Synthetic incident', rubric: 'Check', answer: 'Check', context: [] });
  await assert.rejects(grade(), { status: 503 });
  assert.equal(provider.stats().cost_usd, 0);
  await assert.rejects(grade(), /Invalid judge completion/);
  assert.equal(provider.stats().cost_estimated, true);
  assert.ok(provider.stats().cost_usd > 0);
  assert.deepEqual(hosts, ['first.example', 'first.example']);
});

test('unspecified cached price equals input price, and unknown rates are marked as estimates', async () => {
  for (const configured of [true, false]) {
    const config = settings({
      LLM_INPUT_USD_PER_MILLION: configured ? '1' : '', LLM_OUTPUT_USD_PER_MILLION: configured ? '2' : '',
      LLM_CACHED_INPUT_USD_PER_MILLION: '',
    });
    const telemetry = new Telemetry(() => {});
    const complete = createMeteredChatClient(config, async () => response);
    await telemetry.run('agent.run', { tenantId: 'demo' }, async (root) => {
      await complete(request);
      assert.equal(root.spans[0].cost_estimated, !configured);
      assert.equal(root.total_cost_usd, configured ? 0.00012 : 0.00035);
    });
  }
});
