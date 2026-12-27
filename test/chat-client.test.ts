import assert from 'node:assert/strict';
import { Readable } from 'node:stream';
import { test } from 'node:test';
import { providerError } from '../src/infrastructure/llm/provider-error.ts';
import { loadConfig } from '../src/infrastructure/config.ts';
import { createChatClient, createMeteredChatClient, HttpStatusError } from '../src/infrastructure/llm/chat-client.ts';

const { llm } = loadConfig({
  LLM_BASE_URL: 'https://provider.example/v1',
  LLM_MODEL: 'fixture-model',
  LLM_API_KEY: 'synthetic-key',
});
assert.ok(llm);

const request = { messages: [{ role: 'user' as const, content: 'Synthetic ticket' }] };
const choice = { finish_reason: 'stop', message: { content: 'READY' } };

test('only the final structured response gets the larger output budget', async (t) => {
  t.mock.method(console, 'info', () => {});
  const budgets: number[] = [];
  const complete = createChatClient(llm, async (_, body) => {
    budgets.push(JSON.parse(body).max_tokens);
    return { choices: [choice] };
  });
  await complete({ ...request, tools: [] });
  await complete({
    ...request,
    response_format: { type: 'json_schema', json_schema: { name: 'ticket_triage', strict: true, schema: {} } },
  });
  assert.deepEqual(budgets, [1536, 3072]);
});

test('the chat client retries transient failures and logs safe metrics for each attempt', async (t) => {
  const logs = t.mock.method(console, 'info', () => {});
  const failures = [new HttpStatusError(429), Object.assign(new Error('socket reset'), { code: 'ECONNRESET' })];
  let attempts = 0;
  const complete = createChatClient(llm, async (_, body) => {
    assert.equal(JSON.parse(body).max_tokens, 1536);
    const error = failures[attempts++];
    if (error) {
      throw error;
    }
    return {
      model: 'synthetic-key',
      choices: [choice],
      usage: { prompt_tokens: 17, completion_tokens: 9 },
    };
  });

  assert.deepEqual(await complete(request), choice);
  assert.equal(attempts, 3);
  const metrics = logs.mock.calls.map(({ arguments: [line] }) => JSON.parse(line));
  assert.deepEqual(metrics.map(({ failure }) => failure), [429, 'network', undefined]);
  assert.equal(metrics[2].model, 'fixture-model');
  assert.equal(metrics[2].input_tokens, 17);
  assert.equal(metrics[2].output_tokens, 9);
  assert.ok(metrics.every(({ latency_ms }) => latency_ms >= 0));
  assert.ok(logs.mock.calls.every(({ arguments: [line] }) => !line.includes('synthetic-key')));
});

test('permanent HTTP and TLS failures are not retried', async (t) => {
  t.mock.method(console, 'info', () => {});
  const failures = [
    new HttpStatusError(400),
    new HttpStatusError(401),
    new HttpStatusError(403),
    Object.assign(new Error('invalid certificate'), { code: 'UNABLE_TO_VERIFY_LEAF_SIGNATURE' }),
  ];

  for (const failure of failures) {
    let attempts = 0;
    const complete = createChatClient(llm, async () => {
      attempts += 1;
      throw failure;
    });
    await assert.rejects(complete(request), { name: 'LLMUnavailableError' });
    assert.equal(attempts, 1);
  }
});

test('a provider returning 503 gets at most two retries', async (t) => {
  t.mock.method(console, 'info', () => {});
  let attempts = 0;
  const complete = createChatClient(llm, async () => {
    attempts += 1;
    throw new HttpStatusError(503);
  });
  await assert.rejects(complete(request), { name: 'LLMUnavailableError' });
  assert.equal(attempts, 3);
});

test('a malformed completion fails its contract without a transport retry', async (t) => {
  t.mock.method(console, 'info', () => {});
  let attempts = 0;
  const complete = createChatClient(llm, async () => {
    attempts += 1;
    return { choices: [] };
  });
  await assert.rejects(complete(request), { name: 'LLMContractError', code: 'invalid_output' });
  assert.equal(attempts, 1);
});

test('caller cancellation stops the retry loop', async (t) => {
  t.mock.method(console, 'info', () => {});
  const controller = new AbortController();
  let attempts = 0;
  const complete = createChatClient(llm, async () => {
    attempts += 1;
    controller.abort();
    throw new HttpStatusError(503);
  });
  await assert.rejects(complete(request, controller.signal), { name: 'AbortError' });
  assert.equal(attempts, 1);
});

test('agent generation cannot exceed the remaining budget or the provider request limit', async (t) => {
  t.mock.method(console, 'info', () => {});
  const budgets: number[] = [];
  const complete = createMeteredChatClient(llm, async (_, body) => {
    budgets.push(JSON.parse(body).max_tokens);
    return { choices: [choice], usage: { prompt_tokens: 40, completion_tokens: 20 } };
  });
  const result = await complete(request, undefined, 12000);
  assert.deepEqual(result.usage, { prompt_tokens: 40, completion_tokens: 20 });
  await complete(request, undefined, 100);
  assert.deepEqual(budgets, [1536, 100]);
});

function errorResponse(error: object, headers = {}) {
  return Object.assign(Readable.from([Buffer.from(JSON.stringify({ error }))]), { headers });
}

test('a Retry-After on service unavailability prevents premature retries', async (t) => {
  t.mock.method(console, 'info', () => {});
  const error = await providerError(503, errorResponse({}, { 'retry-after': '45' }));
  assert.equal(error.retryAfter, 45);
  let attempts = 0;
  const complete = createChatClient(llm, async () => { attempts++; throw error; });
  await assert.rejects(complete(request), { status: 503 });
  assert.equal(attempts, 1);
});

test('Groq daily limit does not retry and logs only safe diagnostics', async (t) => {
  const logs = t.mock.method(console, 'info', () => {});
  const error = await providerError(429, errorResponse({
    code: 'rate_limit_exceeded', message: 'requests per day for private-account',
  }, { 'retry-after': '864', 'x-ratelimit-remaining-requests': '0' }));
  assert.equal(error.reason, 'requests_per_day');
  assert.equal(error.retryAfter, 864);
  const complete = createChatClient(llm, async () => { throw error; });
  await assert.rejects(complete(request), { status: 429 });
  assert.equal(logs.mock.calls.length, 1);
  const line = logs.mock.calls[0].arguments[0];
  assert.equal(JSON.parse(line).retry_after_seconds, 864);
  assert.doesNotMatch(line, /private-account/);
});

test('Retry-After delays a transient retry and daily quotas never use the short retry path', async (t) => {
  t.mock.method(console, 'info', () => {});
  let attempts = 0;
  const complete = createChatClient(llm, async () => {
    attempts++;
    if (attempts === 1) throw await providerError(429, errorResponse({ message: 'tokens per minute' }, { 'retry-after': '1' }));
    return { choices: [choice] };
  });
  const start = performance.now();
  await complete(request);
  assert.equal(attempts, 2);
  assert.ok(performance.now() - start >= 950);
  for (const error of [new HttpStatusError(429, 'tokens_per_day', 1), new HttpStatusError(429, 'tokens_per_minute', 45)]) {
    const blocked = createChatClient(llm, async () => { attempts++; throw error; });
    await assert.rejects(blocked(request), { status: 429 });
  }
  assert.equal(attempts, 4);
});

test('tool errors expose a category without retaining generated text', async () => {
  const rejected = await providerError(400, errorResponse({
    code: 'tool_use_failed', message: 'private-input', failed_generation: '<function=final_answer>private-output',
  }));
  assert.equal(rejected.reason, 'invalid_final_call');
  const unknown = await providerError(400, errorResponse({
    code: 'tool_use_failed', failed_generation: { name: 'answer', arguments: { answer: 'private-output' } },
  }));
  assert.equal(unknown.reason, 'invalid_final_call');
  assert.doesNotMatch(JSON.stringify(unknown), /private/);
  assert.doesNotMatch(JSON.stringify(rejected), /private/);
  assert.equal((await providerError(400, errorResponse({ message: 'invalid model' }))).reason, 'bad_request');
  assert.equal((await providerError(400, errorResponse({ message: 'model did not call a tool' }))).reason, 'tool_required');
  assert.equal((await providerError(400, errorResponse({ code: 'tool_use_failed' }))).reason, 'tool_use_failed');
});

test('the request ceiling applies before each HTTP attempt including retries', async (t) => {
  t.mock.method(console, 'info', () => {});
  let attempts = 0;
  let sent = 0;
  const complete = createMeteredChatClient(llm, async () => {
    sent++;
    throw new HttpStatusError(503);
  }, () => {
    if (++attempts > 1) throw new Error('Request limit reached');
  });
  await assert.rejects(complete(request), /Request limit reached/);
  assert.equal(sent, 1);
});
