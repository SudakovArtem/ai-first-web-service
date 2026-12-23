import assert from 'node:assert/strict';
import { test } from 'node:test';
import { AgentRunner } from '../src/application/agent-runner.ts';
import type { AgentStep, LLMPort, ToolExecutorPort } from '../src/domain/agent.ts';

const chunk = { chunk_id: 'incident:1', content: 'Compare connection wait time with active connections.' };
const search = 'search_incidents';
const update = 'propose_ticket_update';

function call(name: string, args: Record<string, unknown> = {}) {
  return { tokens: 10, call: { id: 'tool-1', name, arguments: args } };
}

function scenario(next: LLMPort['next']) {
  const calls: string[] = [];
  const tools: ToolExecutorPort = {
    async listTools() {
      return [search, update].map((name) => ({
        name, description: name, parameters: {}, readOnly: name === search, isDestructive: name === update,
      }));
    },
    async execute(name) {
      calls.push(name);
      return { ok: true, chunks: [chunk] };
    },
  };
  return { runner: new AgentRunner({ next }, tools), calls };
}

test('the second decision sees the observation and completes with a verified quote', async () => {
  const { runner, calls } = scenario(async ({ history }) => {
    if (!history.length) {
      return call(search, { query: 'ERR_POOL_429' });
    }
    const first = history[0];
    assert.ok('call' in first && first.observation?.ok);
    const source = first.observation.chunks[0];
    return {
      tokens: 15,
      final: { answer: source.content, citations: [{ chunk_id: source.chunk_id, quote: source.content }], insufficient_evidence: false },
    };
  });
  const result = await runner.run('ERR_POOL_429', { maxTotalTokens: 25 });
  assert.equal(result.stopReason, 'completed');
  assert.equal(result.answer?.answer, chunk.content);
  assert.equal(result.stepCount, 2);
  assert.equal(result.totalTokens, 25);
  assert.deepEqual(calls, [search]);
});

test('step limit stops a changing sequence of calls', async () => {
  const { runner, calls } = scenario(async (state) => call(search, { query: String(state.stepCount) }));
  const result = await runner.run('incident', { maxSteps: 3 });
  assert.equal(result.stopReason, 'max_steps_reached');
  assert.equal(result.history.length, 3);
  assert.equal(calls.length, 3);
});

test('no tool is dispatched after reaching or exceeding the token budget', async () => {
  for (const maxTotalTokens of [20, 19]) {
    const { runner, calls } = scenario(async (state) => call(search, { query: String(state.stepCount) }));
    const result = await runner.run('incident', { maxTotalTokens });
    assert.equal(result.stopReason, 'budget_exceeded');
    assert.equal(result.totalTokens, 20);
    assert.deepEqual(calls, [search]);
  }
});

test('equivalent arguments with reordered keys and whitespace stop before a second dispatch', async () => {
  const { runner, calls } = scenario(async (state) => call(search, state.stepCount
    ? { query: 'connection pool', limit: 1 }
    : { limit: 1, query: ' connection   pool ' }));
  const result = await runner.run('incident');
  assert.equal(result.stopReason, 'loop_detected');
  assert.equal(result.stepCount, 2);
  assert.deepEqual(calls, [search]);
});

test('a destructive call remains pending without dispatch', async () => {
  const proposal = call(update, { plan: 'Check the pool' });
  const { runner, calls } = scenario(async () => proposal);
  const result = await runner.run('incident');
  assert.equal(result.stopReason, 'awaiting_approval');
  assert.deepEqual(result.pending, proposal.call);
  assert.deepEqual(calls, []);
});

test('unknown tools cannot execute and an unsupported answer cannot complete', async () => {
  const { runner, calls } = scenario(async (state): Promise<AgentStep> => state.stepCount ? {
    tokens: 5, final: { answer: 'ok', citations: [{ chunk_id: 'unknown', quote: 'ok' }], insufficient_evidence: false },
  } : call('unknown'));
  const result = await runner.run('incident');
  assert.equal(result.stopReason, 'invalid_output');
  assert.equal(result.answer, undefined);
  assert.deepEqual(calls, []);
});

test('a cancelled model call returns a timeout and cannot execute a tool', async () => {
  const { runner, calls } = scenario(async (_, __, signal) => {
    await new Promise((resolve) => setTimeout(resolve, 20));
    signal.throwIfAborted();
    return call(search);
  });
  assert.equal((await runner.run('incident', { timeoutMs: 1 })).stopReason, 'timeout');
  assert.deepEqual(calls, []);
});

test('invalid model output counts billed tokens and cannot trigger a tool', async () => {
  const { runner, calls } = scenario(async () => ({ tokens: 25, invalid: true }));
  const result = await runner.run('incident');
  assert.equal(result.stopReason, 'invalid_output');
  assert.equal(result.totalTokens, 25);
  assert.deepEqual(calls, []);
});

test('a tool that ignores cancellation cannot hold the runner past its deadline', { timeout: 1500 }, async () => {
  const runner = new AgentRunner({ next: async () => call(search) }, {
    async listTools() {
      return [{ name: search, description: search, parameters: {}, readOnly: true, isDestructive: false }];
    },
    async execute() {
      return new Promise(() => {});
    },
  });
  const result = await runner.run('incident', { timeoutMs: 20 });
  assert.equal(result.stopReason, 'timeout');
  assert.equal(result.stepCount, 1);
  assert.equal(result.totalTokens, 10);
});

test('alternating normalized calls stop before dispatching A a second time', async () => {
  const { runner, calls } = scenario(async ({ stepCount }) => call(search, stepCount % 2
    ? { query: 'session' }
    : { query: stepCount ? 'connection pool' : ' connection   pool ' }));
  const result = await runner.run('incident', { maxSteps: 4 });
  assert.equal(result.stopReason, 'loop_detected');
  assert.equal(result.stepCount, 3);
  assert.deepEqual(calls, [search, search]);
});
