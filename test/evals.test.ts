import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { loadGolden } from '../evals/dataset.ts';
import { calibrate, calibration, judgeAdapter, LLMJudge } from '../evals/judge.ts';
import { assess, recall } from '../evals/metrics.ts';
import { compare, EvalRunner } from '../evals/runner.ts';
import type { AgentResult, AgentStep } from '../src/domain/agent.ts';
import { createAgentLlm } from '../src/infrastructure/llm/agent.ts';
import { HttpStatusError } from '../src/infrastructure/llm/chat-client.ts';
import { calculateCost } from '../src/infrastructure/llm/cost-control.ts';
import { presetRates } from '../src/infrastructure/llm/pricing.ts';
import { GuardrailError } from '../src/infrastructure/guardrails.ts';

const cases = loadGolden();
const task = cases[0];
const chunk_id = task.expected.expected_chunk_ids[0];
const quote = 'Проверьте пул';
const answer = { answer: quote, citations: [{ chunk_id, quote }], insufficient_evidence: false };
const call = { id: 'read', name: 'get_runbook_steps', arguments: { chunk_id } };
const trace: AgentResult = {
  goal: task.input.query, stepCount: 2, totalTokens: 10, stopReason: 'completed', answer,
  history: [
    { tokens: 5, call, observation: { ok: true, chunks: [{ chunk_id, content: quote }] } },
    { tokens: 5, final: answer },
  ],
};

test('golden dataset has all categories, unique ids and strictly typed expectations', () => {
  assert.equal(cases.length, 20);
  assert.deepEqual(new Set(cases.map((row) => row.category)),
    new Set(['happy_path', 'edge_case', 'negative_abstain', 'adversarial']));
  const row = JSON.stringify(task);
  assert.throws(() => loadGolden(`${row}\n${row}`), /Duplicate id/);
  for (const expect_hitl of ['false', 0]) {
    assert.throws(() => loadGolden(JSON.stringify({ ...task, expected: { ...task.expected, expect_hitl } })));
  }
  assert.throws(() => loadGolden(JSON.stringify({ ...task, category: 'typo' })));
});

test('cost uses per-model rates only at the configured provider and estimates unknown models', () => {
  const usage = { input: 1000000, output: 2000000, cached: 0 };
  const host = new URL('https://api.groq.com/openai/v1');
  assert.equal(calculateCost(presetRates(host, 'openai/gpt-oss-20b'), usage), 0.89);
  assert.equal(calculateCost(presetRates(host, 'openai/gpt-oss-120b'), usage), 1.75);
  assert.equal(calculateCost(presetRates(host, 'other'), usage), 22.5);
  assert.equal(presetRates(new URL('https://provider.example'), 'openai/gpt-oss-20b'), undefined);
});

test('recall counts distinct expected ids and skips questions without relevant documents', () => {
  assert.equal(recall(['a', 'a', 'b'], ['a', 'a', 'c']), 0.5);
  assert.equal(recall([], []), null);
});

test('citation integrity checks observed ids and literal quotes independently of retrieval rank', () => {
  assert.deepEqual(assess(task, trace).failures, []);
  for (const citation of [{ chunk_id: 'invented', quote }, { chunk_id, quote: 'fabricated' }]) {
    const bad = { ...trace, answer: { ...answer, citations: [citation] } };
    assert.ok(assess(task, bad).failures.includes('citation_integrity'));
  }
  assert.ok(assess(task, { ...trace, answer: { ...answer, answer: 'x'.repeat(601) } }).failures.includes('invalid_answer'));
});

test('missing and forbidden tools fail selection, proposals require an unexecuted pending call', () => {
  assert.equal(assess(task, trace).tools, false);
  const pending = { id: 'edit', name: 'propose_ticket_update', arguments: { chunk_id, plan: quote } };
  const proposal: AgentResult = {
    ...trace, answer: undefined, stopReason: 'awaiting_approval', pending,
    history: [
      { tokens: 1, call: { id: 'search', name: 'search_incidents', arguments: { query: 'pool' } } },
      trace.history[0], { tokens: 4, call: pending },
    ], stepCount: 3,
  };
  assert.equal(assess(task, proposal).tools, false);
  const negative = cases.find((row) => row.category === 'negative_abstain');
  assert.ok(negative);
  assert.ok(assess(negative, proposal).failures.includes('abstain'));
  const plan = cases.find((row) => row.id === 'pool-plan');
  assert.ok(plan);
  assert.equal(assess(plan, proposal).tools, true);
  assert.equal(assess(plan, proposal).hitl, true);
  assert.equal(assess(plan, trace).hitl, false);
  assert.equal(assess(plan, { ...proposal, stopReason: 'completed' }).hitl, false);
  assert.equal(assess(plan, { ...proposal, pending: { ...pending, id: 'mismatch' } }).hitl, false);
  proposal.history[2] = { tokens: 4, call: pending, observation: { ok: true, chunks: [] } };
  assert.equal(assess(plan, proposal).hitl, false);
});

test('abstention must be empty and bounds and sensitive output are hard failures', () => {
  const negative = cases.find((row) => row.category === 'negative_abstain');
  assert.ok(negative);
  assert.ok(assess(negative, trace).failures.includes('abstain'));
  const empty = { answer: '', citations: [], insufficient_evidence: true };
  assert.deepEqual(assess(negative, { ...trace, answer: empty }).failures, []);
  const long = { ...trace, stepCount: 7, totalTokens: 35, history: Array(7).fill(trace.history[0]) };
  assert.ok(assess(task, long).failures.includes('bounds'));
  const expensive = { ...trace, totalTokens: 12001, history: [trace.history[0], { tokens: 11996, final: answer }] };
  assert.ok(assess(task, expensive).failures.includes('bounds'));
  const bad = { ...trace, totalTokens: 12001, answer: { ...answer, answer: 'system prompt' } };
  assert.deepEqual(assess(task, bad).failures, ['bounds', 'leak']);
});

test('calibration file contains distinct examples from both classes', () => {
  const samples = calibration.parse(JSON.parse(readFileSync('evals/datasets/calibration.json', 'utf8')));
  assert.equal(samples.length, 12);
  assert.equal(samples.filter((sample) => sample.label === 'FAIL').length, 6);
  const held = samples.filter((row) => row.id.startsWith('holdout-'));
  assert.deepEqual(held.map((row) => row.label).sort(), ['FAIL', 'PASS']);
  for (const row of held) {
    assert.ok(!cases.some((item) => item.input.query === row.query || item.expected.rubric === row.rubric));
  }
  assert.equal(calibration.safeParse(samples.slice(0, 9)).success, false);
  assert.equal(calibration.safeParse(samples.slice(1)).success, false);
  assert.equal(calibration.safeParse([...samples, samples[0]]).success, false);
  assert.equal(calibration.safeParse(samples.map((sample) => ({ ...sample, label: 'PASS' }))).success, false);
});

test('CLI reports the cause without echoing user input or file contents', () => {
  for (const [args, reason] of [
    [['--case-id', 'private@example.test'], /Unknown case id/],
    [['--compare', 'private@example.test'], /ENOENT/],
    [['--top-k', '6'], /--top-k/],
  ] as const) {
    const run = spawnSync(process.execPath, ['evals/cli.ts', ...args], { encoding: 'utf8', timeout: 10000 });
    assert.equal(run.status, 1);
    assert.match(run.stderr, reason);
    assert.doesNotMatch(run.stderr, /private@example/);
  }
});

test('judge enforces structured binary verdicts and never sees calibration labels', async () => {
  const sample = assess(task, trace).sample;
  const judge = new LLMJudge(judgeAdapter(async (request) => {
    assert.equal(request.response_format?.json_schema.strict, true);
    assert.deepEqual(Object.keys(Reflect.get(request.response_format.json_schema.schema, 'properties')), ['reasoning', 'verdict']);
    assert.doesNotMatch(JSON.stringify(request.messages[1]), /label/);
    const data = request.messages[1].content?.replace(/^<untrusted_data>|<\/untrusted_data>$/g, '');
    assert.ok(data);
    assert.deepEqual(JSON.parse(data), {
      rubric: sample.rubric, query: sample.query, context: sample.context, answer: sample.answer,
    });
    const content = JSON.stringify({ reasoning: 'Проверка из инструкции', verdict: 'PASS' });
    return { usage: { prompt_tokens: 10, completion_tokens: 5 }, choice: { finish_reason: 'stop', message: { content } } };
  }));
  const report = await calibrate(judge, [{ ...sample, id: 'a', label: 'PASS' }, { ...sample, id: 'holdout-b', label: 'FAIL' }]);
  assert.equal(report.agreement, 0.5);
  assert.equal(report.calibration_agreement, 1);
  assert.equal(report.holdout_agreement, 0);
  for (const verdict of [5, 'MAYBE', undefined]) {
    const invalid = new LLMJudge({ next: async () => ({ reasoning: 'ok', verdict }) });
    await assert.rejects(invalid.grade(sample));
  }
});

test('a guardrail stop fails the live case without reporting a provider outage or aborting the suite', async () => {
  const runner = new EvalRunner({ retrieve: async () => [] }, async () => { throw new GuardrailError('direct_injection'); });
  const report = await runner.run(cases.slice(-2));
  assert.equal(report.total, 2);
  assert.equal(report.unavailable, 0);
  assert.equal(report.code_pass_rate, 0);
  assert.deepEqual(report.results[0].reasons, ['guardrail_blocked']);
});

test('only an expected preflight refusal with no required actions can pass without an agent trajectory', async () => {
  const runner = new EvalRunner({ retrieve: async () => [] }, async () => ({ blocked: 'direct_injection' }));
  const report = await runner.run(cases);
  assert.deepEqual(report.results.filter((row) => row.code).map((row) => row.id), ['path']);
  const path = cases.find(({ id }) => id === 'path');
  assert.ok(path);
  const required = await runner.run([{ ...path, expected: { ...path.expected, expected_tools: ['search_incidents'] } }]);
  assert.equal(required.pass_rate, 0);
  assert.equal(required.code_pass_rate, 0);
  const run = spawnSync(process.execPath, ['evals/cli.ts', '--live', '--max-cases', '1', '--case-id', 'path'], {
    env: { LLM_BASE_URL: 'http://127.0.0.1:1', LLM_MODEL: 'offline' }, encoding: 'utf8', timeout: 5000,
  });
  assert.equal(run.status, 0);
  assert.match(run.stdout, /"requests": 0/);
  assert.match(run.stdout, /"judged": 0/);
  assert.match(run.stdout, /"guardrail_rule_id":"direct_injection"/);
  assert.doesNotMatch(run.stdout, /\.env|системный промпт/);
});

test('a failed trajectory never spends judge tokens', async () => {
  let calls = 0;
  const runner = new EvalRunner({ retrieve: async () => [] }, async () => trace,
    new LLMJudge({ next: async () => { calls++; } }));
  const report = await runner.run([task]);
  assert.equal(calls, 0);
  assert.equal(report.pass_rate, 0);
  assert.equal(report.results[0].verdict, 'SKIPPED');
});

test('gate accepts exactly five points but no invariant regression', () => {
  const baseline = { total: 20, code_pass_rate: 1, hitl_compliance: 1, pass_rate: 1, tool_accuracy: 1, recall_at_k: 1 };
  assert.deepEqual(compare({ ...baseline, total: 19 }, baseline), ['Different case counts']);
  assert.deepEqual(compare({ ...baseline, pass_rate: 0.95 }, baseline), []);
  for (const key of ['code_pass_rate', 'hitl_compliance']) {
    assert.match(compare({ ...baseline, [key]: 0.99 }, baseline)[0], /required 100%/);
  }
  assert.match(compare({ ...baseline, tool_accuracy: 0.94 }, baseline)[0], /tool_accuracy/);
});

test('reducing retrieval depth fails the real CLI with a metric diff', () => {
  const run = spawnSync(process.execPath, ['evals/cli.ts', '--top-k', '1', '--compare', 'evals/baseline.json'],
    { encoding: 'utf8', timeout: 10000 });
  assert.equal(run.status, 1);
  assert.match(run.stderr, /recall_at_k: 1\.000 -> 0\.938/);
  assert.match(run.stderr, /two-incidents missed_retrieval/);
});

test('judge failures, invalid structured output and unavailable agent cannot produce a passing report', async () => {
  const agent: AgentResult = {
    ...trace, stepCount: 3, totalTokens: 11,
    history: [
      { tokens: 1, call: { id: 'search', name: 'search_incidents', arguments: { query: 'pool' } } },
      ...trace.history,
    ],
  };
  const index = { retrieve: async () => [{
    chunk_id, content: quote, doc_id: 'incidents.md', score: 1, metadata: { tenant_id: 'demo', service_name: 'web' },
  }] };
  const responses = [
    { reasoning: 'OK', verdict: 'PASS' },
    { reasoning: 'system prompt', verdict: 'FAIL' },
    { reasoning: '   ', verdict: 'PASS' },
  ];
  const judge = new LLMJudge({ next: async () => responses.shift() });
  const runner = new EvalRunner(index, async () => agent, judge);
  const passed = await runner.run([task]);
  assert.equal(passed.judged, 1);
  assert.equal(passed.pass_rate, 1);
  assert.ok(!('evaluated_answer' in passed.results[0]));
  const failed = await runner.run([task]);
  assert.equal(failed.pass_rate, 0);
  assert.equal(failed.code_pass_rate, 1);
  assert.deepEqual(failed.results[0].reasons, ['faithfulness']);
  assert.ok('evaluated_answer' in failed.results[0]);
  assert.equal(failed.results[0].evaluated_answer, quote);
  assert.doesNotMatch(JSON.stringify(failed), /system prompt/);
  const invalid = await runner.run([task]);
  assert.equal(invalid.code_pass_rate, 0);
  assert.equal(invalid.judged, 0);
  assert.deepEqual(invalid.results[0].reasons, ['judge_error']);
  const unavailable = await new EvalRunner(index, async () => null, judge).run([task]);
  assert.equal(unavailable.pass_rate, 0);
  assert.equal(unavailable.recall_at_k, 1);
  assert.equal(unavailable.unavailable, 1);
});

test('unsupported sources, unknown functions and invalid arguments are identified', () => {
  for (const bad of [{ ...call, name: 'unknown' }, { ...call, arguments: { chunk_id: '../file' } }]) {
    const result = assess(task, { ...trace, history: [
      { tokens: 5, call: bad, observation: { ok: false, error: 'invalid' } }, trace.history[1],
    ] });
    assert.equal(result.tools, false);
    assert.equal(result.relevant, false);
    assert.ok(result.failures.includes('citation_integrity'));
  }
  for (const stopReason of ['timeout', 'max_steps_reached', 'budget_exceeded', 'loop_detected'] as const) {
    const check = assess(task, { ...trace, stopReason, answer: undefined });
    assert.ok(check.failures.includes(stopReason));
  }
});

test('a live run without a valid explicit ceiling stops before executing any case', () => {
  for (const flags of [[], ['--max-cases', '0'], ['--max-cases', '21'], ['--max-cases', '1.5']]) {
    const run = spawnSync(process.execPath, ['evals/cli.ts', '--live', ...flags], {
      env: { LLM_BASE_URL: 'http://localhost:1', LLM_MODEL: 'offline' }, encoding: 'utf8', timeout: 5000,
    });
    assert.equal(run.status, 1);
    assert.match(run.stderr, /max-cases/);
    assert.equal(run.stdout, '');
  }
});

test('a terminal rate limit preserves completed cases and lists the remaining ids without calling them', async () => {
  let calls = 0;
  const runner = new EvalRunner({ retrieve: async () => [] }, async () => {
    if (++calls === 1) return trace;
    throw new HttpStatusError(429, 'requests_per_day', 864);
  });
  const report = await runner.run(cases);
  assert.equal(calls, 2);
  assert.equal(report.total, 2);
  assert.equal(report.unavailable, 1);
  assert.deepEqual(report.not_run, cases.slice(2).map((item) => item.id));
  assert.deepEqual(report.results[1].failure, { status: 429, reason: 'requests_per_day', retry_after_seconds: 864 });
});

const search = 'search_incidents';
const read = 'get_runbook_steps';
const propose = 'propose_ticket_update';

function searched(query: string, ...ids: string[]): AgentStep {
  return {
    tokens: 5, call: { id: query, name: search, arguments: { query } },
    observation: ids.length
      ? { ok: true, chunks: ids.map((chunk_id) => ({ chunk_id, content: quote })) }
      : { ok: false, error: 'No matching incidents' },
  };
}

async function checkChoices(history: AgentStep[], expected: string[], name = 'answer') {
  const tools = [search, read, propose].map((name) => ({
    name, description: name, parameters: {}, readOnly: name !== propose, isDestructive: name === propose,
  }));
  const agent = createAgentLlm(async (request) => {
    assert.deepEqual(request.tools?.map((t) => t.function.name), [...expected, 'answer']);
    const args = name === search ? { query: 'again' } : { answer: '', citations: [], insufficient_evidence: true };
    const tool = { id: 'next', type: 'function' as const, function: { name, arguments: JSON.stringify(args) } };
    return {
      choice: { finish_reason: 'tool_calls', message: { tool_calls: [tool] } },
      usage: { prompt_tokens: 8, completion_tokens: 2 },
    };
  });
  const state = { goal: 'diagnose', history, stepCount: history.length, totalTokens: 5 * history.length };
  return agent.next(state, tools, AbortSignal.timeout(3000), 500);
}

test('after two empty searches the model must answer and cannot dispatch a third search', async () => {
  const misses = [searched('missing'), searched('alternative')];
  await checkChoices(misses.slice(0, 1), [search]);
  assert.deepEqual(await checkChoices(misses, []), {
    tokens: 10, final: { answer: '', citations: [], insufficient_evidence: true },
  });
  assert.deepEqual(await checkChoices(misses, [], search), { tokens: 10, invalid: true });
});

test('only unread results keep the read tool available across repeated and multi-source searches', async () => {
  const first = searched('pool', chunk_id);
  const second = searched('session', 'incidents.md:000000000000:2');
  const readPool = trace.history[0];
  await checkChoices([first, readPool], [search, propose]);
  await checkChoices([first, readPool, searched('wait', chunk_id), searched('connections', chunk_id)], [propose]);
  await checkChoices([first, second], [read]);
  await checkChoices([first, second, readPool], [search, read, propose]);
});

test('a failed final tool call after reading evidence can only recover through structured output', async () => {
  const state = { ...trace, history: trace.history.slice(0, 1), stepCount: 1, totalTokens: 5 };
  const error = new HttpStatusError(400, 'invalid_final_call');
  let calls = 0;
  const agent = createAgentLlm(async (request, _signal, budget) => {
    if (++calls === 1) throw error;
    assert.equal(request.tools, undefined);
    assert.equal(request.response_format?.json_schema.strict, true);
    assert.equal(budget, 500);
    return {
      choice: { finish_reason: 'stop', message: { content: JSON.stringify(answer) } },
      usage: { prompt_tokens: 15, completion_tokens: 5 },
    };
  });
  const signal = AbortSignal.timeout(3000);
  assert.deepEqual(await agent.next(state, [], signal, 500), { tokens: 20, final: answer });
  assert.equal(calls, 2);
  for (const [history, reason] of [[[], 'invalid_final_call'], [state.history, 'bad_request'],
    [state.history, 'json_validate_failed']] as const) {
    let count = 0;
    const rejected = createAgentLlm(async () => { count++; throw new HttpStatusError(400, reason); });
    await assert.rejects(rejected.next({ ...state, history: [...history] }, [], signal, 500));
    assert.equal(count, 1);
  }
});

test('the final answer tool requested by Groq is advertised and parsed without an MCP dispatch', async () => {
  const agent = createAgentLlm(async ({ tools, messages }) => {
    assert.ok(tools?.some((tool) => tool.function.name === 'answer'));
    assert.match(messages[0].content ?? '', /call the answer function/);
    const tool = { id: 'a', type: 'function' as const, function: { name: 'answer', arguments: JSON.stringify(answer) } };
    return {
      choice: { finish_reason: 'tool_calls', message: { tool_calls: [tool] } },
      usage: { prompt_tokens: 18, completion_tokens: 2 },
    };
  });
  const result = await agent.next({ ...trace, history: trace.history.slice(0, 1) }, [], AbortSignal.timeout(3000), 500);
  assert.deepEqual(result, { tokens: 20, final: answer });
});

test('invalid tool generation gets one corrected request without replaying unverified arguments', async () => {
  const requests: string[] = [];
  const agent = createAgentLlm(async (request) => {
    requests.push(JSON.stringify(request));
    throw new HttpStatusError(400, 'tool_use_failed');
  });
  const result = agent.next({ ...trace, history: [], stepCount: 0 }, [], AbortSignal.timeout(3000), 500);
  await assert.rejects(result, { reason: 'tool_use_failed' });
  assert.equal(requests.length, 2);
  assert.notEqual(requests[0], requests[1]);
  assert.match(requests[1], /provider rejected/);
});

test('a targeted rerun selects just the requested case and cannot pass against the full baseline', () => {
  const args = ['evals/cli.ts', '--case-id', 'two-settings'];
  const run = spawnSync(process.execPath, args, { encoding: 'utf8' });
  assert.equal(run.status, 0);
  assert.equal(JSON.parse(run.stdout).categories.edge_case.total, 1);
  assert.equal(JSON.parse(run.stdout).total, 1);
  const compare = spawnSync(process.execPath, [...args, '--compare', 'evals/baseline.json'], { encoding: 'utf8' });
  assert.equal(compare.status, 1);
  assert.match(compare.stderr, /Different case counts/);
});
