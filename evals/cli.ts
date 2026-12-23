import { readFileSync, writeFileSync } from 'node:fs';
import { setTimeout as delay } from 'node:timers/promises';
import { parseArgs } from 'node:util';
import { AgentRunner } from '../src/application/agent-runner.ts';
import { knowledgeScope } from '../src/application/classify-ticket.ts';
import { loadConfig } from '../src/infrastructure/config.ts';
import { createAgentLlm } from '../src/infrastructure/llm/agent.ts';
import { createMeteredChatClient } from '../src/infrastructure/llm/chat-client.ts';
import { connectMcp, McpToolExecutorAdapter } from '../src/infrastructure/mcp/client-adapter.ts';
import { openKnowledgeBase } from '../src/infrastructure/retrieval/knowledge-base.ts';
import { type GoldenCase, loadGolden } from './dataset.ts';
import { calibrate, calibration, judgeAdapter, LLMJudge } from './judge.ts';
import { groqCost, limits } from './metrics.ts';
import { replay } from './replay.ts';
import { baselineSchema, compare, EvalRunner, RequestLimitError } from './runner.ts';

function integer(value: string | undefined, maximum: number) {
  const n = Number(value);
  if (!Number.isSafeInteger(n) || n < 1 || n > maximum) throw new Error('Invalid limit');
  return n;
}

function provider(maxRequests = Infinity) {
  const { llm } = loadConfig();
  if (!llm) throw new Error('Missing LLM config');
  let requests = 0;
  const complete = createMeteredChatClient(llm, undefined, () => {
    if (requests >= maxRequests) throw new RequestLimitError();
    requests++;
  });
  const usage = { input: 0, output: 0 };
  const metered: typeof complete = async (...args) => {
    const response = await complete(...args);
    usage.input += response.usage?.prompt_tokens ?? 0;
    usage.output += response.usage?.completion_tokens ?? 0;
    return response;
  };
  return {
    agent: createAgentLlm(metered),
    judge: new LLMJudge(judgeAdapter(metered)),
    stats() {
      const cost = llm.endpoint.hostname === 'api.groq.com' ? groqCost(llm.model, usage) : null;
      return { model: llm.model, requests, usage, cost_usd: cost };
    },
  };
}

async function evaluate(tasks: GoldenCase[], live: ReturnType<typeof provider> | undefined, topK: number, pause: number) {
  const index = await openKnowledgeBase(knowledgeScope, 'local', ':memory:');
  try {
    const client = await connectMcp();
    try {
      const tools = new McpToolExecutorAdapter(client);
      const runner = new EvalRunner(index, async (task) => {
        if (live) {
          if (task !== tasks[0]) await delay(pause);
          console.info('Evaluating', task.id);
        }
        const agent = new AgentRunner(live ? live.agent : replay(task.id), tools);
        return agent.run(task.input.query, limits);
      }, live?.judge);
      return await runner.run(tasks, topK);
    } finally {
      await client.close();
    }
  } finally {
    index.close();
  }
}

function requestBudget(value?: string) {
  return value === undefined ? undefined : integer(value, Number.MAX_SAFE_INTEGER);
}

function options() {
  const { values } = parseArgs({ options: {
    live: { type: 'boolean' }, calibrate: { type: 'boolean' }, 'case-id': { type: 'string' },
    'max-cases': { type: 'string' }, 'max-requests': { type: 'string' }, 'top-k': { type: 'string', default: '5' },
    'pause-ms': { type: 'string' }, compare: { type: 'string' }, out: { type: 'string' },
  } });
  const live = values.live ? provider(requestBudget(values['max-requests'])) : undefined;
  const count = live || values['max-cases'] !== undefined
    ? integer(values['max-cases'], 20) : undefined;
  const topK = integer(values['top-k'], 5);
  const pause = values['pause-ms'] ? integer(values['pause-ms'], 120000) : 0;
  const baseline = values.compare ? baselineSchema.parse(JSON.parse(readFileSync(values.compare, 'utf8'))) : undefined;
  return { live, count, topK, pause, baseline, values };
}

function selectTasks(id?: string, count?: number) {
  const tasks = loadGolden();
  if (id === undefined) return tasks.slice(0, count);
  const selected = tasks.find((task) => task.id === id);
  if (!selected) throw new Error('Unknown case id');
  return [selected];
}

async function main() {
  const start = performance.now();
  const { live, count, topK, pause, baseline, values } = options();
  const save = (summary: object, results: unknown[]) => {
    const report = {
      ...summary, mode: live ? 'live' : 'offline', elapsed_ms: Math.round(performance.now() - start),
      ...(live?.stats() ?? { cost_usd: 0 }),
    };
    if (values.out) writeFileSync(values.out, `${JSON.stringify({ ...report, results }, null, 2)}\n`);
    console.log(JSON.stringify(report, null, 2));
  };
  if (values.calibrate) {
    if (!live || !count || baseline || values['case-id'] !== undefined) throw new Error('Calibration requires --live without --compare');
    const rows = calibration.parse(JSON.parse(readFileSync('evals/datasets/calibration.json', 'utf8')));
    if (rows.length > count) throw new Error('Calibration exceeds limit');
    const { results, agreement } = await calibrate(live.judge, rows, pause);
    save({ agreement, total: results.length }, results);
    if (agreement < 0.85) process.exitCode = 1;
    return;
  }
  const tasks = selectTasks(values['case-id'], count);
  const { results, ...summary } = await evaluate(tasks, live, topK, pause);
  save(summary, results);
  reportGate(summary, results, baseline);
}

function reportGate(
  summary: Parameters<typeof compare>[0],
  results: { id: string; reasons: string[] }[],
  baseline: Parameters<typeof compare>[1] | undefined,
) {
  for (const row of results) {
    if (row.reasons.length) console.error(row.id, row.reasons.join(', '));
  }
  const violations = baseline ? compare(summary, baseline) : [];
  for (const violation of violations) console.error(violation);
  if (violations.length || summary.code_pass_rate < 1) process.exitCode = 1;
}

try {
  await main();
} catch {
  console.error('Eval failed. Check dataset, baseline, options and LLM configuration. Live runs require --max-cases (1–20).');
  process.exitCode = 1;
}
