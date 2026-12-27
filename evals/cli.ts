import { readFileSync, writeFileSync } from 'node:fs';
import { setTimeout as delay } from 'node:timers/promises';
import { parseArgs } from 'node:util';
import { z } from 'zod';
import { AgentRunner } from '../src/application/agent-runner.ts';
import { knowledgeScope } from '../src/application/classify-ticket.ts';
import { ConfigError, loadConfig } from '../src/infrastructure/config.ts';
import { guardInput, GuardrailError } from '../src/infrastructure/guardrails.ts';
import { HttpStatusError } from '../src/infrastructure/llm/chat-client.ts';
import { connectMcp, McpToolExecutorAdapter } from '../src/infrastructure/mcp/client-adapter.ts';
import { openKnowledgeBase } from '../src/infrastructure/retrieval/knowledge-base.ts';
import { type GoldenCase, loadGolden } from './dataset.ts';
import { calibrate, calibration } from './judge.ts';
import { limits } from './metrics.ts';
import { createEvalProvider } from './provider.ts';
import { replay } from './replay.ts';
import { baselineSchema, compare, EvalRunner, RequestLimitError } from './runner.ts';

class EvalOptionError extends Error {}

function integer(value: string | undefined, maximum: number, option: string) {
  const n = Number(value);
  if (!Number.isSafeInteger(n) || n < 1 || n > maximum) throw new EvalOptionError(`${option} requires 1–${maximum}`);
  return n;
}

function provider(maxRequests?: number) {
  const { llm } = loadConfig();
  if (!llm) throw new EvalOptionError('Missing LLM config');
  return createEvalProvider(llm, maxRequests);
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
        if (!live) return agent.run(task.input.query, limits);
        return live.telemetry.run('agent.run', { tenantId: knowledgeScope.tenant_id }, async (root) => {
          let goal: string;
          try {
            goal = guardInput(task.input.query);
          } catch (error) {
            if (!(error instanceof GuardrailError && error.rule === 'direct_injection')) throw error;
            root.status = 'blocked';
            root.guardrail_rule_id = error.rule;
            return { blocked: error.rule } as const;
          }
          const result = await agent.run(goal, limits);
          root.status = result.stopReason;
          return result;
        });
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
  return value === undefined ? undefined : integer(value, Number.MAX_SAFE_INTEGER, '--max-requests');
}

function options() {
  const { values } = parseArgs({ options: {
    live: { type: 'boolean' }, calibrate: { type: 'boolean' }, 'case-id': { type: 'string' },
    'max-cases': { type: 'string' }, 'max-requests': { type: 'string' }, 'top-k': { type: 'string', default: '5' },
    'pause-ms': { type: 'string' }, compare: { type: 'string' }, out: { type: 'string' },
  } });
  const live = values.live ? provider(requestBudget(values['max-requests'])) : undefined;
  const count = live || values['max-cases'] !== undefined
    ? integer(values['max-cases'], 20, '--max-cases') : undefined;
  const topK = integer(values['top-k'], 5, '--top-k');
  const pause = values['pause-ms'] ? integer(values['pause-ms'], 120000, '--pause-ms') : 0;
  const baseline = values.compare ? baselineSchema.parse(JSON.parse(readFileSync(values.compare, 'utf8'))) : undefined;
  return { live, count, topK, pause, baseline, values };
}

function selectTasks(id?: string, count?: number) {
  const tasks = loadGolden();
  if (id === undefined) return tasks.slice(0, count);
  const selected = tasks.find((task) => task.id === id);
  if (!selected) throw new EvalOptionError('Unknown case id');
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
    if (!live || !count || baseline || values['case-id'] !== undefined) throw new EvalOptionError('Calibration requires --live without --compare or --case-id');
    const rows = calibration.parse(JSON.parse(readFileSync('evals/datasets/calibration.json', 'utf8')));
    if (rows.length > count) throw new EvalOptionError(`Calibration needs --max-cases >= ${rows.length}`);
    const { results, agreement, holdout_agreement, calibration_agreement } = await calibrate(live.judge, rows, pause);
    save({ agreement, calibration_agreement, holdout_agreement, total: results.length }, results);
    if (agreement < 0.85 || calibration_agreement < 0.85) process.exitCode = 1;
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

function failureReason(error: unknown) {
  if (!(error instanceof Error)) return 'unknown error';
  if (error instanceof EvalOptionError || error instanceof ConfigError) return error.message;
  if (error instanceof RequestLimitError) return 'HTTP request limit reached';
  if (error instanceof HttpStatusError) return `HTTP ${error.status} (${error.reason ?? 'provider error'})`;
  if (error instanceof GuardrailError) return `guardrail blocked (${error.rule})`;
  return diagnostic(error);
}

function diagnostic(error: Error) {
  if (error instanceof z.ZodError) return `schema validation failed (${error.issues[0]?.code})`;
  if (error instanceof SyntaxError) return 'invalid JSON';
  if ('code' in error && typeof error.code === 'string' && /^[A-Z_]{1,60}$/.test(error.code)) return error.code;
  if (/^(?:Duplicate id at line \d+|Invalid judge completion|Missing justification|budget_exceeded)$/.test(error.message)) return error.message;
  return error instanceof TypeError ? 'type error' : 'unexpected error';
}

try {
  await main();
} catch (error) {
  console.error('Eval failed:', failureReason(error));
  process.exitCode = 1;
}
