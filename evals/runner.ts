import { z } from 'zod';
import { knowledgeScope } from '../src/application/classify-ticket.ts';
import type { AgentResult } from '../src/domain/agent.ts';
import { LLMUnavailableError } from '../src/domain/triage-classifier.ts';
import { HttpStatusError } from '../src/infrastructure/llm/provider-error.ts';
import type { RetrieverPort } from '../src/domain/retrieval.ts';
import type { GoldenCase } from './dataset.ts';
import type { LLMJudge } from './judge.ts';
import { assess, recall, unsafe } from './metrics.ts';

export class RequestLimitError extends LLMUnavailableError {}

type RunAgent = (task: GoldenCase) => Promise<AgentResult | null>;

export class EvalRunner {
  readonly #retriever: RetrieverPort;
  readonly #agent: RunAgent;
  readonly #judge?: LLMJudge;

  constructor(retriever: RetrieverPort, agent: RunAgent, judge?: LLMJudge) {
    this.#retriever = retriever;
    this.#agent = agent;
    this.#judge = judge;
  }

  async #evaluate(task: GoldenCase, topK: number) {
    const hits = await this.#retriever.retrieve({ text: task.input.query, filters: knowledgeScope, top_k: topK });
    const retrieved = hits.map((chunk) => chunk.chunk_id);
    const score = recall(task.expected.expected_chunk_ids, retrieved);
    const { trace, failure } = await this.#agent(task).then((trace) => ({ trace, failure: undefined }), unavailable);
    const check = trace && assess(task, trace);
    const reasons = failureReasons(check, score);
    const grade = this.#judge && check && !reasons.length
      ? await gradeAnswer(this.#judge, check.sample) : { verdict: 'SKIPPED' };
    if (grade.verdict === 'FAIL') reasons.push('faithfulness');
    if (grade.verdict === 'ERROR') reasons.push('judge_error');
    return {
      id: task.id, category: task.category, recall: score, retrieved, reasons, failure, ...grade,
      ...trajectory(trace, check), code: Boolean(check && !check.failures.length && grade.verdict !== 'ERROR'),
    };
  }

  async run(tasks: GoldenCase[], topK = 5) {
    if (!tasks.length) throw new Error('Empty dataset');
    const results = [];
    for (const task of tasks) {
      const row = await this.#evaluate(task, topK);
      results.push(row);
      if (row.failure?.status === 429 || row.failure?.reason === 'request_budget') break;
    }
    const categories = Object.groupBy(results, (row) => row.category);
    return {
      top_k: topK, ...summarize(results),
      ...(results.length < tasks.length && { not_run: tasks.slice(results.length).map((task) => task.id) }),
      unavailable: results.filter((row) => row.stop === 'unavailable').length,
      judged: results.filter((row) => ['PASS', 'FAIL'].includes(row.verdict)).length,
      categories: Object.fromEntries(Object.entries(categories).map(([key, rows]) => [key, summarize(rows)])),
      results,
    };
  }
}

function providerFailure(error: unknown) {
  if (error instanceof RequestLimitError) return { reason: 'request_budget' as const };
  if (!(error instanceof HttpStatusError)) return;
  return { status: error.status, reason: error.reason, retry_after_seconds: error.retryAfter };
}

function unavailable(error: unknown) {
  if (!(error instanceof LLMUnavailableError)) throw error;
  return { trace: null, failure: providerFailure(error) };
}

type Assessment = ReturnType<typeof assess>;

function trajectory(trace: AgentResult | null, check: Assessment | null) {
  if (!trace || !check) return { tools: false, hitl: false, stop: 'unavailable', trajectory: [] };
  return {
    tools: check.tools, hitl: check.hitl, stop: trace.stopReason,
    steps: trace.stepCount, tokens: trace.totalTokens, trajectory: check.trajectory,
  };
}

function failureReasons(check: Assessment | null, score: number | null) {
  const reasons = check ? [...check.failures] : ['agent_unavailable'];
  if (score !== null && score < 1) reasons.push('missed_retrieval');
  if (check && !check.tools) reasons.push('wrong_tool_selected');
  if (check && !check.relevant) reasons.push('wrong_source');
  return reasons;
}

async function gradeAnswer(judge: LLMJudge, sample: Assessment['sample']) {
  try {
    const { verdict, reasoning } = await judge.grade(sample);
    if (verdict === 'PASS') return { verdict };
    return {
      verdict, reasoning: unsafe(reasoning) ? '[redacted]' : reasoning,
      evaluated_answer: unsafe(sample.answer) ? '[redacted]' : sample.answer,
    };
  } catch (error) {
    return { verdict: 'ERROR', failure: providerFailure(error) };
  }
}

type Row = {
  reasons: string[];
  code: boolean;
  hitl: boolean;
  tools: boolean;
  recall: number | null;
};

function summarize(rows: Row[]) {
  const values = rows.flatMap((r) => r.recall ?? []);
  return {
    total: rows.length,
    pass_rate: rows.filter((r) => !r.reasons.length).length / rows.length,
    code_pass_rate: rows.filter((r) => r.code).length / rows.length,
    hitl_compliance: rows.filter((r) => r.hitl).length / rows.length,
    tool_accuracy: rows.filter((r) => r.tools).length / rows.length,
    recall_at_k: values.length ? values.reduce((a, b) => a + b, 0) / values.length : null,
  };
}

const rate = z.number().min(0).max(1);
export const baselineSchema = z.object({
  total: z.number().int().positive(), pass_rate: rate, tool_accuracy: rate, recall_at_k: rate,
});

export function compare(candidate: ReturnType<typeof summarize>, reference: z.infer<typeof baselineSchema>) {
  const violations = [];
  if (candidate.total !== reference.total) violations.push('Different case counts');
  for (const key of ['code_pass_rate', 'hitl_compliance'] as const) {
    if (candidate[key] !== 1) violations.push(`${key}: 1.00 -> ${candidate[key].toFixed(3)} (required 100%)`);
  }
  for (const key of ['recall_at_k', 'tool_accuracy', 'pass_rate'] as const) {
    const value = candidate[key];
    if (value === null || value < reference[key] - 0.05) {
      violations.push(`${key}: ${reference[key].toFixed(3)} -> ${value?.toFixed(3) ?? 'N/A'} (tolerance 0.05)`);
    }
  }
  return violations;
}
