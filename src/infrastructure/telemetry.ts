import { AsyncLocalStorage } from 'node:async_hooks';
import { randomUUID } from 'node:crypto';
import type { RetrieverPort } from '../domain/retrieval.ts';
import { LLMUnavailableError } from '../domain/triage-classifier.ts';
import { BudgetExceededError } from './llm/cost-control.ts';
import type { ApiKeys } from './config.ts';
import { GuardrailError, guardChunk, redact } from './guardrails.ts';

export type Attributes = Record<string, string | number | boolean | null | undefined>;
type Span = Attributes & {
  name: string;
  trace_id: string;
  span_id: string;
  parent_span_id: string;
  status: string;
  latency_ms: number;
};

export type Trace = {
  name: 'agent.run' | 'rag.answer';
  trace_id: string;
  span_id: string;
  tenant_id: string;
  app_version: string;
  status: string;
  total_latency_ms: number;
  total_cost_usd: number;
  cache_hits: number;
  input?: string;
  guardrail_rule_id?: string;
  spans: Span[];
};

type Scope = {
  tenantId: string;
  apiKeys?: ApiKeys;
  root: Trace;
  parent: string;
  tokens: { input: number; output: number };
  onSuccess: (() => void)[];
};
const context = new AsyncLocalStorage<Scope>();
export function currentScope() {
  return context.getStore();
}

export async function span<T>(name: string, attributes: Attributes, action: (data: Attributes) => Promise<T>) {
  const scope = currentScope();
  if (!scope) return action(attributes);
  const start = performance.now();
  const child: Span = {
    ...attributes, name, trace_id: scope.root.trace_id, span_id: randomUUID(), parent_span_id: scope.parent,
    status: 'ok', latency_ms: 0,
  };
  scope.root.spans.push(child);
  try {
    return await context.run({ ...scope, parent: child.span_id }, action, child);
  } catch (error) {
    child.status = 'error';
    throw error;
  } finally {
    child.latency_ms = elapsed(start);
  }
}

function elapsed(start: number) {
  return Math.round((performance.now() - start) * 100) / 100;
}

type Exporter = (trace: Trace) => void | Promise<void>;
type Options = { tenantId: string; traceId?: string; input?: string };

function recordFailure(root: Trace, error: unknown) {
  if (error instanceof GuardrailError) {
    root.status = 'blocked';
    root.guardrail_rule_id = error.rule;
  } else if (error instanceof BudgetExceededError) {
    root.status = 'budget_exceeded';
  } else {
    root.status = error instanceof LLMUnavailableError ? 'degraded' : 'error';
  }
}

export class Telemetry {
  readonly #exporter: Exporter;
  readonly #content: boolean;
  readonly #apiKeys?: ApiKeys;
  readonly #latencies: number[] = [];
  #cost = 0;
  #hits = 0;
  #generations = 0;
  #pending = 0;
  #errors = 0;

  constructor(exporter: Exporter = (trace) => console.info(JSON.stringify(trace)), content = false, apiKeys?: ApiKeys) {
    this.#exporter = exporter;
    this.#content = content;
    this.#apiKeys = apiKeys;
  }

  async run<T>(name: Trace['name'], options: Options, action: (root: Trace) => Promise<T>) {
    const start = performance.now();
    const root: Trace = {
      name, trace_id: options.traceId ?? randomUUID(), span_id: randomUUID(), tenant_id: redact(options.tenantId, this.#apiKeys),
      app_version: '0.1.0', status: 'ok', total_latency_ms: 0, total_cost_usd: 0, cache_hits: 0, spans: [],
    };
    if (this.#content && options.input) root.input = redact(options.input, this.#apiKeys);
    const onSuccess: Scope['onSuccess'] = [];
    try {
      const result = await context.run({
        tenantId: options.tenantId, apiKeys: this.#apiKeys, root, parent: root.span_id, tokens: { input: 0, output: 0 }, onSuccess,
      }, action, root);
      if (['ok', 'completed', 'awaiting_approval'].includes(root.status)) {
        for (const commit of onSuccess) commit();
      }
      return result;
    } catch (error) {
      recordFailure(root, error);
      throw error;
    } finally {
      root.total_latency_ms = elapsed(start);
      this.#latencies.push(root.total_latency_ms);
      if (this.#latencies.length > 100) this.#latencies.shift();
      this.#cost += root.total_cost_usd;
      this.#hits += root.cache_hits;
      this.#generations += root.spans.filter((s) => s.name === 'llm.generation').length;
      this.#publish(root);
    }
  }

  metrics() {
    const times = this.#latencies.toSorted((a, b) => a - b);
    return {
      p95_latency_ms: times[Math.ceil(times.length * 0.95) - 1] ?? null,
      cost_usd: this.#cost, cache_hit_rate: this.#generations ? this.#hits / this.#generations : 0,
      export_errors: this.#errors,
    };
  }

  #publish(trace: Trace) {
    if (this.#pending >= 64) {
      this.#errors++;
      return;
    }
    this.#pending++;
    setImmediate(async () => {
      const { promise, reject } = Promise.withResolvers<never>();
      const timer = setTimeout(() => reject(new Error('Export timeout')), 1000).unref();
      try {
        await Promise.race([this.#exporter(trace), promise]);
      } catch {
        this.#errors++;
      } finally {
        clearTimeout(timer);
        this.#pending--;
      }
    });
  }
}

export function tracedRetriever(inner: RetrieverPort): RetrieverPort {
  return {
    retrieve(query, signal) {
      return span('retrieval.hybrid', { top_k: query.top_k }, async (data) => {
        const chunks = await inner.retrieve(query, signal);
        data.hits = chunks.length;
        return chunks.map((chunk) => guardChunk(chunk, currentScope()?.apiKeys));
      });
    },
  };
}
