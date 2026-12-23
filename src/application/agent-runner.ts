import type { AgentResult, AgentState, AgentStep, LLMPort, ToolExecutorPort } from '../domain/agent.ts';
import { isGrounded } from '../domain/retrieval.ts';
import { LLMContractError } from '../domain/triage-classifier.ts';

function normalize(value: unknown): unknown {
  if (typeof value === 'string') {
    return value.trim().replace(/\s+/gu, ' ');
  }
  if (Array.isArray(value)) {
    return value.map(normalize);
  }
  if (value && typeof value === 'object') {
    const entries = Object.entries(value).sort(([a], [b]) => a.localeCompare(b));
    return Object.fromEntries(entries.map(([key, item]) => [key, normalize(item)]));
  }
  return value;
}

export function agentSources(history: AgentStep[]) {
  return history.flatMap((step) =>
    'call' in step && step.observation?.ok ? step.observation.chunks : [],
  ).map(({ chunk_id, content }) => ({
    chunk_id, content: content.replace(/ \[truncated\]$/, ''),
  })).sort((a, b) => b.content.length - a.content.length);
}

function recordStep(state: AgentState, step: AgentStep, budget: number): AgentResult | undefined {
  if (!Number.isSafeInteger(step.tokens) || step.tokens <= 0) {
    return { ...state, stopReason: 'invalid_output' };
  }
  state.history.push(step);
  state.stepCount++;
  state.totalTokens += step.tokens;
  const exhausted = 'call' in step ? state.totalTokens >= budget : state.totalTokens > budget;
  if (exhausted) {
    return { ...state, stopReason: 'budget_exceeded' };
  }
  if ('invalid' in step) {
    return { ...state, stopReason: 'invalid_output' };
  }
  if ('final' in step) {
    return isGrounded(step.final, agentSources(state.history))
      ? { ...state, stopReason: 'completed', answer: step.final }
      : { ...state, stopReason: 'invalid_output' };
  }
}

export class AgentRunner {
  readonly #llm: LLMPort;
  readonly #tools: ToolExecutorPort;

  constructor(llm: LLMPort, tools: ToolExecutorPort) {
    this.#llm = llm;
    this.#tools = tools;
  }

  async run(goal: string, { maxSteps = 6, maxTotalTokens = 12000, timeoutMs = 60000 } = {}): Promise<AgentResult> {
    if (![maxSteps, maxTotalTokens, timeoutMs].every((n) => Number.isSafeInteger(n) && n > 0)) {
      throw new RangeError('Agent limits must be positive integers');
    }
    const controller = new AbortController();
    const { signal } = controller;
    const state: AgentState = { goal, history: [], stepCount: 0, totalTokens: 0 };
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    const deadline = new Promise<AgentResult>((resolve) => {
      signal.addEventListener('abort', () => resolve({ ...state, stopReason: 'timeout' }), { once: true });
    });
    try {
      return await Promise.race([this.#runLoop(state, maxSteps, maxTotalTokens, signal), deadline]);
    } catch (error) {
      if (error instanceof LLMContractError) {
        return { ...state, stopReason: 'invalid_output' };
      }
      throw error;
    } finally {
      clearTimeout(timer);
    }
  }

  async #runLoop(state: AgentState, maxSteps: number, budget: number, signal: AbortSignal): Promise<AgentResult> {
    const tools = await this.#tools.listTools(signal);
    const seenCalls = new Set<string>();
    while (state.stepCount < maxSteps) {
      signal.throwIfAborted();
      const step = await this.#llm.next(state, tools, signal, budget - state.totalTokens);
      signal.throwIfAborted();
      const result = recordStep(state, step, budget);
      if (result) {
        return result;
      }
      if ('call' in step) {
        const key = JSON.stringify([step.call.name, normalize(step.call.arguments)]);
        if (seenCalls.has(key)) {
          return { ...state, stopReason: 'loop_detected' };
        }
        seenCalls.add(key);
        const tool = tools.find((candidate) => candidate.name === step.call.name);
        if (!tool) {
          step.observation = { ok: false, error: 'Choose a tool from the provided list.' };
          continue;
        }
        if (tool.isDestructive || !tool.readOnly) {
          return { ...state, stopReason: 'awaiting_approval', pending: step.call };
        }
        const observation = await this.#tools.execute(tool.name, step.call.arguments, signal);
        signal.throwIfAborted();
        step.observation = observation;
      }
    }
    return { ...state, stopReason: 'max_steps_reached' };
  }
}
