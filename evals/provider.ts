import { type LlmConfig, providerKeys } from '../src/infrastructure/config.ts';
import { redact } from '../src/infrastructure/guardrails.ts';
import { createAgentLlm } from '../src/infrastructure/llm/agent.ts';
import { createMeteredChatClient, type Transport } from '../src/infrastructure/llm/chat-client.ts';
import { Telemetry } from '../src/infrastructure/telemetry.ts';
import { judgeAdapter, LLMJudge } from './judge.ts';
import { RequestLimitError } from './runner.ts';

export function createEvalProvider(llm: LlmConfig, maxRequests = Infinity, send?: Transport) {
  const keys = providerKeys(llm);
  let requests = 0;
  let cost = 0;
  let estimated = false;
  const usage = { input: 0, output: 0, cached: 0 };
  const metered = createMeteredChatClient({ ...llm, cache: false }, send, () => {
    if (requests >= maxRequests) throw new RequestLimitError();
    requests++;
  }, {
    allowFallback: false,
    onUsage(tokens, costUsd, costEstimated) {
      cost += costUsd;
      estimated ||= costEstimated;
      usage.input += tokens.input;
      usage.output += tokens.output;
      usage.cached += tokens.cached;
    },
  });
  return {
    agent: createAgentLlm(metered),
    telemetry: new Telemetry(undefined, false, keys),
    judge: new LLMJudge(judgeAdapter(metered)),
    stats() {
      return { model: redact(llm.model, keys), requests, usage, cost_usd: Number(cost.toPrecision(15)), cost_estimated: estimated };
    },
  };
}
