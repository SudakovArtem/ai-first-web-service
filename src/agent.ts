import { AgentRunner } from './application/agent-runner.ts';
import { knowledgeScope } from './application/classify-ticket.ts';
import { LLMUnavailableError } from './domain/triage-classifier.ts';
import { agentRequestLimit, loadConfig, providerKeys } from './infrastructure/config.ts';
import { guardInput, GuardrailError } from './infrastructure/guardrails.ts';
import { createAgentLlm } from './infrastructure/llm/agent.ts';
import { createMeteredChatClient } from './infrastructure/llm/chat-client.ts';
import { BudgetExceededError } from './infrastructure/llm/cost-control.ts';
import { connectMcp, McpToolExecutorAdapter } from './infrastructure/mcp/client-adapter.ts';
import { Telemetry } from './infrastructure/telemetry.ts';

async function main() {
  const goal = process.argv.slice(2).join(' ').trim();
  const { llm } = loadConfig();
  if (!llm || !goal || goal.length > 2000) {
    console.error('Configure LLM_BASE_URL and LLM_MODEL and pass a synthetic incident (1–2000 characters).');
    process.exitCode = 1;
    return;
  }
  const telemetry = new Telemetry(undefined, process.env.TRACE_CONTENT_ENABLED === 'true', providerKeys(llm));
  const maxRequests = agentRequestLimit();
  let attempts = 0;
  const timeoutMs = llm.fallback ? Math.min(llm.timeoutMs, 10000) : llm.timeoutMs;
  const complete = createMeteredChatClient({ ...llm, timeoutMs }, undefined, () => {
    if (++attempts > maxRequests) throw new BudgetExceededError();
  });
  const result = await telemetry.run('agent.run', { tenantId: knowledgeScope.tenant_id, input: goal }, async (root) => {
    const safeGoal = guardInput(goal, providerKeys(llm));
    const client = await connectMcp();
    try {
      const runner = new AgentRunner(createAgentLlm(complete), new McpToolExecutorAdapter(client));
      const run = await runner.run(safeGoal);
      root.status = run.stopReason;
      return run;
    } finally {
      await client.close();
    }
  });
  const { stopReason, stepCount, totalTokens, history, answer, pending } = result;
  const steps = history.map((step) => {
    if ('call' in step) {
      return { tokens: step.tokens, tool: step.call.name, observation: step.observation?.ok };
    }
    return { tokens: step.tokens, tool: 'final' in step ? 'final_answer' : undefined };
  });
  console.log(JSON.stringify({ stopReason, stepCount, totalTokens, steps, answer, pending: pending?.arguments }, null, 2));
  if (stopReason !== 'completed' && stopReason !== 'awaiting_approval') {
    process.exitCode = 1;
  }
}

try {
  await main();
} catch (error) {
  const stopReason = error instanceof LLMUnavailableError ? 'degraded'
    : error instanceof GuardrailError || error instanceof BudgetExceededError ? error.message : 'agent_unavailable';
  console.error(JSON.stringify({ stopReason }));
  process.exitCode = 1;
}
