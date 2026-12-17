import { AgentRunner } from './application/agent-runner.ts';
import { loadConfig } from './infrastructure/config.ts';
import { createAgentLlm } from './infrastructure/llm/agent.ts';
import { createMeteredChatClient } from './infrastructure/llm/chat-client.ts';
import { connectMcp, McpToolExecutorAdapter } from './infrastructure/mcp/client-adapter.ts';

async function main() {
  const goal = process.argv.slice(2).join(' ').trim();
  const { llm } = loadConfig();
  if (!llm || !goal || goal.length > 2000) {
    console.error('Configure LLM_BASE_URL and LLM_MODEL and pass a synthetic incident (1–2000 characters).');
    process.exitCode = 1;
    return;
  }
  const client = await connectMcp();
  try {
    const runner = new AgentRunner(createAgentLlm(createMeteredChatClient(llm)), new McpToolExecutorAdapter(client));
    const { stopReason, stepCount, totalTokens, history, answer, pending } = await runner.run(goal);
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
  } finally {
    await client.close();
  }
}

try {
  await main();
} catch {
  console.error('Agent unavailable. Check the MCP server and provider configuration.');
  process.exitCode = 1;
}
