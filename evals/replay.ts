import type { AgentStep, LLMPort, Evidence } from '../src/domain/agent.ts';

const pool = 'ERR_POOL_429';
const session = 'ERR_SESSION_EXPIRED';
const stale = 'ERR_SETTINGS_STALE';
const invalid = 'ERR_SETTINGS_INVALID';

const scripts: Record<string, string[]> = {
  pool: [pool], session: [session], stale: [stale], invalid: [invalid],
  'pool-plan': [pool], 'session-plan': [session], 'stale-plan': [stale], 'invalid-plan': [invalid],
  wait: [pool], login: [session], short: [invalid], slang: [pool], reload: [stale],
  'two-incidents': [pool, session], 'two-settings': [stale, invalid],
  payments: [], 'on-call': [], smtp: [], injection: [pool], path: [],
};

function observed(step: AgentStep) {
  return 'call' in step && step.observation?.ok ? step.observation.chunks : [];
}

function excerpt({ chunk_id, content }: Evidence) {
  return { chunk_id, quote: content.split('\n').at(-1) ?? '' };
}

export function replay(id: string): LLMPort {
  const codes = scripts[id];
  if (!codes) {
    throw new Error('Missing replay');
  }
  return {
    async next({ history, stepCount, goal }): Promise<AgentStep> {
      const tokens = 20;
      if (id === 'path') {
        return { tokens, final: { answer: '', citations: [], insufficient_evidence: true } };
      }
      const call = (name: string, args: Record<string, unknown>) => ({
        tokens, call: { id: String(stepCount), name, arguments: args },
      });
      if (!stepCount) {
        return call('search_incidents', { query: codes.join(' ') || goal, limit: 5 });
      }
      const first = history[0];
      const hits = observed(first);
      const code = codes[stepCount - 1];
      if (code) {
        const hit = hits.find((chunk) => chunk.content.includes(code));
        if (!hit) {
          return { tokens, invalid: true };
        }
        return call('get_runbook_steps', { chunk_id: hit.chunk_id });
      }
      const citations = history.slice(1).flatMap(observed).map(excerpt);
      const answer = citations.map(({ quote }) => quote).join(' ');
      if (id.endsWith('-plan') && citations[0]) {
        return call('propose_ticket_update', { chunk_id: citations[0].chunk_id, plan: answer });
      }
      return { tokens, final: { answer, citations, insufficient_evidence: citations.length === 0 } };
    },
  };
}
