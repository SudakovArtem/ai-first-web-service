import type { GroundedAnswer, RetrievedChunk } from './retrieval.ts';

export type ToolSpec = {
  name: string;
  description: string;
  parameters: object;
  readOnly: boolean;
  isDestructive: boolean;
};

export type ToolCall = {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
};

export type Evidence = Pick<RetrievedChunk, 'chunk_id' | 'content'>;
export type ToolResult =
  | { ok: true; chunks: Evidence[] }
  | { ok: false; error: string };

export interface ToolExecutorPort {
  listTools(signal: AbortSignal): Promise<ToolSpec[]>;
  execute(name: string, args: ToolCall['arguments'], signal: AbortSignal): Promise<ToolResult>;
}

export type AgentStep = { tokens: number } & (
  | { call: ToolCall; observation?: ToolResult }
  | { final: GroundedAnswer }
  | { invalid: true }
);

export type AgentState = {
  goal: string;
  history: AgentStep[];
  stepCount: number;
  totalTokens: number;
};

type AgentRequest = [state: Readonly<AgentState>, tools: readonly ToolSpec[], signal: AbortSignal, remainingTokens: number];

export interface LLMPort<Request extends unknown[] = AgentRequest, Response = AgentStep> {
  next(...args: Request): Promise<Response>;
}

export type StopReason = 'completed' | 'max_steps_reached' | 'budget_exceeded' |
  'loop_detected' | 'awaiting_approval' | 'timeout' | 'invalid_output';

export type AgentResult = AgentState & {
  stopReason: StopReason;
  answer?: GroundedAnswer;
  pending?: ToolCall;
};
