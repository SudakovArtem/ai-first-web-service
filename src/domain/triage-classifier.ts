import type { GroundedAnswer, RetrievedChunk } from './retrieval.ts';
import { type NewTicket, normalizeTicketText } from './ticket.ts';

export const triageCategories = ['frontend', 'backend', 'needs-investigation'] as const;
export const triageSeverities = ['low', 'medium', 'high', 'critical'] as const;

export type TriageClassification = GroundedAnswer & {
  reasoning: string;
  severity: (typeof triageSeverities)[number];
  category: (typeof triageCategories)[number];
  summary: string;
  suggested_actions: string[];
  confidence: number;
};

export const minimumRoutingConfidence = 0.6;

export function canRouteClassification({ category, confidence }: TriageClassification): boolean {
  return confidence >= minimumRoutingConfidence || category === 'needs-investigation';
}

export function hasDistinctActions({ suggested_actions }: TriageClassification): boolean {
  const normalized = suggested_actions.map((action) => normalizeTicketText(action).toLowerCase());
  return new Set(normalized).size === normalized.length;
}

export type TriageProgress =
  | { event: 'tool_start'; tool: string }
  | { event: 'tool_result'; tool: string; ok: boolean }
  | { event: 'validation_retry' };

export type TriageOptions = {
  signal?: AbortSignal;
  onProgress?: (progress: TriageProgress) => void;
};

export interface TriageClassifierPort {
  classify(input: {
    untrustedTicket: Readonly<NewTicket>;
    chunks: readonly RetrievedChunk[];
  }, options?: TriageOptions): Promise<TriageClassification>;
}

export class LLMContractError extends Error {
  readonly code: 'refusal' | 'truncated' | 'invalid_output' | 'tool_limit';

  constructor(code: LLMContractError['code']) {
    super(code);
    this.name = 'LLMContractError';
    this.code = code;
  }
}

export class LLMUnavailableError extends Error {
  constructor() {
    super('LLM provider unavailable');
    this.name = 'LLMUnavailableError';
  }
}
