import { normalizeTicketText } from './ticket.ts';

export type SearchFilters = {
  tenant_id: string;
  service_name: string;
};

export type SearchQuery = {
  text: string;
  top_k: number;
  filters: SearchFilters;
};

export type RetrievedChunk = {
  chunk_id: string;
  doc_id: string;
  content: string;
  score: number;
  metadata: SearchFilters;
};

export interface RetrieverPort {
  retrieve(query: SearchQuery, signal?: AbortSignal): Promise<RetrievedChunk[]>;
}

export interface EmbeddingPort {
  readonly model: string;
  readonly dimensions: number;
  embed(text: string, signal?: AbortSignal): Promise<number[]>;
}

export type Citation = {
  chunk_id: string;
  quote: string;
};

export type GroundedAnswer = {
  answer: string;
  citations: Citation[];
  insufficient_evidence: boolean;
};

function httpRoutes(text: string) {
  const routes = text.match(/\b(?:GET|HEAD|POST|PUT|DELETE|CONNECT|OPTIONS|TRACE|PATCH)\s+\/[^\s`"'<>(),;]*/g) ?? [];
  return routes.map((route) => route.replace(/\s+/, ' ').replace(/[.:!?]+$/, ''));
}

export function isGrounded(
  { answer, citations, insufficient_evidence }: GroundedAnswer,
  chunks: readonly Pick<RetrievedChunk, 'chunk_id' | 'content'>[],
): boolean {
  if (insufficient_evidence) {
    return answer === '' && citations.length === 0;
  }
  if (!normalizeTicketText(answer) || !citations.length) {
    return false;
  }
  const citedSources = [];
  for (const { chunk_id, quote } of citations) {
    const source = chunks.find((chunk) => chunk.chunk_id === chunk_id);
    if (!normalizeTicketText(quote) || !source?.content.includes(quote)) {
      return false;
    }
    citedSources.push(source.content);
  }
  const routes = new Set(citedSources.flatMap(httpRoutes));
  return httpRoutes(answer).every((route) => routes.has(route));
}
