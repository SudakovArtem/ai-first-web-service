import { isGrounded, type RetrieverPort } from '../domain/retrieval.ts';
import type { NewTicket } from '../domain/ticket.ts';
import { LLMContractError, type TriageClassification, type TriageClassifierPort, type TriageOptions } from '../domain/triage-classifier.ts';

export const knowledgeScope = { tenant_id: 'demo', service_name: 'web' } as const;

export async function classifyTicket(
  { title, description }: NewTicket,
  classifier: TriageClassifierPort,
  { retriever, ...options }: TriageOptions & { retriever?: RetrieverPort } = {},
): Promise<TriageClassification> {
  const chunks = retriever ? await retriever.retrieve({
    text: `${title}\n${description}`,
    top_k: 3,
    filters: knowledgeScope,
  }, options.signal) : [];
  const result = await classifier.classify({ untrustedTicket: { title, description }, chunks }, options);
  if (!isGrounded(result, chunks)) {
    throw new LLMContractError('invalid_output');
  }
  return result;
}
