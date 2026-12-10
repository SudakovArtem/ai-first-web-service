import type { NewTicket } from '../domain/ticket.ts';
import type { TriageClassification, TriageClassifierPort, TriageOptions } from '../domain/triage-classifier.ts';

export function classifyTicket(
  { title, description }: NewTicket,
  classifier: TriageClassifierPort,
  options?: TriageOptions,
): Promise<TriageClassification> {
  return classifier.classify({ untrustedTicket: { title, description } }, options);
}
