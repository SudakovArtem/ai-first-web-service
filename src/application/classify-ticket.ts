import type { NewTicket } from '../domain/ticket.ts';
import { isTriageCategory, type TriageClassification, type TriageClassifierPort } from '../domain/triage-classifier.ts';

export async function classifyTicket(
  { title, description }: NewTicket,
  classifier: TriageClassifierPort,
): Promise<TriageClassification> {
  const result = await classifier.classify({ untrustedTicket: { title, description } });

  if (typeof result === 'object' && result !== null && Reflect.ownKeys(result).length === 1) {
    const category: unknown = Object.getOwnPropertyDescriptor(result, 'category')?.value;

    if (isTriageCategory(category)) {
      return { category };
    }
  }

  throw new Error('Invalid ticket classification');
}
