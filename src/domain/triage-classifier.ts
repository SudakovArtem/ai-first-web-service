import type { NewTicket } from './ticket.ts';

const triageCategories = ['frontend', 'backend', 'needs-investigation'] as const;

export type TriageClassification = {
  category: (typeof triageCategories)[number];
};

export function isTriageCategory(value: unknown): value is TriageClassification['category'] {
  return triageCategories.some((category) => category === value);
}

export interface TriageClassifierPort {
  classify(input: { untrustedTicket: Readonly<NewTicket> }): Promise<unknown>;
}
