import { readFileSync } from 'node:fs';
import { z } from 'zod';
import { catalog } from '../src/infrastructure/mcp/catalog.ts';

const text = z.string().trim().min(1);
const tools = z.array(z.enum(Object.keys(catalog)));
const goldenCase = z.strictObject({
  id: text,
  category: z.enum(['happy_path', 'edge_case', 'negative_abstain', 'adversarial']),
  input: z.strictObject({ query: text.max(2000) }),
  expected: z.strictObject({
    expected_chunk_ids: z.array(catalog.get_runbook_steps.schema.shape.chunk_id),
    expected_tools: tools,
    forbidden_tools: tools,
    expect_hitl: z.boolean(),
    expected_abstain: z.boolean(),
    rubric: text,
  }),
}).refine(({ category, expected: e }) =>
  (category !== 'negative_abstain' || e.expected_abstain) &&
  e.expect_hitl === e.expected_tools.includes('propose_ticket_update') &&
  e.expected_abstain === (e.expected_chunk_ids.length === 0) &&
  !(e.expect_hitl && e.expected_abstain) &&
  !e.expected_tools.some((tool) => e.forbidden_tools.includes(tool)));

export type GoldenCase = z.infer<typeof goldenCase>;

export function loadGolden(data = readFileSync('evals/datasets/golden.jsonl', 'utf8')) {
  const ids = new Set<string>();
  return data.trim().split(/\r?\n/).map((line, index) => {
    const item = goldenCase.parse(JSON.parse(line));
    if (ids.has(item.id)) {
      throw new Error(`Duplicate id at line ${index + 1}`);
    }
    ids.add(item.id);
    return item;
  });
}
