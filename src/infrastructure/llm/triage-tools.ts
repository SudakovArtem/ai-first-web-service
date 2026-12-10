import { z } from 'zod';
import type { ToolCall } from './chat-client.ts';

const components = {
  'web-ui': 'Inspect the browser console and compare the visible values with the API response after reloading.',
  'ticket-api': 'Check the response status, request body shape and whether the problem persists with a synthetic ticket.',
  'triage-integration': 'Check provider availability, timeout metrics and whether the response met the triage contract.',
} as const;

export const componentGuidanceToolName = 'get_component_guidance';
const argumentsSchema = z.strictObject({
  component: z.enum(Object.keys(components) as (keyof typeof components)[]),
});
const parameters = z.toJSONSchema(argumentsSchema, { target: 'draft-7' });
delete parameters.$schema;
const maxToolOutputChars = 256;

const componentGuidance = {
  type: 'function',
  function: {
    name: componentGuidanceToolName,
    description: 'Read the diagnostic guide for a supported component. Use it when the ticket identifies that component.',
    parameters,
    strict: true,
  },
} as const;

export const triageTools = [componentGuidance];

export function boundToolCall(call: ToolCall): ToolCall {
  if (call.function.arguments.length <= 512) {
    return call;
  }
  return { ...call, function: { ...call.function, arguments: '{}' } };
}

export function executeTool(name: string, args: string) {
  if (name !== componentGuidanceToolName) {
    return { ok: false, error: 'unknown_tool' } as const;
  }

  let input: unknown;
  try {
    input = JSON.parse(args);
  } catch {
    return { ok: false, error: 'invalid_arguments' } as const;
  }

  const parsed = argumentsSchema.safeParse(input);
  if (!parsed.success) {
    return { ok: false, error: 'invalid_arguments' } as const;
  }

  const { component } = parsed.data;
  const guidance = components[component];
  return {
    ok: true,
    component,
    guidance: guidance.slice(0, maxToolOutputChars),
    omitted_chars: Math.max(0, guidance.length - maxToolOutputChars),
  } as const;
}
