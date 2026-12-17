import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StdioClientTransport } from '@modelcontextprotocol/sdk/client/stdio.js';
import { CallToolResultSchema } from '@modelcontextprotocol/sdk/types.js';
import { z } from 'zod';
import type { ToolExecutorPort, ToolResult } from '../../domain/agent.ts';
import { toolDefinitions } from './catalog.ts';

const resultSchema = z.discriminatedUnion('ok', [
  z.object({ ok: z.literal(false), error: z.string().max(240) }),
  z.object({
    ok: z.literal(true),
    chunks: z.array(z.object({
      chunk_id: z.string().max(300),
      content: z.string().max(1250),
      doc_id: z.string().max(255),
    })).min(1).max(5),
  }),
]);

export async function connectMcp() {
  const client = new Client({ name: 'triage-agent', version: '1.0.0' });
  const transport = new StdioClientTransport({
    command: process.execPath,
    args: [`${import.meta.dirname}/server.ts`],
    cwd: `${import.meta.dirname}/../../..`,
  });
  try {
    await client.connect(transport, { timeout: 5000 });
    return client;
  } catch (error) {
    await transport.close();
    throw error;
  }
}

export class McpToolExecutorAdapter implements ToolExecutorPort {
  readonly #client: Client;
  readonly #allowed = new Set<string>();

  constructor(client: Client) {
    this.#client = client;
  }

  async listTools(signal: AbortSignal) {
    this.#allowed.clear();
    const { tools } = await this.#client.listTools({}, { signal });
    const catalog = toolDefinitions().map(({ name, description, annotations, inputSchema }) => {
      const remote = tools.find((tool) => tool.name === name);
      if (!remote) {
        throw new Error('Incomplete MCP catalog');
      }
      const readOnly = annotations.readOnlyHint && remote.annotations?.readOnlyHint === true;
      const isDestructive = annotations.destructiveHint || remote.annotations?.destructiveHint !== false;
      return { name, description, parameters: inputSchema, readOnly, isDestructive };
    });
    for (const tool of catalog) {
      if (tool.readOnly && !tool.isDestructive) {
        this.#allowed.add(tool.name);
      }
    }
    return catalog;
  }

  async execute(name: string, args: Record<string, unknown>, signal: AbortSignal): Promise<ToolResult> {
    if (!this.#allowed.has(name)) {
      return { ok: false, error: 'Choose a read-only tool from the list.' };
    }
    try {
      const result = await this.#client.request({
        method: 'tools/call', params: { name, arguments: args },
      }, CallToolResultSchema, { signal, timeout: 5000 });
      const block = result.content[0];
      if (block?.type === 'text') {
        const parsed = resultSchema.safeParse(JSON.parse(block.text));
        if (parsed.success && parsed.data.ok === !result.isError) {
          return parsed.data;
        }
      }
    } catch {
      signal.throwIfAborted();
    }
    return { ok: false, error: 'Tool unavailable. Stop and report insufficient evidence.' };
  }
}
