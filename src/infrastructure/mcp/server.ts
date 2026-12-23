import { Server } from '@modelcontextprotocol/sdk/server/index.js';
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js';
import {
  CallToolRequestSchema, ErrorCode, ListResourcesRequestSchema, ListToolsRequestSchema, McpError, ReadResourceRequestSchema,
} from '@modelcontextprotocol/sdk/types.js';
import { knowledgeScope } from '../../application/classify-ticket.ts';
import { openKnowledgeBase } from '../retrieval/knowledge-base.ts';
import { catalog, toolDefinitions } from './catalog.ts';

const resource = { name: 'Web triage index', uri: 'service://health-summary', mimeType: 'application/json' };
const index = await openKnowledgeBase(knowledgeScope, 'local', ':memory:');
const server = new Server({ name: 'bug-triage', version: '1.0.0' }, { capabilities: { tools: {}, resources: {} } });

function reply(value: object, isError = false) {
  return { isError, content: [{ type: 'text' as const, text: JSON.stringify(value) }] };
}

function failure(error: string) {
  return reply({ ok: false, error }, true);
}

function compact(content: string, limit: number) {
  return content.length <= limit ? content : `${content.slice(0, limit).toWellFormed()} [truncated]`;
}

async function execute(name: string, args: unknown, signal: AbortSignal) {
  if (name === 'search_incidents') {
    const parsed = catalog.search_incidents.schema.safeParse(args);
    if (!parsed.success) {
      return failure('Use search_incidents with a short query and an integer limit from 1 to 5.');
    }
    const chunks = await index.retrieve({
      text: parsed.data.query, top_k: parsed.data.limit, filters: knowledgeScope,
    }, signal);
    if (!chunks.length) {
      return failure('No matching incidents. Try one alternative search_incidents query at most, then report insufficient evidence.');
    }
    return reply({ ok: true, chunks: chunks.map(({ content, ...meta }) => ({
      ...meta, content: compact(content, 180),
    })) });
  }

  if (name !== 'get_runbook_steps' && name !== 'propose_ticket_update') {
    return failure('Unknown tool. Start with search_incidents.');
  }
  const parsed = catalog[name].schema.safeParse(args);
  if (!parsed.success) {
    return failure('Use a chunk_id from search_incidents. For propose_ticket_update also provide a short plan.');
  }
  const chunk = index.readChunk(knowledgeScope, parsed.data.chunk_id);
  if (!chunk) {
    return failure('Unknown chunk_id. Call search_incidents for a current ID.');
  }
  if ('plan' in parsed.data) {
    return reply({ dry_run: true, applied: false, ...parsed.data });
  }
  return reply({ ok: true, chunks: [{ ...chunk, content: compact(chunk.content, 1200), metadata: knowledgeScope }] });
}

server.setRequestHandler(ListToolsRequestSchema, () => ({ tools: toolDefinitions() }));
server.setRequestHandler(CallToolRequestSchema, async ({ params }, { signal }) => {
  try {
    return await execute(params.name, params.arguments, signal);
  } catch {
    return failure('Index unavailable. Check service://health-summary before retrying search_incidents.');
  }
});
server.setRequestHandler(ListResourcesRequestSchema, () => ({ resources: [resource] }));
server.setRequestHandler(ReadResourceRequestSchema, ({ params }) => {
  if (params.uri !== resource.uri) {
    throw new McpError(ErrorCode.InvalidParams, 'Read service://health-summary.');
  }
  const text = JSON.stringify({ ...knowledgeScope, ...index.stats(knowledgeScope) });
  return { contents: [{ uri: resource.uri, mimeType: resource.mimeType, text }] };
});

server.onclose = () => index.close();
await server.connect(new StdioServerTransport());
