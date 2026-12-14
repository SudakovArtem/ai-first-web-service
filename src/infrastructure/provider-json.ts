import { LLMContractError } from '../domain/triage-classifier.ts';

const maxResponseBytes = 128 * 1024;

export async function readProviderJson(body: AsyncIterable<Uint8Array>): Promise<unknown> {
  const chunks: Uint8Array[] = [];
  let bytes = 0;
  for await (const chunk of body) {
    bytes += chunk.byteLength;
    if (bytes > maxResponseBytes) {
      throw new LLMContractError('invalid_output');
    }
    chunks.push(chunk);
  }

  try {
    return JSON.parse(Buffer.concat(chunks).toString('utf8'));
  } catch {
    throw new LLMContractError('invalid_output');
  }
}
