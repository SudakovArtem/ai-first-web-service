import assert from 'node:assert/strict';
import { test } from 'node:test';
import { inspect } from 'node:util';
import { embeddingModel, loadConfig, localEmbeddingEndpoint } from '../src/infrastructure/config.ts';

test('embeddings default to offline mode and reject unknown providers', () => {
  assert.equal(embeddingModel({}), 'local');
  assert.equal(embeddingModel({ RAG_EMBEDDING: 'bge-m3' }), 'bge-m3');
  assert.throws(() => embeddingModel({ RAG_EMBEDDING: 'unknown' }), /RAG_EMBEDDING/);
  assert.equal(localEmbeddingEndpoint(), 'http://127.0.0.1:11434/api/embed');
  for (const origin of ['http://example.test', 'https://example.test', 'http://127.0.0.1@example.test', 'ftp://localhost']) {
    assert.throws(() => localEmbeddingEndpoint(origin), /Ollama/);
  }
});

test('invalid PORT is rejected without disclosing configuration values', () => {
  const secret = 'synthetic-llm-credential';

  for (const port of [secret, 'x3000', '3000x', '65536']) {
    assert.throws(
      () => loadConfig({ PORT: port, LLM_API_KEY: secret }),
      (error: unknown) => {
        assert.ok(error instanceof Error);
        assert.match(error.message, /PORT/);
        assert.ok(!(error.stack ?? error.message).includes(secret));
        return true;
      },
    );
  }
});

test('config keeps the default port and accepts the endpoints of the port range without a key', () => {
  assert.deepEqual(loadConfig({}), { port: 3000, llmApiKey: undefined });
  assert.equal(loadConfig({ PORT: '0' }).port, 0);
  assert.equal(loadConfig({ PORT: '65535' }).port, 65_535);
});

test('only explicit access reveals the LLM credential', () => {
  const secret = 'synthetic-llm-credential';
  const config = loadConfig({ PORT: '3001', LLM_API_KEY: secret });

  assert.equal(config.port, 3001);
  assert.equal(config.llmApiKey?.reveal(), secret);
  assert.equal(`${config.llmApiKey}`, '[REDACTED]');
  assert.equal(JSON.stringify(config), '{"port":3001,"llmApiKey":"[REDACTED]"}');
  assert.ok(!inspect(config, { showHidden: true }).includes(secret));
});

test('LLM configuration supports loopback Ollama and rejects insecure remote URLs', () => {
  const config = loadConfig({
    LLM_BASE_URL: 'http://localhost:11434/v1/',
    LLM_MODEL: 'qwen2.5:7b',
    LLM_TIMEOUT_SECONDS: '45',
  });
  assert.equal(config.llm?.endpoint.href, 'http://localhost:11434/v1/chat/completions');
  assert.equal(config.llm?.timeoutMs, 45_000);
  assert.equal(config.llm?.apiKey, undefined);
  assert.throws(() => loadConfig({ LLM_MODEL: 'model', LLM_API_KEY: 'synthetic-llm-credential' }), /LLM_BASE_URL/);
  assert.throws(() => loadConfig({ LLM_BASE_URL: 'http://example.test/v1', LLM_MODEL: 'model' }), /LLM_BASE_URL/);
  assert.throws(() => loadConfig({ LLM_MODEL: 'model', LLM_TIMEOUT_SECONDS: '0' }), /LLM_TIMEOUT_SECONDS/);
});
