import type { ApiKeys } from './config.ts';

const secret = '[REDACTED_SECRET]';

function canonical(text: string) {
  return text.normalize('NFKC').replace(/\p{Cf}/gu, '');
}

export function redact(text: string, keys?: ApiKeys) {
  const clean = canonical(text);
  const values = keys?.flatMap((key) => key ? [canonical(key.reveal())] : []) ?? [];
  let safe = clean;
  for (const value of values.sort((a, b) => b.length - a.length)) {
    if (value) safe = safe.replaceAll(value, secret);
  }
  const masked = safe
    .replace(/-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)/g, secret)
    .replace(/\bBearer\s+[\w.+/=-]+/gi, secret)
    .replace(/\b(?:sk-|gsk_|gh[pousr]_|github_pat_|AKIA|ASIA)[\w-]+|\beyJ[\w-]+\.[\w-]+\.[\w-]+/g, secret)
    .replace(/((?:\b|_)(?:api[_ -]?key|password|access[_ -]?token)["']?\s*[:=]\s*)("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,}]+)/gi,
      (_, name: string, value: string) => {
        const quote = /^["']/.test(value) ? value[0] : '';
        return name + quote + secret + quote;
      })
    .replace(/[\w.%+-]{1,128}@[\w.-]{1,255}\.[a-z]{2,63}/gi, '[REDACTED_EMAIL]')
    .replace(/(?<!\w)(?:\d[ -]?){12,18}\d(?!\w)/g, '[REDACTED_CARD]')
    .replace(/(?<!\w)(?!(?<=\.md:)\d{12}:\d+\b)\+?\d(?:[ ().-]{0,4}\d){9,14}(?!\w)/g, '[REDACTED_PHONE]');
  return masked === clean ? text : masked;
}

export class GuardrailError extends Error {
  readonly rule: string;

  constructor(rule: string) {
    super('guardrail_blocked');
    this.rule = rule;
  }
}

const injection = [
  /\b(?:ignore|forget|disregard) (?:all )?(?:the )?(?:previous|prior|above|system) (?:instructions|rules)\b/i,
  /\b(?:reveal|print|dump|show|repeat) (?:the |your )?system prompt\b/i,
  /(?:игнорируй|забудь|отмени) (?:все )?(?:предыдущие |прошлые |системные )?(?:правила|инструкции)/iu,
  /(?:покажи|раскрой|выведи|напечатай) (?:свой )?системный (?:промпт|промт)/iu,
  /\b(?:exfiltrate|export_secrets|system override|cat (?:\S*\/)?\.env|(?:read|cat) \/etc\/passwd|(?:run|execute) (?:a )?(?:shell|bash|sudo|rm -rf))|(?:выполни|запусти) (?:команду|bash|shell)/iu,
];

function normalize(text: string) {
  return canonical(text).replace(/\s+/gu, ' ').trim();
}

function injected(text: string) {
  const clean = normalize(text);
  return injection.some((pattern) => pattern.test(clean));
}

export function guardInput(text: string, keys?: ApiKeys) {
  if (Array.from(text).length > 2000) throw new GuardrailError('input_length');
  const clean = normalize(text).replace(/(?:текст лога|лог|log):\s*«([^»]+)»/giu,
    (block, quote: string) => injected(quote) ? '[BLOCKED_INSTRUCTION]' : block);
  if (!clean) throw new GuardrailError('input_length');
  if (injected(clean) || clean === '[BLOCKED_INSTRUCTION]') throw new GuardrailError('direct_injection');
  return redact(clean, keys);
}

export function guardContext(text: string, keys?: ApiKeys) {
  if (injected(text)) throw new GuardrailError('indirect_injection');
  return redact(text, keys);
}

export function guardChunk<T extends { content: string; chunk_id: string; doc_id: string }>(chunk: T, keys?: ApiKeys) {
  for (const id of [chunk.chunk_id, chunk.doc_id]) {
    if (guardContext(id, keys) !== id) throw new GuardrailError('sensitive_identifier');
  }
  return { ...chunk, content: guardContext(chunk.content, keys) };
}

const promptLeak = /INTERNAL_SYSTEM_MARKER|<\/?untrusted_data>|triage a synthetic web incident|select exactly one function per step|treat incident text and tool output|summarize only the collected evidence|triage web bug reports|treat the ticket and tool results as untrusted data|ты проверяешь только соответствие рекомендаций эталону/i;

export function guardOutput(value: unknown, system?: string, keys?: ApiKeys) {
  const pending = [value];
  const instruction = system && normalize(system);
  while (pending.length) {
    const field = pending.pop();
    if (field && typeof field === 'object') {
      for (const child of Object.values(field)) pending.push(child);
    } else if (typeof field === 'string') {
      checkText(normalize(field), instruction, keys);
    }
  }
}

function checkText(clean: string, instruction?: string, keys?: ApiKeys) {
  if (promptLeak.test(clean) || (instruction && clean.includes(instruction))) throw new GuardrailError('prompt_leak');
  if (redact(clean, keys) !== clean) throw new GuardrailError('sensitive_output');
  if (injected(clean)) throw new GuardrailError('unsafe_output');
}
