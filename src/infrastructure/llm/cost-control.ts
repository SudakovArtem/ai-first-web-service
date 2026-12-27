import { createHash } from 'node:crypto';
import type { LlmConfig } from '../config.ts';
import { estimatedRates, type TokenRates } from './pricing.ts';

export class BudgetExceededError extends Error {
  constructor() {
    super('budget_exceeded');
    this.name = 'BudgetExceededError';
  }
}

export type TokenUsage = { input: number; output: number; cached: number };

export function calculateCost(rates: TokenRates = estimatedRates, usage: TokenUsage) {
  const cached = Math.min(usage.cached, usage.input);
  const input = usage.input - cached;
  const cost = (input * rates.input + cached * rates.cached + usage.output * rates.output) / 1e6;
  return Number(cost.toPrecision(15));
}

function reservation(rates: TokenRates = estimatedRates, input: number, output: number) {
  return calculateCost(rates, { input, output, cached: rates.cached > rates.input ? input : 0 });
}

type Charge = { time: number; cost: number; tenant: string };
type Budget = {
  tenantId: string;
  root: { total_cost_usd: number };
  tokens: { input: number; output: number };
};

export class CostWindow {
  readonly #charges = new Set<Charge>();
  readonly #totals = new Map<string, number>();

  #adjust(charge: Charge, value: number) {
    if (!this.#charges.has(charge)) return;
    const total = (this.#totals.get(charge.tenant) ?? 0) + value - charge.cost;
    if (total > 1e-12) this.#totals.set(charge.tenant, total);
    else this.#totals.delete(charge.tenant);
    charge.cost = value;
    if (!value) this.#charges.delete(charge);
  }

  #hold(charge: Charge, limit: number, beforeAttempt?: () => void) {
    const { tenant, time: now, cost } = charge;
    for (const entry of this.#charges) {
      if (entry.time > now - 60_000) break;
      this.#adjust(entry, 0);
    }
    const total = (this.#totals.get(tenant) ?? 0) + cost;
    if (total > limit) throw new BudgetExceededError();
    beforeAttempt?.();
    if (cost > 0) {
      this.#charges.add(charge);
      this.#totals.set(tenant, total);
    }
  }

  reserve(config: LlmConfig, body: string, output: number, budget: Budget, now: number, beforeAttempt?: () => void) {
    const input = Buffer.byteLength(body) + 128;
    const cost = reservation(config.rates, input, output);
    const { tenantId: tenant, root: account, tokens } = budget;
    if (tokens.input + input > (config.maxInputTokens ?? 32768) || output < 1 ||
        account.total_cost_usd + cost > (config.maxRequestCostUsd ?? 0.05)) {
      throw new BudgetExceededError();
    }
    const charge = { time: now, cost, tenant };
    this.#hold(charge, config.maxWindowCostUsd ?? 1, beforeAttempt);
    account.total_cost_usd += cost;
    tokens.input += input;
    tokens.output += output;
    return (usage?: TokenUsage) => {
      if (!usage) return cost;
      tokens.input += usage.input - input;
      tokens.output += usage.output - output;
      const actual = calculateCost(config.rates, usage);
      this.#adjust(charge, actual);
      account.total_cost_usd = Number((account.total_cost_usd + actual - cost).toFixed(10));
      return actual;
    };
  }
}

export class ExactCache<T> {
  readonly #entries = new Map<string, { expires: number; value: T }>();

  key(tenantId: string, endpoint: URL, body: string) {
    return createHash('sha256').update(JSON.stringify([tenantId, 'v9', endpoint.href, body])).digest('hex');
  }

  get(key: string, now: number) {
    const item = this.#entries.get(key);
    if (item && item.expires > now) return structuredClone(item.value);
    this.#entries.delete(key);
  }

  set(key: string, value: T, now: number) {
    if (this.#entries.size >= 256) this.#entries.delete(this.#entries.keys().next().value as string);
    this.#entries.set(key, { value: structuredClone(value), expires: now + 300_000 });
  }
}
