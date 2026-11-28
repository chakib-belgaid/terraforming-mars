import {IPlayer} from '@/server/IPlayer';
import {Payment, PaymentOptions} from '@/common/inputs/Payment';
import {SPENDABLE_CARD_RESOURCES, SpendableResource} from '@/common/inputs/Spendable';
import {Units} from '@/common/Units';

/** Ways a payment can be assembled from a player's resources. */
export type PaymentStrategy = 'resourcesFirst' | 'megacreditsFirst';

/* The most of each resource `player` may spend, after setting aside `reserveUnits`. */
function available(player: IPlayer, reserveUnits: Units): Payment {
  const payment: Payment = {
    ...Payment.EMPTY,
    megacredits: player.megaCredits - reserveUnits.megacredits,
    steel: player.steel - reserveUnits.steel,
    titanium: player.titanium - reserveUnits.titanium,
    plants: player.plants - reserveUnits.plants,
    heat: player.availableHeat() - reserveUnits.heat,
  };
  for (const resource of SPENDABLE_CARD_RESOURCES) {
    payment[resource] = player.getSpendable(resource);
  }
  return payment;
}

/*
 * The M€ value of one unit of each non-M€ resource `player` could spend under `options`, most valuable first.
 *
 * Asks the engine itself so special cases (Luna Trade Federation, Helion, steel and titanium upgrades) match.
 */
function rates(player: IPlayer, options: Partial<PaymentOptions>, have: Payment): Array<[SpendableResource, number]> {
  const result: Array<[SpendableResource, number]> = [];
  for (const key of Object.keys(have) as Array<SpendableResource>) {
    if (key === 'megacredits' || have[key] <= 0) {
      continue;
    }
    const rate = player.payingAmount(Payment.of({[key]: 1}), options);
    if (rate > 0) {
      result.push([key, rate]);
    }
  }
  return result.sort((a, b) => b[1] - a[1]);
}

/* Adds one more unit of the cheapest resource that still has units left, so the payment reaches `cost`. */
function topUp(payment: Payment, have: Payment, ordered: ReadonlyArray<[SpendableResource, number]>, shortfall: number): number {
  for (const [key, rate] of ordered.toReversed()) {
    while (shortfall > 0 && payment[key] < have[key]) {
      payment[key]++;
      shortfall -= rate;
    }
  }
  return shortfall;
}

/**
 * Builds a payment of at least `cost` M€ that the engine will accept, or undefined when `player` cannot afford it.
 *
 * `resourcesFirst` spends steel, titanium and the like before M€; `megacreditsFirst` keeps them for later.
 */
export function buildPayment(
  player: IPlayer,
  cost: number,
  options: Partial<PaymentOptions>,
  reserveUnits: Units = Units.EMPTY,
  strategy: PaymentStrategy = 'resourcesFirst'): Payment | undefined {
  const have = available(player, reserveUnits);
  const payment = {...Payment.EMPTY};
  const ordered = rates(player, options, have);
  let remaining = Math.max(cost, 0);

  if (strategy === 'megacreditsFirst') {
    payment.megacredits = Math.max(Math.min(have.megacredits, remaining), 0);
    remaining -= payment.megacredits;
  }
  for (const [key, rate] of ordered) {
    const units = Math.min(have[key], Math.floor(remaining / rate));
    payment[key] = units;
    remaining -= units * rate;
  }
  if (strategy === 'resourcesFirst') {
    const megacredits = Math.max(Math.min(have.megacredits, remaining), 0);
    payment.megacredits = megacredits;
    remaining -= megacredits;
  }
  if (remaining > 0) {
    remaining = topUp(payment, have, ordered, remaining);
  }
  if (remaining > 0 || !player.canSpend(payment, reserveUnits) || player.payingAmount(payment, options) < cost) {
    return undefined;
  }
  return payment;
}

/** Builds each distinct affordable payment for `cost`, one per strategy. */
export function buildPayments(
  player: IPlayer,
  cost: number,
  options: Partial<PaymentOptions>,
  reserveUnits: Units = Units.EMPTY): Array<Payment> {
  const result: Array<Payment> = [];
  const seen = new Set<string>();
  for (const strategy of ['resourcesFirst', 'megacreditsFirst'] as const) {
    const payment = buildPayment(player, cost, options, reserveUnits, strategy);
    if (payment === undefined) {
      continue;
    }
    const key = JSON.stringify(payment);
    if (!seen.has(key)) {
      seen.add(key);
      result.push(payment);
    }
  }
  return result;
}
