import {IPlayer} from '@/server/IPlayer';
import {CardName} from '@/common/cards/CardName';
import {CardResource} from '@/common/CardResource';
import {Payment, PaymentOptions} from '@/common/inputs/Payment';
import {SPENDABLE_CARD_RESOURCES, SpendableCardResource, SpendableResource} from '@/common/inputs/Spendable';
import {Units} from '@/common/Units';

/** Ways a payment can be assembled from a player's resources. */
export type PaymentStrategy = 'resourcesFirst' | 'megacreditsFirst';

/* Cards that take one microbe or floater from any card once paid for, with the resource they take. */
const TAKES_ONE: ReadonlyMap<CardName, [SpendableCardResource, CardResource]> = new Map([
  [CardName.SOIL_ENRICHMENT, ['microbes', CardResource.MICROBE]],
  [CardName.STRATOSPHERIC_BIRDS, ['floaters', CardResource.FLOATER]],
]);

/*
 * The most of each resource `player` may spend on `card`, after setting aside `reserveUnits`.
 *
 * Soil Enrichment and Stratospheric Birds cannot be paid with the last microbe or floater they take.
 */
function available(player: IPlayer, reserveUnits: Units, card: CardName | undefined): Payment {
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
  const takes = card === undefined ? undefined : TAKES_ONE.get(card);
  if (takes !== undefined && player.getCardsWithResources(takes[1]).length === 1) {
    payment[takes[0]] = Math.max(payment[takes[0]] - 1, 0);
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
 * `card` is the card being paid for, if any.
 */
export function buildPayment(
  player: IPlayer,
  cost: number,
  options: Partial<PaymentOptions>,
  reserveUnits: Units = Units.EMPTY,
  strategy: PaymentStrategy = 'resourcesFirst',
  card?: CardName): Payment | undefined {
  const have = available(player, reserveUnits, card);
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

/** Builds each distinct affordable payment for `cost`, one per strategy. `card` is the card being paid for, if any. */
export function buildPayments(
  player: IPlayer,
  cost: number,
  options: Partial<PaymentOptions>,
  reserveUnits: Units = Units.EMPTY,
  card?: CardName): Array<Payment> {
  const result: Array<Payment> = [];
  const seen = new Set<string>();
  for (const strategy of ['resourcesFirst', 'megacreditsFirst'] as const) {
    const payment = buildPayment(player, cost, options, reserveUnits, strategy, card);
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
