import * as fs from 'fs';
import {ALL_MODULE_MANIFESTS} from '@/server/cards/AllManifests';
import {CardManifest} from '@/server/cards/ModuleManifest';
import {ICard, isIActionCard} from '@/server/cards/ICard';
import {Behavior} from '@/server/behavior/Behavior';
import {Countable} from '@/server/behavior/Countable';
import {isICorporationCard} from '@/server/cards/corporation/ICorporationCard';
import {Units} from '@/common/Units';
import {asArray} from '@/common/utils/utils';

/** Static facts about one card, as features for learning. Countables that depend on the game count as 1. */
export type CardRecord = {
  name: string;
  module: string;
  kind: 'project' | 'corporation' | 'prelude' | 'ceo' | 'standardProject' | 'standardAction';
  type: string;
  cost: number;
  tags: Array<string>;
  /** Fixed victory points, or undefined when they vary or are absent. */
  victoryPoints: number | undefined;
  /** How victory points vary: 'resources', 'tags', 'special', 'other', or undefined for fixed or none. */
  victoryPointsKind: string | undefined;
  /** Inverse of the VP divisor (`1 / per`) for dynamic VP cards, or 0. */
  vpPer: number;
  resourceType: string | undefined;
  startingMegaCredits: number | undefined;
  /** True when the card has a repeatable blue action. */
  hasAction: boolean;
  /** Largest static M€ discount this card grants on project cards, or 0. */
  cardDiscount: number;
  requirements: {
    oxygenMin?: number, oxygenMax?: number,
    temperatureMin?: number, temperatureMax?: number,
    oceansMin?: number, oceansMax?: number,
    venusMin?: number, venusMax?: number,
    tags: number,
    other: number,
  };
  production: Units;
  stock: Units;
  tr: number;
  temperature: number;
  oxygen: number;
  venus: number;
  oceans: number;
  cities: number;
  greeneries: number;
  drawCards: number;
};

function count(countable: Countable | null | undefined): number {
  if (countable === undefined || countable === null) {
    return 0;
  }
  return typeof countable === 'number' ? countable : 1;
}

function units(source: Partial<Record<keyof Units, Countable | null>> | null | undefined): Units {
  const result = {...Units.EMPTY};
  for (const key of Units.keys) {
    result[key] = count(source?.[key]);
  }
  return result;
}

function requirements(card: ICard): CardRecord['requirements'] {
  const result: CardRecord['requirements'] = {tags: 0, other: 0};
  for (const r of card.requirements) {
    const bound = r.max === true ? 'Max' : 'Min';
    if (r.oxygen !== undefined) {
      result[`oxygen${bound}`] = r.oxygen;
    } else if (r.temperature !== undefined) {
      result[`temperature${bound}`] = r.temperature;
    } else if (r.oceans !== undefined) {
      result[`oceans${bound}`] = r.oceans;
    } else if (r.venus !== undefined) {
      result[`venus${bound}`] = r.venus;
    } else if (r.tag !== undefined) {
      result.tags += r.count ?? 1;
    } else {
      result.other++;
    }
  }
  return result;
}

function record(card: ICard, module: string, kind: CardRecord['kind']): CardRecord {
  const behavior: Behavior = card.behavior ?? {};
  const vp = card.victoryPoints;
  let victoryPointsKind: string | undefined;
  let vpPer = 0;
  if (vp === 'special') {
    victoryPointsKind = 'special';
  } else if (typeof vp === 'object') {
    victoryPointsKind = vp.resourcesHere !== undefined ? 'resources' : vp.tag !== undefined ? 'tags' : 'other';
    vpPer = 1 / (vp.per ?? 1);
  }
  const discounts = card.cardDiscount === undefined ? [] : asArray(card.cardDiscount);
  const cardDiscount = discounts.reduce((best, d) => Math.max(best, d.amount), 0);
  const draw = behavior.drawCard;
  return {
    name: card.name,
    module,
    kind,
    type: card.type,
    cost: (card as {cost?: number}).cost ?? 0,
    tags: [...card.tags],
    victoryPoints: typeof vp === 'number' ? vp : undefined,
    victoryPointsKind,
    vpPer,
    resourceType: card.resourceType,
    startingMegaCredits: isICorporationCard(card) ? card.startingMegaCredits : undefined,
    hasAction: isIActionCard(card),
    cardDiscount,
    requirements: requirements(card),
    production: units(behavior.production),
    stock: units(behavior.stock),
    tr: count(behavior.tr),
    temperature: behavior.global?.temperature ?? 0,
    oxygen: behavior.global?.oxygen ?? 0,
    venus: behavior.global?.venus ?? 0,
    oceans: behavior.ocean === undefined ? 0 : behavior.ocean.count ?? 1,
    cities: behavior.city === undefined ? 0 : 1,
    greeneries: behavior.greenery === undefined ? 0 : 1,
    drawCards: draw === undefined ? 0 : typeof draw === 'number' ? draw : count(draw.count),
  };
}

/** Lists every card in every module, sorted by name. */
export function allCards(): Array<CardRecord> {
  const records = new Map<string, CardRecord>();
  for (const manifest of ALL_MODULE_MANIFESTS) {
    const groups: Array<[CardManifest<ICard>, CardRecord['kind']]> = [
      [manifest.projectCards, 'project'],
      [manifest.corporationCards, 'corporation'],
      [manifest.preludeCards, 'prelude'],
      [manifest.ceoCards, 'ceo'],
      [manifest.standardProjects, 'standardProject'],
      [manifest.standardActions, 'standardAction'],
    ];
    for (const [cards, kind] of groups) {
      for (const spec of CardManifest.values(cards)) {
        if (spec.instantiate === false) {
          continue;
        }
        const card = new spec.Factory();
        records.set(card.name, record(card, manifest.module, kind));
      }
    }
  }
  return [...records.values()].sort((a, b) => a.name.localeCompare(b.name));
}

if (require.main === module) {
  const out = process.argv[2];
  const json = JSON.stringify(allCards(), undefined, 1);
  if (out === undefined) {
    process.stdout.write(json + '\n');
  } else {
    fs.writeFileSync(out, json + '\n');
    console.error(`wrote ${out}`);
  }
}
