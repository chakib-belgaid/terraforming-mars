import * as fs from 'fs';
import {ALL_MODULE_MANIFESTS} from '@/server/cards/AllManifests';
import {CardManifest} from '@/server/cards/ModuleManifest';
import {ICard, isIActionCard} from '@/server/cards/ICard';
import {Behavior} from '@/server/behavior/Behavior';
import {Countable} from '@/server/behavior/Countable';
import {isICorporationCard} from '@/server/cards/corporation/ICorporationCard';
import {CardResource} from '@/common/CardResource';
import {Tag} from '@/common/cards/Tag';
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
  /** Tag scored by tag-based victory points, if any (e.g. 'jovian'). */
  vpTag: string | undefined;
  resourceType: string | undefined;
  startingMegaCredits: number | undefined;
  /** True when the card has a repeatable blue action. */
  hasAction: boolean;
  /** Largest static M€ discount this card grants on project cards, or 0. */
  cardDiscount: number;
  /** Unconditional M€ discount on all played cards (e.g. Earth Catapult = 2). */
  globalDiscount: number;
  /** Tag-specific M€ discounts (e.g. Earth Office -> {earth: 3}). */
  tagDiscounts: Partial<Record<string, number>>;
  requirements: {
    oxygenMin?: number, oxygenMax?: number,
    temperatureMin?: number, temperatureMax?: number,
    oceansMin?: number, oceansMax?: number,
    venusMin?: number, venusMax?: number,
    tags: number,
    tagCounts: Partial<Record<string, number>>,
    other: number,
  };
  triggers: {
    onCardPlayed: boolean,
    onTilePlaced: boolean,
    onResourceAdded: boolean,
    onGlobalParam: boolean,
    onStandardProject: boolean,
    globalReqBonus: number,
    triggerTags: Array<string>,
  };
  actionSummary: {
    drawsCard: boolean,
    addsResourceHere: boolean,
    addsResourceOther: boolean,
    addsAnimal: boolean,
    addsMicrobe: boolean,
    addsFloater: boolean,
    raisesGlobal: boolean,
    gainsMc: boolean,
    isEngineCard: boolean,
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

const KNOWN_TAGS: ReadonlyArray<string> = [
  Tag.BUILDING, Tag.SPACE, Tag.SCIENCE, Tag.POWER, Tag.EARTH, Tag.JOVIAN, Tag.VENUS, Tag.PLANT,
  Tag.MICROBE, Tag.ANIMAL, Tag.CITY, Tag.MOON, Tag.MARS, Tag.CRIME, Tag.WILD, Tag.EVENT, Tag.CLONE,
];

function collectMetadataText(node: unknown, out: Array<string>, depth = 0): void {
  if (node === null || node === undefined || depth > 8) {
    return;
  }
  if (typeof node === 'string') {
    if (node.length > 0) {
      out.push(node);
    }
    return;
  }
  if (Array.isArray(node)) {
    for (const item of node) {
      collectMetadataText(item, out, depth + 1);
    }
    return;
  }
  if (typeof node === 'object') {
    const obj = node as Record<string, unknown>;
    if (typeof obj.text === 'string') {
      out.push(obj.text);
    }
    if (typeof obj.description === 'string') {
      out.push(obj.description);
    } else if (obj.description !== undefined) {
      collectMetadataText(obj.description, out, depth + 1);
    }
    if (obj.rows !== undefined) {
      collectMetadataText(obj.rows, out, depth + 1);
    }
    if (obj.renderData !== undefined) {
      collectMetadataText(obj.renderData, out, depth + 1);
    }
  }
}

function cardText(card: ICard): string {
  const parts: Array<string> = [];
  collectMetadataText(card.metadata, parts);
  return parts.join(' ').toLowerCase();
}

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
  const result: CardRecord['requirements'] = {tags: 0, tagCounts: {}, other: 0};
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
      const c = r.count ?? 1;
      result.tags += c;
      result.tagCounts[r.tag] = (result.tagCounts[r.tag] ?? 0) + c;
    } else {
      result.other++;
    }
  }
  return result;
}

function hasAnyBehaviorField(b: Behavior | undefined, pred: (x: Behavior) => boolean): boolean {
  if (b === undefined) {
    return false;
  }
  if (pred(b)) {
    return true;
  }
  if (b.or !== undefined) {
    return b.or.behaviors.some((sub) => hasAnyBehaviorField(sub, pred));
  }
  return false;
}

function record(card: ICard, module: string, kind: CardRecord['kind']): CardRecord {
  const behavior: Behavior = card.behavior ?? {};
  const props = (card as {properties?: {action?: Behavior, globalParameterRequirementBonus?: {steps: number}}}).properties;
  const actionBehavior = props?.action;
  const text = cardText(card);

  const vp = card.victoryPoints;
  let victoryPointsKind: string | undefined;
  let vpPer = 0;
  let vpTag: string | undefined;
  if (vp === 'special') {
    victoryPointsKind = 'special';
  } else if (typeof vp === 'object') {
    victoryPointsKind = vp.resourcesHere !== undefined ? 'resources' : vp.tag !== undefined ? 'tags' : 'other';
    vpPer = (vp.each ?? 1) / (vp.per ?? 1);
    if (vp.tag !== undefined) {
      vpTag = vp.tag;
    }
  }

  const discounts = card.cardDiscount === undefined ? [] : asArray(card.cardDiscount);
  const cardDiscount = discounts.reduce((best, d) => Math.max(best, d.amount), 0);
  let globalDiscount = 0;
  const tagDiscounts: Partial<Record<string, number>> = {};
  for (const d of discounts) {
    if (d.tag === undefined) {
      globalDiscount += d.amount;
    } else {
      tagDiscounts[d.tag] = (tagDiscounts[d.tag] ?? 0) + d.amount;
    }
  }

  const onCardPlayed = typeof card.onCardPlayed === 'function' || typeof card.onCardPlayedByAnyPlayer === 'function';
  const onTilePlaced = typeof card.onTilePlaced === 'function';
  const onResourceAdded = typeof card.onResourceAdded === 'function';
  const onGlobalParam =
    typeof card.onGlobalParameterIncrease === 'function' ||
    typeof card.onIncreaseTerraformRatingByAnyPlayer === 'function';
  const onStandardProject = typeof card.onStandardProject === 'function';
  const globalReqBonus = props?.globalParameterRequirementBonus?.steps ?? 0;

  const triggerTags: Array<string> = [];
  if (onCardPlayed) {
    // Match tags mentioned in the effect text when a card triggers on card play.
    for (const tag of KNOWN_TAGS) {
      const re = new RegExp(`\\b${tag}s?\\b`, 'i');
      if (re.test(text)) {
        triggerTags.push(tag);
      }
    }
  }

  const hasAction = isIActionCard(card);
  const drawsCard =
    hasAnyBehaviorField(actionBehavior, (b) => b.drawCard !== undefined) ||
    (hasAction && (/\bdraw\b.*\bcard/.test(text) || /\blook at the top\b/.test(text) || /\breveal and discard\b/.test(text)));
  const addsResourceHere =
    hasAnyBehaviorField(actionBehavior, (b) => b.addResources !== undefined) ||
    (hasAction && card.resourceType !== undefined && /\badd\b.*\bto this card\b/.test(text));
  const addsResourceOther =
    hasAnyBehaviorField(behavior, (b) => b.addResourcesToAnyCard !== undefined) ||
    hasAnyBehaviorField(actionBehavior, (b) => b.addResourcesToAnyCard !== undefined) ||
    /\bto another card\b|\bto any\b.*\bcard\b/.test(text);

  const checkAddType = (res: CardResource, word: string): boolean => {
    const inBeh = (b: Behavior | undefined) =>
      hasAnyBehaviorField(b, (x) => {
        if (x.addResourcesToAnyCard === undefined) {
          return false;
        }
        return asArray(x.addResourcesToAnyCard).some((spec) => spec.type === res);
      });
    return inBeh(behavior) || inBeh(actionBehavior) ||
      (addsResourceOther && new RegExp(`\\b${word}s?\\b`, 'i').test(text));
  };
  const addsAnimal = checkAddType(CardResource.ANIMAL, 'animal');
  const addsMicrobe = checkAddType(CardResource.MICROBE, 'microbe');
  const addsFloater = checkAddType(CardResource.FLOATER, 'floater');

  const raisesGlobal =
    hasAnyBehaviorField(actionBehavior, (b) => b.global !== undefined || b.ocean !== undefined || b.greenery !== undefined || b.tr !== undefined) ||
    (hasAction && /\braise (temperature|oxygen|venus)\b|\bplace an? (ocean|greenery)\b|\bincrease your tr\b/.test(text));
  const gainsMc =
    hasAnyBehaviorField(actionBehavior, (b) => b.stock?.megacredits !== undefined) ||
    (hasAction && /\bgain \d+ m€\b|\bfor each\b.*\bm€\b/.test(text));

  const isEngineCard =
    globalDiscount > 0 ||
    Object.keys(tagDiscounts).length > 0 ||
    onCardPlayed ||
    onTilePlaced ||
    onResourceAdded ||
    drawsCard ||
    victoryPointsKind === 'resources';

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
    vpTag,
    resourceType: card.resourceType,
    startingMegaCredits: isICorporationCard(card) ? card.startingMegaCredits : undefined,
    hasAction,
    cardDiscount,
    globalDiscount,
    tagDiscounts,
    requirements: requirements(card),
    triggers: {
      onCardPlayed,
      onTilePlaced,
      onResourceAdded,
      onGlobalParam,
      onStandardProject,
      globalReqBonus,
      triggerTags,
    },
    actionSummary: {
      drawsCard,
      addsResourceHere,
      addsResourceOther,
      addsAnimal,
      addsMicrobe,
      addsFloater,
      raisesGlobal,
      gainsMc,
      isEngineCard,
    },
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
