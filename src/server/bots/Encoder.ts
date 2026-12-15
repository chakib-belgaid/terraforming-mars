import * as zlib from 'zlib';
import {BoardName, normalizeBoardName} from '@/common/boards/BoardName';
import {ColonyObservation, Observation, PublicPlayer, SpaceFacts, TurmoilObservation, TurmoilPartyObservation} from '@/server/harness/Observation';
import {ChoiceView} from '@/server/harness/Policy';
import {CardTable} from './CardTable';

// The encoders of ml/tmbot/encode.py, ported so the game server can run an exported model
// (`model.onnx`) without Python. Every constant, list order and number must match the Python
// code the model was trained with; ml/tests/test_encode_ts.py compares both on real games.

export const MAX_PLAYERS = 5;
export const MAX_HAND = 40;
export const MAX_PRELUDES = 4;
export const MAX_PENDING = 12;
export const MAX_TABLEAU = 80;
export const MAX_SPACES = 160;
export const MAX_MILESTONES = 8;
export const MAX_COLONIES = 8;
export const MAX_CHOICE_CARDS = 4;
export const MAX_AMOUNTS = 6;
export const KIND_BUCKETS = 512;
export const NAME_BUCKETS = 256;

const TAGS = [
  'building', 'space', 'science', 'power', 'earth', 'jovian', 'venus', 'plant', 'microbe',
  'animal', 'city', 'moon', 'mars', 'crime', 'wild', 'event', 'clone',
];
const UNITS = ['megacredits', 'steel', 'titanium', 'plants', 'energy', 'heat'] as const;
const EXPANSIONS = ['corpera', 'prelude', 'prelude2', 'venus', 'colonies', 'turmoil', 'promo', 'draft'];
// In the order the models were trained with; boards not listed share the "other" slot.
const BOARDS = [
  BoardName.THARSIS, BoardName.HELLAS, BoardName.ELYSIUM, BoardName.ARABIA_TERRA, BoardName.VASTITAS_BOREALIS_FAN,
  BoardName.AMAZONIS_PLANITIA, BoardName.TERRA_CIMMERIA_FAN, BoardName.UTOPIA_PLANITIA,
];
const PHASES = [
  'initial_drafting', 'preludes', 'ceos', 'research', 'drafting', 'action', 'production',
  'solar', 'intergeneration', 'end',
];
const PARTIES = ['Mars First', 'Scientists', 'Unity', 'Kelvinists', 'Reds', 'Greens'];
const COLONIES = [
  'Callisto', 'Ceres', 'Enceladus', 'Europa', 'Ganymede', 'Io', 'Luna', 'Miranda', 'Pluto', 'Titan', 'Triton',
  'Iapetus', 'Mercury', 'Hygiea', 'Titania', 'Venus', 'Leavitt', 'Pallas', 'Deimos', 'Terra', 'Kuiper',
  'Leavitt II', 'Iapetus II',
];
export const COLONY_TOKENS = COLONIES.length + 2;

const INPUT_TYPES = [
  'and', 'or', 'amount', 'card', 'delegate', 'payment', 'projectCard', 'initialCards', 'option', 'party',
  'player', 'space', 'colony', 'productionToLose', 'aresGlobalParameters', 'globalEvent', 'policy',
  'resource', 'resources', 'claimedUndergroundToken', 'deltaProject', 'deferred',
];
const PAYMENT_KEYS = [
  'megacredits', 'steel', 'titanium', 'heat', 'plants', 'microbes', 'floaters', 'lunaArchivesScience',
  'spireScience', 'seeds', 'auroraiData', 'graphene', 'kuiperAsteroids',
];
const SPACE_TYPES = ['land', 'ocean', 'colony', 'cove'];
const SPACE_BONUSES = ['TITANIUM', 'STEEL', 'PLANT', 'DRAW_CARD', 'HEAT', 'OCEAN'];
const ADJACENCY = [
  'ocean', 'greenery', 'city', 'otherTile', 'mine', 'opponents', 'emptyLand',
  'myGreenery', 'oppGreenery', 'myCity', 'oppCity',
] as const;

export const AWARD_CATEGORIES = [
  'TILE', 'PRODUCTION', 'STOCK', 'TAGS', 'CARDS_AND_VP', 'RESOURCES_ON_CARDS',
] as const;

const AWARD_CATEGORY_INDEX: Readonly<Record<string, number>> = {
  // TILE (0)
  'Landlord': 0, 'Cultivator': 0, 'Desert Settler': 0, 'Estate Dealer': 0, 'Cosmic Settler': 0,
  'Constructor': 0, 'Entrepreneur': 0, 'Founder': 0, 'Highlander': 0, 'Landscaper': 0,
  'Lunar Magnate': 0, 'Metropolist': 0, 'Rugged': 0, 'Suburbian': 0, 'Tourist': 0,
  'Urbanist': 0, 'Excavator': 0,
  // PRODUCTION (1)
  'Banker': 1, 'Blacksmith': 1, 'Botanist': 1, 'Manufacturer': 1, 'Mogul': 1, 'Naturalist': 1,
  // STOCK (2)
  'Thermalist': 2, 'Miner': 2, 'Industrialist': 2, 'Visionary': 2, 'Collector': 2,
  // TAGS (3)
  'Scientist': 3, 'Space Baron': 3, 'Contractor': 3, 'Venuphile': 3, 'Biologist': 3,
  'Curator': 3, 'Electrician': 3, 'Full Moon': 3, 'Investor': 3, 'Kingpin': 3,
  'Physicist': 3, 'Traveller': 3, 'Voyager': 3,
  // CARDS_AND_VP (4)
  'Benefactor': 4, 'Celebrity': 4, 'Magnate': 4, 'A. Engineer': 4, 'A. Manufacturer': 4,
  'Administrator': 4, 'Forecaster': 4, 'Incorporator': 4, 'Innovator': 4, 'Politician': 4,
  'Promoter': 4, 'T. Politician': 4, 'Warmonger': 4,
  // RESOURCES_ON_CARDS (5)
  'Excentric': 5, 'Zoologist': 5, 'A. Zoologist': 5,
};

export const TILE_GREENERY = 1;
export const TILE_OCEAN = 2;
export const TILE_CITY = 3;
export const TILE_OTHER = 4;

export const BOARD_OFFSET =
  7 + 7 + EXPANSIONS.length + PHASES.length + (PARTIES.length + 1) + (PARTIES.length + 1) + (MAX_PLAYERS + 2) + 6;
export const MAP_SUMMARY_OFFSET = BOARD_OFFSET + (BOARDS.length + 1);
export const ENDGAME_OFFSET = MAP_SUMMARY_OFFSET + 11;
export const GLOBAL_FEATURES = ENDGAME_OFFSET + 7;
export const PLAYER_FEATURES = 2 + 2 * UNITS.length + 2 + TAGS.length + 7 + 6 + 3;
export const MILESTONE_FEATURES = MAX_PLAYERS + 3;
export const AWARD_V4_STATE_OFFSET = MAX_PLAYERS + 3;
export const AWARD_FEATURES = AWARD_V4_STATE_OFFSET + 9 + AWARD_CATEGORIES.length;
export const COLONY_FEATURES = MAX_PLAYERS + 4;
export const PARTY_FEATURES = 9;

// Layout of a choice's numeric row, in order.
const PAYMENT = 0;
const SCALARS = PAYMENT + PAYMENT_KEYS.length; // amount, cards named, deferred, nesting
const AMOUNTS = SCALARS + 4; // up to 6 individual SelectAmount slots
const TYPE = AMOUNTS + MAX_AMOUNTS;
const UNIT = TYPE + INPUT_TYPES.length;
export const TARGET = UNIT + UNITS.length; // seat of a targeted player relative to the decider, then neutral
export const SPACE_COORDS = TARGET + MAX_PLAYERS + 1; // has_space, norm_x, norm_y
const SPACE_TYPE = SPACE_COORDS + 3;
export const SPACE_BONUS = SPACE_TYPE + SPACE_TYPES.length + 1;
export const ADJACENT = SPACE_BONUS + SPACE_BONUSES.length + 1;
export const PARTY = ADJACENT + ADJACENCY.length; // 6 party one-hot + 5 live party stats
export const COLONY = PARTY + PARTIES.length + 5; // has_colony, track/6, traded, my_colonies/3, opp_colonies/3
export const MA_CONTEXT = COLONY + 5; // is_claim_milestone, is_fund_award, my_score/20, my_lead/20, is_leading, cost/20
export const ACTION_CTX = MA_CONTEXT + 6; // is_play_card, is_draft_pick, is_buy_card, is_blue_action, is_pass_or_end, draft_pack_size
export const SPACE_TWO_HOP = ACTION_CTX + 6; // isLegalCity, adjLegalCitySpots/6, adjBlockedHighVpCitySpots/6, adjCityBlockedByMine/6, twoHopMyCity/6, twoHopOppCity/6, twoHopGreenery/12
export const AWARD_V4 = SPACE_TWO_HOP + 7; // relLead, isTied, is2p, secondPlaceMargin/20, leadPerGenLeft, rateDiff/10, projectedLead/20, isProjectedLeading, category[6]
export const CHOICE_FEATURES = AWARD_V4 + 8 + AWARD_CATEGORIES.length;

/** One model input: its values in row-major order and the shape they fill. */
export type Tensor =
  {type: 'float32', data: Float32Array, dims: ReadonlyArray<number>} |
  {type: 'int32', data: Int32Array, dims: ReadonlyArray<number>};

/** The inputs of a model for one decision, named as in the exported ONNX graph. */
export type ModelInputs = Record<string, Tensor>;

/** The parts of a decision the encoders read. */
export type EncodableDecision = {
  prompt: string;
  choices: ReadonlyArray<ChoiceView>;
  observation: Observation;
  /** Facts about each space the choices name, keyed by space id. */
  spaces?: Readonly<Record<string, SpaceFacts>>;
  /** Cards already chosen earlier in an ongoing multi-step pick. */
  pendingCards?: ReadonlyArray<string>;
};

export type ChoiceContext = {
  colors?: ReadonlyArray<string>;
  players?: ReadonlyArray<PublicPlayer>;
  estGensLeftP?: number;
  spaces?: Readonly<Record<string, SpaceFacts>>;
  milestones?: ReadonlyArray<Observation['milestones'][number]>;
  awards?: ReadonlyArray<Observation['awards'][number]>;
  awardFundingCost?: number;
  colonies?: ReadonlyArray<ColonyObservation>;
  turmoil?: TurmoilObservation;
  rulingParty?: string;
  phase?: string;
};

function floats(dims: ReadonlyArray<number>): Tensor & {type: 'float32'} {
  return {type: 'float32', data: new Float32Array(dims.reduce((a, b) => a * b, 1)), dims};
}

function ints(dims: ReadonlyArray<number>): Tensor & {type: 'int32'} {
  return {type: 'int32', data: new Int32Array(dims.reduce((a, b) => a * b, 1)), dims};
}

// Python's `\d`, which matches every decimal digit, not only 0-9.
const DIGITS = /\p{Nd}+/gu;

/** Hashes `text` to a stable id in [1, `buckets`). Id 0 is kept for padding. */
export function bucket(text: string, buckets: number): number {
  return 1 + zlib.crc32(text) % (buckets - 1);
}

/** Maps a colony name to an id in [0, COLONY_TOKENS): 0 pad, 1..N known, N+1 unknown. */
export function colonyId(name: string | undefined): number {
  if (name === undefined || name === '') {
    return 0;
  }
  const index = COLONIES.indexOf(name);
  return index >= 0 ? index + 1 : COLONIES.length + 1;
}

/** Maps a board space id to an index below `MAX_SPACES`: Mars "05" to 5, Moon "m05" to 105. */
export function spaceIndex(spaceId: string): number {
  let index: number;
  if (/^[0-9]+$/.test(spaceId)) {
    index = Number(spaceId);
  } else if (/^m[0-9]+$/.test(spaceId)) {
    index = 100 + Number(spaceId.slice(1));
  } else {
    index = 100 + bucket(spaceId, MAX_SPACES - 100);
  }
  return Math.min(index, MAX_SPACES - 1);
}

/** The class of a tile type name: greenery, ocean, city or any other tile. */
export function tileClass(tile: string): number {
  if (tile === 'GREENERY') {
    return TILE_GREENERY;
  }
  if (tile === 'OCEAN') {
    return TILE_OCEAN;
  }
  if (tile.includes('CITY') || tile === 'CAPITAL') {
    return TILE_CITY;
  }
  return TILE_OTHER;
}

/** A stable id for what a decision asks, with card names and numbers left out. */
export function promptId(prompt: string): number {
  let text = prompt.replace(DIGITS, '#');
  if (text.startsWith('cards ') && text.endsWith(': pick another')) {
    text = 'cards: pick another';
  }
  return bucket(text, NAME_BUCKETS);
}

type Fields = Record<string, unknown>;

function isFields(value: unknown): value is Fields {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/* `value` as a number; anything else is an error, as a missing key is in Python. */
function numberOf(value: unknown, what: string): number {
  if (typeof value !== 'number') {
    throw new Error(`${what} is not a number: ${value}`);
  }
  return value;
}

/* The innermost response under any "or" choices; undefined when the choice is deferred. */
function leafOf(response: unknown): Fields | undefined {
  let leaf = isFields(response) ? response : undefined;
  while (leaf !== undefined && leaf.type === 'or') {
    leaf = isFields(leaf.response) ? leaf.response : undefined;
  }
  return leaf;
}

/* Every response object nested inside `response`, itself included. */
function walk(response: unknown): Array<Fields> {
  if (!isFields(response)) {
    return [];
  }
  const found = [response];
  for (const key of ['response', 'responses']) {
    const value = response[key];
    if (Array.isArray(value)) {
      value.forEach((item) => found.push(...walk(item)));
    } else {
      found.push(...walk(value));
    }
  }
  return found;
}

function leadOf(scores: ReadonlyArray<number>): number {
  if (scores.length === 0) {
    return 0;
  }
  const mine = scores[0];
  let bestOther = 0;
  if (scores.length > 1) {
    bestOther = scores[1];
    for (let i = 2; i < scores.length; i++) {
      if (scores[i] > bestOther) {
        bestOther = scores[i];
      }
    }
  }
  return mine - bestOther;
}

/**
 * Describes what kind of move a choice is, without the card, space or amount it names.
 *
 * "Play project card > Comet [megacredits:21]" becomes "Play project card|projectCard", and
 * "Pass for this generation" stays itself.
 */
export function choiceSkeleton(label: string, response: unknown): string {
  const parts = label.split(' > ');
  const leaf = leafOf(response);
  const leafType = leaf === undefined ? 'deferred' : String(leaf.type);
  let tail: string;
  if (leafType === 'option') {
    tail = parts[parts.length - 1];
  } else if (leafType === 'and' && leaf !== undefined && Array.isArray(leaf.responses)) {
    const subLabels = parts[parts.length - 1].split(' + ');
    const subResps = leaf.responses;
    if (subLabels.length === subResps.length) {
      tail = subLabels.map((subLabel, idx) => {
        const subLeaf = leafOf(subResps[idx]);
        const subType = subLeaf === undefined ? 'deferred' : String(subLeaf.type);
        return subType === 'option' ? subLabel : subType;
      }).join('+');
    } else {
      tail = leafType;
    }
  } else {
    tail = leafType;
  }
  return [...parts.slice(0, -1), tail].join('|').replace(DIGITS, '#');
}

function estimateGensLeftByPlayers(
  obs: Pick<Observation, 'generation' | 'temperature' | 'oxygen' | 'oceans' | 'maxTemperature' | 'maxOxygen' | 'maxOceans' | 'players'>,
): number {
  const maxTemp = obs.maxTemperature ?? 8;
  const maxOx = obs.maxOxygen ?? 14;
  const maxOc = obs.maxOceans ?? 9;
  const stepsLeftTemp = Math.max(0, (maxTemp - obs.temperature) / 2);
  const stepsLeftOx = Math.max(0, maxOx - obs.oxygen);
  const stepsLeftOc = Math.max(0, maxOc - obs.oceans);
  const totalStepsLeft = stepsLeftTemp + stepsLeftOx + stepsLeftOc;
  if (totalStepsLeft === 0) {
    return 0;
  }
  const totalMaxSteps = (maxTemp + 30) / 2 + maxOx + maxOc;
  const stepsDone = Math.max(0, totalMaxSteps - totalStepsLeft);
  const nPlayers = Math.max(obs.players.length, 1);
  const rate = Math.max(2 * nPlayers, stepsDone / Math.max(obs.generation - 1, 1));
  return Math.min(15, Math.max(1, Math.ceil(totalStepsLeft / rate)));
}

function awardGrowthRate(awardName: string, player: PublicPlayer): number {
  const prod = player.production;
  const income = Math.max(0, player.terraformRating + prod.megacredits);
  const playVelocity = Math.min(4, income / 20 + Math.min(player.handSize, 8) * 0.15);
  switch (awardName) {
  case 'Thermalist':
    return Math.max(0, prod.heat) + Math.max(0, prod.energy);
  case 'Miner':
    return Math.max(0, prod.steel) + Math.max(0, prod.titanium);
  case 'Industrialist':
    return Math.max(0, prod.steel) + Math.max(0, prod.energy);
  case 'Cultivator':
    return Math.max(0, prod.plants) / 8;
  case 'Excentric':
    return (player.animalTargets ?? 0) + (player.microbeTargets ?? 0) + (player.floaterTargets ?? 0);
  case 'Zoologist':
    return player.animalTargets ?? 0;
  case 'A. Zoologist':
    return (player.animalTargets ?? 0) + (player.microbeTargets ?? 0);
  case 'Benefactor':
    return 1.5 + Math.max(0, prod.plants) / 8 + Math.max(0, prod.heat + prod.energy) / 8;
  case 'Banker':
    return income / 25;
  case 'Visionary':
    return Math.min(4, income / 15);
  default: {
    const cat = AWARD_CATEGORY_INDEX[awardName];
    if (cat === 0) {
      return Math.max(0, prod.plants) / 8 + income / 25;
    }
    if (cat === 1) {
      return income / 30;
    }
    return playVelocity * 0.5;
  }
  }
}

type AwardV4Stats = {
  relLead: number;
  isTied: number;
  is2pWinnerTakeAll: number;
  secondPlaceMargin: number;
  leadPerGenLeft: number;
  myRate: number;
  oppMaxRate: number;
  projectedLead: number;
  isProjectedLeading: number;
};

function awardV4Stats(
  awardName: string,
  scores: ReadonlyArray<number>,
  players: ReadonlyArray<PublicPlayer>,
  colors: ReadonlyArray<string>,
  estGensLeftP: number,
): AwardV4Stats {
  const myScore = scores[0];
  const oppScores = scores.slice(1).sort((a, b) => b - a);
  const bestOpp = oppScores.length > 0 ? oppScores[0] : 0;
  const lead = myScore - bestOpp;
  const nPlayers = players.length > 0 ? players.length : (colors.length > 0 ? colors.length : scores.length);
  const is2pWinnerTakeAll = nPlayers === 2 ? 1 : 0;
  const denomScore = Math.max(Math.abs(myScore), Math.abs(bestOpp), 1);
  const relLead = lead / denomScore;
  const isTied = lead === 0 ? 1 : 0;
  const secondPlaceMargin = (nPlayers >= 3 && oppScores.length >= 2) ? myScore - oppScores[1] : 0;
  const denomGens = Math.max(estGensLeftP, 1);
  const leadPerGenLeft = Math.max(-2, Math.min(2, lead / (denomGens * 10)));
  let myRate = 0;
  let oppMaxRate = 0;
  if (players.length > 0) {
    myRate = awardGrowthRate(awardName, players[0]);
    if (players.length > 1) {
      oppMaxRate = awardGrowthRate(awardName, players[1]);
      for (let j = 2; j < players.length; j++) {
        const rate = awardGrowthRate(awardName, players[j]);
        if (rate > oppMaxRate) {
          oppMaxRate = rate;
        }
      }
    }
  }
  const projectedLead = lead + (myRate - oppMaxRate) * estGensLeftP;
  const isProjectedLeading = projectedLead > 0 ? 1 : 0;
  return {
    relLead,
    isTied,
    is2pWinnerTakeAll,
    secondPlaceMargin,
    leadPerGenLeft,
    myRate,
    oppMaxRate,
    projectedLead,
    isProjectedLeading,
  };
}

function playerBudgetStats(player: PublicPlayer, estGensLeftP: number): {
  purchasingPower: number,
  estRemainingMc: number,
  handPerGenLeft: number,
  handToBudget: number,
  excessHand: number,
} {
  const purchasingPower =
    Math.max(0, player.stock.megacredits) +
    Math.max(0, player.stock.steel) * player.steelValue +
    Math.max(0, player.stock.titanium) * player.titaniumValue;
  const incomePerGen = Math.max(0, player.terraformRating + player.production.megacredits);
  const estRemainingMc = purchasingPower + incomePerGen * estGensLeftP;
  const denomGens = Math.max(estGensLeftP, 1);
  const handPerGenLeft = player.handSize / (denomGens * 10);
  const handToBudget = Math.min(5, (player.handSize * 12) / Math.max(estRemainingMc, 12));
  const excessHand = Math.max(0, player.handSize - Math.max(1, estGensLeftP * 2)) / 10;
  return {purchasingPower, estRemainingMc, handPerGenLeft, handToBudget, excessHand};
}

function playerFeatures(
  player: Observation['players'][number],
  isFirst: boolean,
  vpDiff: number,
  estGensLeftP: number,
): Array<number> {
  const tags: Partial<Record<string, number>> = player.tags;
  const budget = playerBudgetStats(player, estGensLeftP);
  return [
    player.terraformRating / 50,
    player.victoryPoints / 100,
    ...UNITS.map((u) => player.stock[u] / (u === 'megacredits' ? 50 : 20)),
    ...UNITS.map((u) => (player.production[u] + (u === 'megacredits' ? 5 : 0)) / 20),
    player.steelValue / 3,
    player.titaniumValue / 4,
    ...TAGS.map((tag) => (tags[tag] ?? 0) / 10),
    player.handSize / 20,
    player.passed ? 1 : 0,
    player.colonies / 5,
    player.fleetSize / 3,
    player.tableau.length / 40,
    isFirst ? 1 : 0,
    1,
    // v3 appended engine summary and VP standing features.
    (player.cardDiscount ?? 0) / 6,
    (player.engineCards ?? 0) / 15,
    (player.animalTargets ?? 0) / 4,
    (player.microbeTargets ?? 0) / 4,
    (player.floaterTargets ?? 0) / 4,
    vpDiff / 50,
    // v4 appended endgame hand/budget features.
    budget.handPerGenLeft,
    budget.estRemainingMc / 200,
    budget.purchasingPower / 100,
  ];
}

function oneHot(value: string | undefined, vocabulary: ReadonlyArray<string>): Array<number> {
  return vocabulary.map((v) => value === v ? 1 : 0);
}

function oneHotWithOther(value: string | undefined, vocabulary: ReadonlyArray<string>): Array<number> {
  if (value === undefined || value === '') {
    return new Array<number>(vocabulary.length + 1).fill(0);
  }
  const hits = vocabulary.map((v) => value === v ? 1 : 0);
  hits.push(hits.some((x) => x > 0) ? 0 : 1);
  return hits;
}

/** Encodes an `Observation` into the model's state arrays, each without a batch axis. */
export function encodeState(
  cards: CardTable,
  obs: Observation,
  pendingCards?: ReadonlyArray<string>,
): Record<string, Tensor> {
  const players = obs.players.slice(0, MAX_PLAYERS);
  const seatOf = new Map<string, number>(players.map((p, i) => [p.color, i]));
  const firstPlayer = obs.firstPlayer;
  const turmoil = obs.turmoil;
  // 0 for nobody, 1 for the observer, 2 and up for opponents in seat order.
  const owner = (color: string | undefined) => color === undefined ? 0 : (seatOf.get(color) ?? MAX_PLAYERS - 1) + 1;
  const cardIds = (names: ReadonlyArray<string>, size: number) => {
    const tensor = ints([size]);
    names.slice(0, size).forEach((name, i) => {
      tensor.data[i] = cards.id(name);
    });
    return tensor;
  };

  const chairmanVec = new Array<number>(MAX_PLAYERS + 2).fill(0);
  if (turmoil === undefined || turmoil.chairman === undefined) {
    chairmanVec[0] = 1;
  } else if (turmoil.chairman === 'NEUTRAL') {
    chairmanVec[MAX_PLAYERS + 1] = 1;
  } else {
    chairmanVec[owner(turmoil.chairman)] = 1;
  }

  const expansions = new Set(obs.expansions ?? []);
  const dominantParty = turmoil?.dominantParty;
  const rulingParty = obs.rulingParty;
  const claimedCount = obs.milestoneClaimedCount ?? obs.milestones.filter((m) => m.claimedBy !== undefined).length;
  const fundedCount = obs.awardFundedCount ?? obs.awards.filter((a) => a.fundedBy !== undefined).length;
  const fundingCost = obs.awardFundingCost ?? 0;

  const maxTemp = obs.maxTemperature ?? 8;
  const maxOx = obs.maxOxygen ?? 14;
  const maxOc = obs.maxOceans ?? 9;
  const stepsLeftTemp = Math.max(0, (maxTemp - obs.temperature) / 2);
  const stepsLeftOx = Math.max(0, maxOx - obs.oxygen);
  const stepsLeftOc = Math.max(0, maxOc - obs.oceans);
  const totalStepsLeft = stepsLeftTemp + stepsLeftOx + stepsLeftOc;
  const totalMaxSteps = (maxTemp + 30) / 2 + maxOx + maxOc;
  const stepsDone = Math.max(0, totalMaxSteps - totalStepsLeft);
  const progressFrac = totalMaxSteps > 0 ? stepsDone / totalMaxSteps : 1;
  const rate = Math.max(4, stepsDone / Math.max(obs.generation - 1, 1));
  const estGensLeft = Math.min(15, Math.max(1, Math.ceil(totalStepsLeft / rate)));
  const estGensLeftP = estimateGensLeftByPlayers(obs);
  const ms = obs.mapSummary;
  const mapSummaryVec = ms === undefined ? new Array<number>(11).fill(0) : [
    ms.totalLand > 0 ? ms.emptyLand / ms.totalLand : 0,
    ms.legalCityCount / 50,
    ms.bestCityAdjGreenery / 6,
    ms.citySpots2PlusGreenery / 10,
    ms.bestCityAdjEmpty / 6,
    ms.bestCityAdjOcean / 6,
    ms.openSlotsMyCities / 15,
    ms.openSlotsOppCities / 15,
    ms.bestGreeneryNetCityVp / 3,
    ms.myCityVp / 20,
    ms.bestOppCityVp / 20,
  ];
  const observerBudget = players.length > 0 ? playerBudgetStats(players[0], estGensLeftP) : undefined;

  const globals = floats([GLOBAL_FEATURES]);
  globals.data.set([
    obs.generation / 20,
    (obs.temperature + 30) / 38,
    obs.oxygen / 14,
    obs.oceans / 9,
    obs.venus / 30,
    obs.deckSize / 200,
    obs.players.length / MAX_PLAYERS,
    (obs.actionsTaken ?? 0) / 2,
    (firstPlayer !== undefined && players.length > 0 && players[0].color === firstPlayer) ? 1 : 0,
    claimedCount / 3,
    fundedCount / 3,
    fundingCost / 20,
    turmoil !== undefined ? turmoil.influence / 5 : 0,
    (turmoil !== undefined && turmoil.lobbyAvailable) ? 1 : 0,
    ...EXPANSIONS.map((exp) => expansions.has(exp) ? 1 : 0),
    ...oneHot(obs.phase, PHASES),
    ...oneHot(rulingParty, PARTIES),
    rulingParty === undefined ? 1 : 0,
    ...oneHot(dominantParty, PARTIES),
    dominantParty === undefined ? 1 : 0,
    ...chairmanVec,
    // v3 appended board-aware remaining steps and board identity.
    stepsLeftTemp / 22,
    stepsLeftOx / 18,
    stepsLeftOc / 15,
    totalStepsLeft / 55,
    progressFrac,
    estGensLeft / 15,
    ...oneHotWithOther(obs.boardName === undefined ? undefined : normalizeBoardName(obs.boardName), BOARDS),
    // v4 appended open-map opportunity summary and endgame pace / hand-vs-budget features.
    ...mapSummaryVec,
    estGensLeftP / 15,
    estGensLeftP === 0 ? 1 : 0,
    estGensLeftP <= 2 ? 1 : 0,
    obs.players.length === 2 ? 1 : 0,
    observerBudget !== undefined ? observerBudget.handPerGenLeft : 0,
    observerBudget !== undefined ? observerBudget.handToBudget : 0,
    observerBudget !== undefined ? observerBudget.excessHand : 0,
  ]);

  const playerRows = floats([MAX_PLAYERS, PLAYER_FEATURES]);
  const tableau = ints([MAX_PLAYERS, MAX_TABLEAU]);
  const tableauResources = floats([MAX_PLAYERS, MAX_TABLEAU]);
  const tableauTapped = floats([MAX_PLAYERS, MAX_TABLEAU]);
  const playerMask = floats([MAX_PLAYERS]);
  players.forEach((player, i) => {
    let vpDiff = 0;
    if (players.length > 1) {
      let bestOther = -Infinity;
      for (let j = 0; j < players.length; j++) {
        if (j !== i && players[j].victoryPoints > bestOther) {
          bestOther = players[j].victoryPoints;
        }
      }
      vpDiff = player.victoryPoints - bestOther;
    }
    playerRows.data.set(
      playerFeatures(player, firstPlayer !== undefined && player.color === firstPlayer, vpDiff, estGensLeftP),
      i * PLAYER_FEATURES,
    );
    playerMask.data[i] = 1;
    player.tableau.slice(0, MAX_TABLEAU).forEach((card, j) => {
      tableau.data[i * MAX_TABLEAU + j] = cards.id(card.name);
      tableauResources.data[i * MAX_TABLEAU + j] = card.resources / 5;
      tableauTapped.data[i * MAX_TABLEAU + j] = card.tapped ? 1 : 0;
    });
  });

  const boardTile = ints([MAX_SPACES]);
  const boardOwner = ints([MAX_SPACES]);
  const boardCoords = floats([MAX_SPACES, 2]);
  for (const tile of obs.board) {
    const index = spaceIndex(tile.space);
    boardTile.data[index] = tileClass(tile.tile);
    boardOwner.data[index] = owner(tile.owner);
    if (tile.x !== undefined && tile.y !== undefined) {
      boardCoords.data[index * 2] = (tile.x - 4) / 4;
      boardCoords.data[index * 2 + 1] = (tile.y - 4) / 4;
    }
  }

  const milestones = ints([MAX_MILESTONES]);
  const milestoneOwner = ints([MAX_MILESTONES]);
  const milestoneFeatures = floats([MAX_MILESTONES, MILESTONE_FEATURES]);
  obs.milestones.slice(0, MAX_MILESTONES).forEach((milestone, i) => {
    milestones.data[i] = bucket(milestone.name, NAME_BUCKETS);
    milestoneOwner.data[i] = owner(milestone.claimedBy);
    const scores = milestone.scores ?? [];
    if (scores.length > 0) {
      const clipped = scores.slice(0, MAX_PLAYERS);
      clipped.forEach((score, j) => {
        milestoneFeatures.data[i * MILESTONE_FEATURES + j] = Math.fround(score) / 20;
      });
      milestoneFeatures.data[i * MILESTONE_FEATURES + MAX_PLAYERS] = Math.fround(leadOf(clipped)) / 20;
    }
    milestoneFeatures.data[i * MILESTONE_FEATURES + MAX_PLAYERS + 1] = milestone.canClaim ? 1 : 0;
    milestoneFeatures.data[i * MILESTONE_FEATURES + MAX_PLAYERS + 2] = milestone.claimedBy !== undefined ? 1 : 0;
  });

  const awards = ints([MAX_MILESTONES]);
  const awardOwner = ints([MAX_MILESTONES]);
  const awardFeatures = floats([MAX_MILESTONES, AWARD_FEATURES]);
  const colors = players.map((p) => p.color);
  obs.awards.slice(0, MAX_MILESTONES).forEach((award, i) => {
    const base = i * AWARD_FEATURES;
    awards.data[i] = bucket(award.name, NAME_BUCKETS);
    awardOwner.data[i] = owner(award.fundedBy);
    const scores = award.scores.slice(0, MAX_PLAYERS);
    if (scores.length > 0) {
      scores.forEach((score, j) => {
        awardFeatures.data[base + j] = Math.fround(score) / 20;
      });
      const lead = leadOf(scores);
      awardFeatures.data[base + MAX_PLAYERS] = Math.fround(lead) / 20;
      awardFeatures.data[base + MAX_PLAYERS + 1] = lead > 0 ? 1 : 0;
      const stats = awardV4Stats(award.name, scores, players, colors, estGensLeftP);
      awardFeatures.data[base + AWARD_V4_STATE_OFFSET] = stats.relLead;
      awardFeatures.data[base + AWARD_V4_STATE_OFFSET + 1] = stats.isTied;
      awardFeatures.data[base + AWARD_V4_STATE_OFFSET + 2] = stats.is2pWinnerTakeAll;
      awardFeatures.data[base + AWARD_V4_STATE_OFFSET + 3] = stats.secondPlaceMargin / 20;
      awardFeatures.data[base + AWARD_V4_STATE_OFFSET + 4] = stats.leadPerGenLeft;
      awardFeatures.data[base + AWARD_V4_STATE_OFFSET + 5] = stats.myRate / 10;
      awardFeatures.data[base + AWARD_V4_STATE_OFFSET + 6] = stats.oppMaxRate / 10;
      awardFeatures.data[base + AWARD_V4_STATE_OFFSET + 7] = stats.projectedLead / 20;
      awardFeatures.data[base + AWARD_V4_STATE_OFFSET + 8] = stats.isProjectedLeading;
    }
    const catIdx = AWARD_CATEGORY_INDEX[award.name];
    if (catIdx !== undefined) {
      awardFeatures.data[base + AWARD_V4_STATE_OFFSET + 9 + catIdx] = 1;
    }
    awardFeatures.data[base + MAX_PLAYERS + 2] = award.fundedBy !== undefined ? 1 : 0;
  });

  const colonies = ints([MAX_COLONIES]);
  const colonyFeatures = floats([MAX_COLONIES, COLONY_FEATURES]);
  (obs.colonies ?? []).slice(0, MAX_COLONIES).forEach((colony, i) => {
    colonies.data[i] = colonyId(colony.name);
    const owners = colony.owners ?? [];
    colonyFeatures.data[i * COLONY_FEATURES] = Math.fround(colony.track) / 6;
    colonyFeatures.data[i * COLONY_FEATURES + 1] = colony.traded ? 1 : 0;
    const counts = new Array<number>(MAX_PLAYERS).fill(0);
    for (const color of owners) {
      const seat = seatOf.get(color);
      if (seat !== undefined && seat < MAX_PLAYERS) {
        counts[seat]++;
      }
    }
    for (let seat = 0; seat < MAX_PLAYERS; seat++) {
      colonyFeatures.data[i * COLONY_FEATURES + 2 + seat] = Math.fround(counts[seat]) / 3;
    }
    colonyFeatures.data[i * COLONY_FEATURES + 2 + MAX_PLAYERS] = Math.fround(owners.length) / 3;
    colonyFeatures.data[i * COLONY_FEATURES + 3 + MAX_PLAYERS] = (owners.length < 3 && counts[0] === 0) ? 1 : 0;
  });

  const parties = floats([PARTIES.length, PARTY_FEATURES]);
  if (turmoil !== undefined) {
    const byName = new Map<string, TurmoilPartyObservation>(turmoil.parties.map((p) => [p.name, p]));
    PARTIES.forEach((name, i) => {
      const info = byName.get(name);
      if (info === undefined) {
        return;
      }
      const delegates = info.delegates ?? [];
      const mine = delegates.length > 0 ? delegates[0] : 0;
      let maxOpp = 0;
      for (let j = 1; j < delegates.length; j++) {
        if (delegates[j] > maxOpp) {
          maxOpp = delegates[j];
        }
      }
      const neutral = info.neutralDelegates ?? 0;
      const total = delegates.reduce((acc, d) => acc + d, 0) + neutral;
      const leader = info.leader;
      const leaderMe = (leader !== undefined && players.length > 0 && leader === players[0].color) ? 1 : 0;
      const leaderOpp = (leader !== undefined && leader !== 'NEUTRAL' && leaderMe === 0) ? 1 : 0;
      parties.data.set([
        1,
        rulingParty === name ? 1 : 0,
        dominantParty === name ? 1 : 0,
        leaderMe,
        leaderOpp,
        mine / 5,
        maxOpp / 5,
        neutral / 5,
        total / 10,
      ], i * PARTY_FEATURES);
    });
  }

  return {
    globals,
    players: playerRows,
    player_mask: playerMask,
    hand: cardIds(obs.hand, MAX_HAND),
    preludes: cardIds(obs.preludes, MAX_PRELUDES),
    pending: cardIds(pendingCards ?? [], MAX_PENDING),
    tableau,
    tableau_resources: tableauResources,
    tableau_tapped: tableauTapped,
    board_tile: boardTile,
    board_owner: boardOwner,
    board_coords: boardCoords,
    milestones,
    milestone_owner: milestoneOwner,
    milestone_features: milestoneFeatures,
    awards,
    award_owner: awardOwner,
    award_features: awardFeatures,
    colonies,
    colony_features: colonyFeatures,
    parties,
  };
}

function setTarget(row: Float32Array, at: number, target: string, colors: ReadonlyArray<string>): void {
  const seat = target === 'NEUTRAL' ? MAX_PLAYERS : colors.indexOf(target);
  if (seat >= 0) {
    row[at + TARGET + Math.min(seat, MAX_PLAYERS)] = 1;
  }
}

/**
 * Encodes a decision's choices into arrays with one row per choice.
 */
export function encodeChoices(
  cards: CardTable,
  choices: ReadonlyArray<ChoiceView>,
  context: ChoiceContext = {},
): Record<string, Tensor> {
  const colors = context.colors ?? [];
  const contextPlayers = (context.players ?? []).slice(0, MAX_PLAYERS);
  const estGensLeftP = context.estGensLeftP ?? 0;
  const spaces = context.spaces ?? {};
  const milestonesByName = new Map((context.milestones ?? []).map((m) => [m.name, m]));
  const awardsByName = new Map((context.awards ?? []).map((a) => [a.name, a]));
  const coloniesByName = new Map((context.colonies ?? []).map((c) => [c.name, c]));
  const turmoil = context.turmoil;
  const rulingParty = context.rulingParty;
  const dominantParty = turmoil?.dominantParty;
  const partiesByName = new Map((turmoil?.parties ?? []).map((p) => [p.name, p]));
  const fundingCost = context.awardFundingCost ?? 0;
  const phase = context.phase;
  const isDraftPhase = phase === 'drafting' || phase === 'initial_drafting';

  const n = choices.length;
  const kind = ints([n]);
  const cardIds = ints([n, MAX_CHOICE_CARDS]);
  const colony = ints([n]);
  const entityName = ints([n]);
  const numeric = floats([n, CHOICE_FEATURES]);
  const row = numeric.data;

  choices.forEach((choice, i) => {
    const at = i * CHOICE_FEATURES;
    // Sums the way numpy adds a number to a float32 cell: in float32.
    const add = (offset: number, value: number) => {
      row[at + offset] += Math.fround(value);
    };
    const label = choice.label;
    const response: unknown = choice.response;
    const meta = choice.meta;
    kind.data[i] = bucket(choiceSkeleton(label, response), KIND_BUCKETS);
    const names: Array<string> = [];
    const leaf = leafOf(response);
    const leafType = leaf === undefined ? 'deferred' : leaf.type;
    const walked = walk(response);
    let amountSlot = 0;
    let hasWalkAmount = false;
    let hasSpace = false;
    let partyName: string | undefined = meta?.party;
    let colonyName: string | undefined = meta?.colony;

    for (const part of walked) {
      const type = part.type;
      if (type === 'projectCard') {
        names.push(String(part.card));
      }
      if (type === 'card' && Array.isArray(part.cards)) {
        names.push(...part.cards.map(String));
      }
      if (isFields(part.payment)) {
        const payment = part.payment;
        PAYMENT_KEYS.forEach((key, j) => {
          add(PAYMENT + j, payment[key] === undefined ? 0 : numberOf(payment[key], `payment ${key}`) / 20);
        });
      }
      if (type === 'amount' || type === 'deltaProject') {
        const val = numberOf(part.amount, 'amount') / 20;
        add(SCALARS, val);
        hasWalkAmount = true;
        if (amountSlot < MAX_AMOUNTS) {
          row[at + AMOUNTS + amountSlot] = val;
          amountSlot++;
        }
      }
      if (type === 'space' && !hasSpace) {
        hasSpace = true;
        row[at + SPACE_COORDS] = 1;
        const spaceId = String(part.spaceId);
        const facts = spaces[spaceId];
        if (facts !== undefined) {
          if (facts.x !== undefined && facts.y !== undefined) {
            row[at + SPACE_COORDS + 1] = (facts.x - 4) / 4;
            row[at + SPACE_COORDS + 2] = (facts.y - 4) / 4;
          }
          const typeIndex = SPACE_TYPES.indexOf(facts.type);
          row[at + SPACE_TYPE + (typeIndex >= 0 ? typeIndex : SPACE_TYPES.length)] = 1;
          for (const bonus of facts.bonus) {
            const j = SPACE_BONUSES.indexOf(bonus);
            add(SPACE_BONUS + (j >= 0 ? j : SPACE_BONUSES.length), 0.5);
          }
          ADJACENCY.forEach((key, j) => {
            row[at + ADJACENT + j] = (facts.adjacent[key] ?? 0) / 6;
          });
          const twoHop = facts.twoHop;
          if (twoHop !== undefined) {
            row[at + SPACE_TWO_HOP] = twoHop.isLegalCity;
            row[at + SPACE_TWO_HOP + 1] = twoHop.adjLegalCitySpots / 6;
            row[at + SPACE_TWO_HOP + 2] = twoHop.adjBlockedHighVpCitySpots / 6;
            row[at + SPACE_TWO_HOP + 3] = twoHop.adjCityBlockedByMine / 6;
            row[at + SPACE_TWO_HOP + 4] = twoHop.twoHopMyCity / 6;
            row[at + SPACE_TWO_HOP + 5] = twoHop.twoHopOppCity / 6;
            row[at + SPACE_TWO_HOP + 6] = twoHop.twoHopGreenery / 12;
          }
        }
      }
      if ((type === 'resources' || type === 'productionToLose') && isFields(part.units)) {
        const units = part.units;
        UNITS.forEach((unit, j) => add(UNIT + j, numberOf(units[unit], `units ${unit}`) / 5));
      }
      if (type === 'resource' && typeof part.resource === 'string') {
        const idx = (UNITS as ReadonlyArray<string>).indexOf(part.resource);
        if (idx >= 0) {
          add(UNIT + idx, 1);
        }
      }
      if (type === 'player' || type === 'delegate') {
        setTarget(row, at, String(part.player), colors);
      }
      if (type === 'party' && partyName === undefined && typeof part.partyName === 'string') {
        partyName = part.partyName;
      }
      if (type === 'colony' && colonyName === undefined && typeof part.colonyName === 'string') {
        colonyName = part.colonyName;
      }
      if (type === 'globalEvent' && entityName.data[i] === 0 && typeof part.globalEventName === 'string' && part.globalEventName !== '') {
        entityName.data[i] = bucket(part.globalEventName, NAME_BUCKETS);
      }
    }

    if (meta?.card !== undefined && meta.card !== '') {
      names.push(meta.card);
    }
    if (meta?.target !== undefined) {
      setTarget(row, at, meta.target, colors);
    }
    if (meta?.amount !== undefined && !hasWalkAmount) {
      row[at + SCALARS] = meta.amount / 20;
    }

    if (partyName !== undefined) {
      const idx = PARTIES.indexOf(partyName);
      if (idx >= 0) {
        row[at + PARTY + idx] = 1;
      }
      const base = PARTY + PARTIES.length;
      row[at + base] = rulingParty === partyName ? 1 : 0;
      row[at + base + 1] = dominantParty === partyName ? 1 : 0;
      const info = partiesByName.get(partyName);
      if (info !== undefined) {
        const delegates = info.delegates ?? [];
        const mine = delegates.length > 0 ? delegates[0] : 0;
        let maxOpp = 0;
        for (let j = 1; j < delegates.length; j++) {
          if (delegates[j] > maxOpp) {
            maxOpp = delegates[j];
          }
        }
        const total = delegates.reduce((acc, d) => acc + d, 0) + (info.neutralDelegates ?? 0);
        row[at + base + 2] = mine / 5;
        row[at + base + 3] = maxOpp / 5;
        row[at + base + 4] = total / 10;
      }
    }

    if (colonyName !== undefined) {
      colony.data[i] = colonyId(colonyName);
      row[at + COLONY] = 1;
      const info = coloniesByName.get(colonyName);
      if (info !== undefined) {
        row[at + COLONY + 1] = Math.fround(info.track) / 6;
        row[at + COLONY + 2] = info.traded ? 1 : 0;
        const owners = info.owners ?? [];
        const myColor = colors.length > 0 ? colors[0] : undefined;
        let myCount = 0;
        for (const c of owners) {
          if (myColor !== undefined && c === myColor) {
            myCount++;
          }
        }
        const oppCount = owners.length - myCount;
        row[at + COLONY + 3] = Math.fround(myCount) / 3;
        row[at + COLONY + 4] = Math.fround(oppCount) / 3;
      }
    }

    const parts = label.split(' > ');
    const maTail = parts[parts.length - 1];
    if (meta?.milestone !== undefined || (parts.length >= 2 && parts[0] === 'Claim a milestone')) {
      const mName = meta?.milestone ?? maTail;
      entityName.data[i] = bucket(mName, NAME_BUCKETS);
      const mInfo = milestonesByName.get(mName);
      row[at + MA_CONTEXT] = 1;
      if (mInfo !== undefined && mInfo.scores !== undefined && mInfo.scores.length > 0) {
        const lead = leadOf(mInfo.scores);
        row[at + MA_CONTEXT + 2] = Math.fround(mInfo.scores[0]) / 20;
        row[at + MA_CONTEXT + 3] = Math.fround(lead) / 20;
        row[at + MA_CONTEXT + 4] = lead >= 0 ? 1 : 0;
      }
      row[at + MA_CONTEXT + 5] = Math.fround(8) / 20;
    } else if (meta?.award !== undefined || (parts.length >= 2 && parts[0].startsWith('Fund an award'))) {
      const aName = meta?.award ?? maTail;
      entityName.data[i] = bucket(aName, NAME_BUCKETS);
      const aInfo = awardsByName.get(aName);
      row[at + MA_CONTEXT + 1] = 1;
      if (aInfo !== undefined && aInfo.scores.length > 0) {
        const scores = aInfo.scores.slice(0, MAX_PLAYERS);
        const lead = leadOf(scores);
        row[at + MA_CONTEXT + 2] = Math.fround(scores[0]) / 20;
        row[at + MA_CONTEXT + 3] = Math.fround(lead) / 20;
        row[at + MA_CONTEXT + 4] = lead > 0 ? 1 : 0;
        const stats = awardV4Stats(aName, scores, contextPlayers, colors, estGensLeftP);
        row[at + AWARD_V4] = stats.relLead;
        row[at + AWARD_V4 + 1] = stats.isTied;
        row[at + AWARD_V4 + 2] = stats.is2pWinnerTakeAll;
        row[at + AWARD_V4 + 3] = stats.secondPlaceMargin / 20;
        row[at + AWARD_V4 + 4] = stats.leadPerGenLeft;
        row[at + AWARD_V4 + 5] = (stats.myRate - stats.oppMaxRate) / 10;
        row[at + AWARD_V4 + 6] = stats.projectedLead / 20;
        row[at + AWARD_V4 + 7] = stats.isProjectedLeading;
      }
      const catIdx = AWARD_CATEGORY_INDEX[aName];
      if (catIdx !== undefined) {
        row[at + AWARD_V4 + 8 + catIdx] = 1;
      }
      const cost = meta?.amount ?? fundingCost;
      row[at + MA_CONTEXT + 5] = Math.fround(cost) / 20;
    }

    names.slice(0, MAX_CHOICE_CARDS).forEach((name, j) => {
      cardIds.data[i * MAX_CHOICE_CARDS + j] = cards.id(name);
    });
    row[at + SCALARS + 1] = names.length / 10;
    row[at + SCALARS + 2] = response === undefined ? 1 : 0;
    row[at + SCALARS + 3] = walked.length / 10;
    const typeIndex = typeof leafType === 'string' ? INPUT_TYPES.indexOf(leafType) : -1;
    if (typeIndex >= 0) {
      row[at + TYPE + typeIndex] = 1;
    }
    row[at + ACTION_CTX] = leafType === 'projectCard' ? 1 : 0;
    row[at + ACTION_CTX + 1] = (isDraftPhase && leafType === 'card') ? 1 : 0;
    row[at + ACTION_CTX + 2] = (phase === 'research' && leafType === 'card') ? 1 : 0;
    row[at + ACTION_CTX + 3] = label.startsWith('Perform an action from a played card') ? 1 : 0;
    row[at + ACTION_CTX + 4] = (label === 'Pass for this generation' || label === 'End Turn') ? 1 : 0;
    row[at + ACTION_CTX + 5] = isDraftPhase ? choices.length / 4 : 0;
  });
  return {kind, cards: cardIds, colony, entity_name: entityName, numeric};
}

/* `tensor` with a leading batch axis of one. */
function batchOfOne(tensor: Tensor): Tensor {
  return {...tensor, dims: [1, ...tensor.dims]};
}

/** Encodes `decision` as the model's inputs for a batch of one decision. */
export function encodeDecision(cards: CardTable, decision: EncodableDecision): ModelInputs {
  const inputs: ModelInputs = {};
  for (const [key, tensor] of Object.entries(encodeState(cards, decision.observation, decision.pendingCards))) {
    inputs[`state_${key}`] = batchOfOne(tensor);
  }
  const obs = decision.observation;
  const context: ChoiceContext = {
    colors: obs.players.map((p) => p.color),
    players: obs.players,
    estGensLeftP: estimateGensLeftByPlayers(obs),
    spaces: decision.spaces,
    milestones: obs.milestones,
    awards: obs.awards,
    awardFundingCost: obs.awardFundingCost,
    colonies: obs.colonies,
    turmoil: obs.turmoil,
    rulingParty: obs.rulingParty,
    phase: obs.phase,
  };
  for (const [key, tensor] of Object.entries(encodeChoices(cards, decision.choices, context))) {
    inputs[`choice_${key}`] = batchOfOne(tensor);
  }
  inputs.prompt = {type: 'int32', data: Int32Array.of(promptId(decision.prompt)), dims: [1]};
  const mask = floats([1, decision.choices.length]);
  mask.data.fill(1);
  inputs.choice_mask = mask;
  return inputs;
}
