import * as zlib from 'zlib';
import {Observation, SpaceFacts} from '@/server/harness/Observation';
import {ChoiceView} from '@/server/harness/Policy';
import {CardTable, PAD} from './CardTable';

// The encoders of ml/tmbot/encode.py, ported so the game server can run an exported model
// (`model.onnx`) without Python. Every constant, list order and number must match the Python
// code the model was trained with; ml/tests/test_encode_ts.py compares both on real games.

export const MAX_PLAYERS = 5;
export const MAX_HAND = 40;
export const MAX_PRELUDES = 4;
export const MAX_TABLEAU = 80;
export const MAX_SPACES = 160;
export const MAX_MILESTONES = 8;
export const MAX_CHOICE_CARDS = 4;
export const KIND_BUCKETS = 4096;
export const NAME_BUCKETS = 256;

const TAGS = [
  'building', 'space', 'science', 'power', 'earth', 'jovian', 'venus', 'plant', 'microbe',
  'animal', 'city', 'moon', 'mars', 'crime', 'wild', 'event', 'clone',
];
const UNITS = ['megacredits', 'steel', 'titanium', 'plants', 'energy', 'heat'] as const;
const PHASES = [
  'initial_drafting', 'preludes', 'ceos', 'research', 'drafting', 'action', 'production',
  'solar', 'intergeneration', 'end',
];
const PARTIES = ['Mars First', 'Scientists', 'Unity', 'Kelvinists', 'Reds', 'Greens'];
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
const ADJACENCY = ['ocean', 'greenery', 'city', 'otherTile', 'mine', 'opponents', 'emptyLand'] as const;

export const TILE_GREENERY = 1;
export const TILE_OCEAN = 2;
export const TILE_CITY = 3;
export const TILE_OTHER = 4;

export const GLOBAL_FEATURES = 7 + PHASES.length + PARTIES.length + 1;
export const PLAYER_FEATURES = 2 + 2 * UNITS.length + 2 + TAGS.length + 6;

// Layout of a choice's numeric row, in order.
const PAYMENT = 0;
const SCALARS = PAYMENT + PAYMENT_KEYS.length; // amount, cards named, deferred, nesting
const TYPE = SCALARS + 4;
const UNIT = TYPE + INPUT_TYPES.length;
export const TARGET = UNIT + UNITS.length; // seat of a targeted player relative to the decider, then neutral
const SPACE_TYPE = TARGET + MAX_PLAYERS + 1;
export const SPACE_BONUS = SPACE_TYPE + SPACE_TYPES.length + 1;
export const ADJACENT = SPACE_BONUS + SPACE_BONUSES.length + 1;
export const CHOICE_FEATURES = ADJACENT + ADJACENCY.length;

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
  const tail = leafType === 'option' ? parts[parts.length - 1] : leafType;
  return [...parts.slice(0, -1), tail].join('|').replace(DIGITS, '#');
}

function playerFeatures(player: Observation['players'][number]): Array<number> {
  const tags: Partial<Record<string, number>> = player.tags;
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
    1,
  ];
}

function oneHot(value: string | undefined, vocabulary: ReadonlyArray<string>): Array<number> {
  return vocabulary.map((v) => value === v ? 1 : 0);
}

/** Encodes an `Observation` into the model's state arrays, each without a batch axis. */
export function encodeState(cards: CardTable, obs: Observation): Record<string, Tensor> {
  const players = obs.players.slice(0, MAX_PLAYERS);
  const seatOf = new Map<string, number>(players.map((p, i) => [p.color, i]));
  // 0 for nobody, 1 for the observer, 2 and up for opponents in seat order.
  const owner = (color: string | undefined) => color === undefined ? 0 : (seatOf.get(color) ?? MAX_PLAYERS - 1) + 1;
  const cardIds = (names: ReadonlyArray<string>, size: number) => {
    const tensor = ints([size]);
    names.slice(0, size).forEach((name, i) => {
      tensor.data[i] = cards.id(name);
    });
    return tensor;
  };

  const globals = floats([GLOBAL_FEATURES]);
  globals.data.set([
    obs.generation / 20,
    (obs.temperature + 30) / 38,
    obs.oxygen / 14,
    obs.oceans / 9,
    obs.venus / 30,
    obs.deckSize / 200,
    obs.players.length / MAX_PLAYERS,
    ...oneHot(obs.phase, PHASES),
    ...oneHot(obs.rulingParty, PARTIES),
    obs.rulingParty === undefined ? 1 : 0,
  ]);

  const playerRows = floats([MAX_PLAYERS, PLAYER_FEATURES]);
  const tableau = ints([MAX_PLAYERS, MAX_TABLEAU]);
  const tableauResources = floats([MAX_PLAYERS, MAX_TABLEAU]);
  const playerMask = floats([MAX_PLAYERS]);
  players.forEach((player, i) => {
    playerRows.data.set(playerFeatures(player), i * PLAYER_FEATURES);
    playerMask.data[i] = 1;
    player.tableau.slice(0, MAX_TABLEAU).forEach((card, j) => {
      tableau.data[i * MAX_TABLEAU + j] = cards.id(card.name);
      tableauResources.data[i * MAX_TABLEAU + j] = card.resources / 5;
    });
  });

  const boardTile = ints([MAX_SPACES]);
  const boardOwner = ints([MAX_SPACES]);
  for (const tile of obs.board) {
    const index = spaceIndex(tile.space);
    boardTile.data[index] = tileClass(tile.tile);
    boardOwner.data[index] = owner(tile.owner);
  }

  const milestones = ints([MAX_MILESTONES]);
  const milestoneOwner = ints([MAX_MILESTONES]);
  obs.milestones.slice(0, MAX_MILESTONES).forEach((milestone, i) => {
    milestones.data[i] = bucket(milestone.name, NAME_BUCKETS);
    milestoneOwner.data[i] = owner(milestone.claimedBy);
  });

  const awards = ints([MAX_MILESTONES]);
  const awardOwner = ints([MAX_MILESTONES]);
  const awardScores = floats([MAX_MILESTONES, MAX_PLAYERS]);
  obs.awards.slice(0, MAX_MILESTONES).forEach((award, i) => {
    awards.data[i] = bucket(award.name, NAME_BUCKETS);
    awardOwner.data[i] = owner(award.fundedBy);
    // As numpy computes it: the score in float32, then divided in float32.
    award.scores.slice(0, MAX_PLAYERS).forEach((score, j) => {
      awardScores.data[i * MAX_PLAYERS + j] = Math.fround(score) / 20;
    });
  });

  return {
    globals,
    players: playerRows,
    player_mask: playerMask,
    hand: cardIds(obs.hand, MAX_HAND),
    preludes: cardIds(obs.preludes, MAX_PRELUDES),
    tableau,
    tableau_resources: tableauResources,
    board_tile: boardTile,
    board_owner: boardOwner,
    milestones,
    milestone_owner: milestoneOwner,
    awards,
    award_owner: awardOwner,
    award_scores: awardScores,
  };
}

/**
 * Encodes a decision's choices into arrays with one row per choice.
 *
 * `colors` is the observation's seat order, for targeted players, and `spaces` describes the
 * spaces the choices name.
 */
export function encodeChoices(
  cards: CardTable,
  choices: ReadonlyArray<ChoiceView>,
  colors: ReadonlyArray<string> = [],
  spaces: Readonly<Record<string, SpaceFacts>> = {},
): Record<string, Tensor> {
  const n = choices.length;
  const kind = ints([n]);
  const cardIds = ints([n, MAX_CHOICE_CARDS]);
  const space = ints([n]);
  const numeric = floats([n, CHOICE_FEATURES]);
  const row = numeric.data;
  choices.forEach((choice, i) => {
    const at = i * CHOICE_FEATURES;
    // Sums the way numpy adds a number to a float32 cell: in float32.
    const add = (offset: number, value: number) => {
      row[at + offset] += Math.fround(value);
    };
    const response: unknown = choice.response;
    kind.data[i] = bucket(choiceSkeleton(choice.label, response), KIND_BUCKETS);
    const names: Array<string> = [];
    const leaf = leafOf(response);
    const leafType = leaf === undefined ? 'deferred' : leaf.type;
    for (const part of walk(response)) {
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
        add(SCALARS, numberOf(part.amount, 'amount') / 20);
      }
      if (type === 'space' && space.data[i] === PAD) {
        const spaceId = String(part.spaceId);
        space.data[i] = spaceIndex(spaceId);
        const facts = spaces[spaceId];
        if (facts !== undefined) {
          const typeIndex = SPACE_TYPES.indexOf(facts.type);
          row[at + SPACE_TYPE + (typeIndex >= 0 ? typeIndex : SPACE_TYPES.length)] = 1;
          for (const bonus of facts.bonus) {
            const j = SPACE_BONUSES.indexOf(bonus);
            add(SPACE_BONUS + (j >= 0 ? j : SPACE_BONUSES.length), 0.5);
          }
          ADJACENCY.forEach((key, j) => {
            row[at + ADJACENT + j] = facts.adjacent[key] / 6;
          });
        }
      }
      if ((type === 'resources' || type === 'productionToLose') && isFields(part.units)) {
        const units = part.units;
        UNITS.forEach((unit, j) => add(UNIT + j, numberOf(units[unit], `units ${unit}`) / 5));
      }
      if (type === 'player' || type === 'delegate') {
        const target = String(part.player);
        const seat = target === 'NEUTRAL' ? MAX_PLAYERS : colors.indexOf(target);
        if (seat >= 0) {
          row[at + TARGET + Math.min(seat, MAX_PLAYERS)] = 1;
        }
      }
    }
    names.slice(0, MAX_CHOICE_CARDS).forEach((name, j) => {
      cardIds.data[i * MAX_CHOICE_CARDS + j] = cards.id(name);
    });
    row[at + SCALARS + 1] = names.length / 10;
    row[at + SCALARS + 2] = response === undefined ? 1 : 0;
    row[at + SCALARS + 3] = walk(response).length / 10;
    const typeIndex = typeof leafType === 'string' ? INPUT_TYPES.indexOf(leafType) : -1;
    if (typeIndex >= 0) {
      row[at + TYPE + typeIndex] = 1;
    }
  });
  return {kind, cards: cardIds, space, numeric};
}

/* `tensor` with a leading batch axis of one. */
function batchOfOne(tensor: Tensor): Tensor {
  return {...tensor, dims: [1, ...tensor.dims]};
}

/** Encodes `decision` as the model's inputs for a batch of one decision. */
export function encodeDecision(cards: CardTable, decision: EncodableDecision): ModelInputs {
  const inputs: ModelInputs = {};
  for (const [key, tensor] of Object.entries(encodeState(cards, decision.observation))) {
    inputs[`state_${key}`] = batchOfOne(tensor);
  }
  const colors = decision.observation.players.map((p) => p.color);
  for (const [key, tensor] of Object.entries(encodeChoices(cards, decision.choices, colors, decision.spaces))) {
    inputs[`choice_${key}`] = batchOfOne(tensor);
  }
  inputs.prompt = {type: 'int32', data: Int32Array.of(promptId(decision.prompt)), dims: [1]};
  const mask = floats([1, decision.choices.length]);
  mask.data.fill(1);
  inputs.choice_mask = mask;
  return inputs;
}
