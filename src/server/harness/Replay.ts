import {PlayerInput} from '@/server/PlayerInput';
import {IPlayer} from '@/server/IPlayer';
import {InputResponse} from '@/common/inputs/InputResponse';
import {AndOptions} from '@/server/inputs/AndOptions';
import {OrOptions} from '@/server/inputs/OrOptions';
import {SelectInitialCards} from '@/server/inputs/SelectInitialCards';
import {Ask, Choice, ChoiceLimits, DEFAULT_LIMITS, decide} from './Choices';

/** One decision a policy is asked on the way to a given answer, and the pick that leads there. */
export type ReplayedDecision = {
  prompt: string;
  choices: ReadonlyArray<Choice>;
  /** Index of the choice that leads to the answer. */
  choice: number;
  /** Cards already picked earlier in the same input, when any. */
  pendingCards?: ReadonlyArray<string>;
};

/* Thrown when no offered choice leads to the answer being replayed. */
class NoMatch extends Error {}

/* `value` with zero, false and undefined fields dropped, fields in name order and card lists sorted. */
function canonical(value: unknown, key?: string): unknown {
  if (Array.isArray(value)) {
    const items = value.map((item) => canonical(item));
    return key === 'cards' ? items.map(String).sort() : items;
  }
  if (typeof value === 'object' && value !== null) {
    return Object.fromEntries(Object.entries(value)
      .filter(([, field]) => field !== undefined && field !== 0 && field !== false)
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([name, field]) => [name, canonical(field, name)]));
  }
  return value;
}

/**
 * True when `a` and `b` answer an input the same way.
 *
 * Fields set to zero count as absent, so a payment listing every resource equals one listing only those spent,
 * and selected cards match in any order.
 */
export function sameResponse(a: InputResponse, b: InputResponse): boolean {
  return JSON.stringify(canonical(a)) === JSON.stringify(canonical(b));
}

/* Maps `input`, and each part of it that `response` answers, to the part of `response` that answers it. */
function mapParts(input: PlayerInput, response: InputResponse, parts: Map<PlayerInput, InputResponse>): void {
  parts.set(input, response);
  if (input instanceof OrOptions && response.type === 'or') {
    const option = input.options[response.index];
    if (option !== undefined) {
      mapParts(option, response.response, parts);
    }
  }
  if ((input instanceof AndOptions && response.type === 'and') ||
    (input instanceof SelectInitialCards && response.type === 'initialCards')) {
    input.options.forEach((option, i) => {
      const answer = response.responses[i];
      if (answer !== undefined) {
        mapParts(option, answer, parts);
      }
    });
  }
}

/*
 * How many times `choice` must be picked to build `answer`, for choices that each add one unit:
 * one more of an amount (distributing resources) or of a resource. Undefined for other choices.
 */
function unitsWanted(choice: Choice, answer: InputResponse): number | undefined {
  const response = choice.response;
  if (response?.type === 'amount' && answer.type === 'and') {
    const part = answer.responses[response.amount];
    return part?.type === 'amount' ? part.amount : undefined;
  }
  if (response?.type === 'resource' && answer.type === 'resources') {
    return answer.units[response.resource];
  }
  return undefined;
}

/*
 * The index of the choice in `choices` that leads to `answer`, the human's answer to `part`, or undefined.
 *
 * `picked` counts, per input, the units picked so far for inputs answered one unit at a time.
 */
function choiceToward(
  choices: ReadonlyArray<Choice>,
  part: PlayerInput,
  answer: InputResponse,
  parts: ReadonlyMap<PlayerInput, InputResponse>,
  picked: Map<PlayerInput, Array<number>>): number | undefined {
  const exact = choices.findIndex((choice) => choice.response !== undefined && sameResponse(choice.response, answer));
  if (exact >= 0) {
    return exact;
  }
  // A choice that leads to follow-up decisions about a part the human answered.
  const deeper = choices.findIndex((choice) => choice.resolve !== undefined && choice.input !== undefined &&
    choice.input !== part && parts.has(choice.input));
  if (deeper >= 0) {
    return deeper;
  }
  // Cards picked one at a time: the next card the human chose, then "done".
  if (answer.type === 'card' && choices.every((choice) => choice.response?.type === 'card' && choice.response.cards.length <= 1)) {
    const offered = (name: string) => choices.findIndex((choice) => choice.response?.type === 'card' && choice.response.cards[0] === name);
    const next = answer.cards.find((name) => offered(name) >= 0);
    return next === undefined ?
      choices.findIndex((choice) => choice.response?.type === 'card' && choice.response.cards.length === 0) :
      offered(next);
  }
  // Units added one at a time: the first choice with units still to add.
  const wanted = choices.map((choice) => unitsWanted(choice, answer));
  if (wanted.every((count) => count !== undefined)) {
    const counts = picked.get(part) ?? choices.map(() => 0);
    picked.set(part, counts);
    const index = wanted.findIndex((count, i) => counts[i] < count);
    if (index >= 0) {
      counts[index]++;
      return index;
    }
  }
  return undefined;
}

/**
 * Finds the decisions a policy answering `input` makes to send `response`, in the order `decide` asks them.
 *
 * Inputs too large to offer at once are asked one part at a time; the parts follow the order of
 * `response`. Undefined when no sequence of choices builds `response`, for instance an amount
 * `expand` does not offer or a payment it does not build. An empty list means every choice was forced.
 */
export async function replay(
  input: PlayerInput,
  player: IPlayer,
  response: InputResponse,
  limits: ChoiceLimits = DEFAULT_LIMITS): Promise<ReadonlyArray<ReplayedDecision> | undefined> {
  const parts = new Map<PlayerInput, InputResponse>();
  mapParts(input, response, parts);
  const picked = new Map<PlayerInput, Array<number>>();
  const decisions: Array<ReplayedDecision> = [];
  const ask: Ask = (prompt, choices, part, pendingCards) => {
    const answer = parts.get(part);
    const choice = answer === undefined ? undefined : choiceToward(choices, part, answer, parts, picked);
    if (choice === undefined || choice < 0) {
      return Promise.reject(new NoMatch(`no choice for "${prompt}" leads to the answer`));
    }
    decisions.push({prompt, choices, choice, ...(pendingCards === undefined || pendingCards.length === 0 ? {} : {pendingCards})});
    return Promise.resolve(choice);
  };
  try {
    const built = await decide(input, player, ask, limits);
    return sameResponse(built, response) ? decisions : undefined;
  } catch (err) {
    if (err instanceof NoMatch) {
      return undefined;
    }
    throw err;
  }
}
