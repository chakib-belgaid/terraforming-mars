import {Color} from '@/common/Color';
import {InputResponse} from '@/common/inputs/InputResponse';
import {SeededRandom} from '@/common/utils/Random';
import {IGame} from '@/server/IGame';
import {IPlayer} from '@/server/IPlayer';
import {PlayerInput} from '@/server/PlayerInput';
import {Choice} from './Choices';

/**
 * Creates a generator for integer `seed`, distinct for each seed.
 *
 * `SeededRandom` itself expects a seed in [0, 1): integer seeds would all start from the same state.
 */
export function seededRandom(seed: number): SeededRandom {
  const state = Math.imul(seed | 0, 0x9E3779B1) >>> 0;
  return new SeededRandom(state / 4294967296);
}

/** One choice as a policy sees it. */
export type ChoiceView = {
  label: string;
  /** The engine response this choice sends, or undefined when picking it leads to follow-up decisions. */
  response: InputResponse | undefined;
};

/** A point where one player must pick one of several legal choices. */
export type Decision = {
  gameId: string;
  /** Count of decisions asked so far in this game, starting at 0. */
  step: number;
  generation: number;
  phase: string;
  color: Color;
  /** The title of the input being answered. */
  prompt: string;
  choices: ReadonlyArray<ChoiceView>;
  /** The game as this player sees it: an `Observation`, or the web client's full view. Only set when observation is on. */
  observation?: unknown;
  /** Facts about each space the choices name, keyed by space id. Only set with the compact observation. */
  spaces?: Record<string, unknown>;
};

/** Engine objects behind a decision, for policies that run in the same process. */
export type DecisionContext = {
  game: IGame;
  player: IPlayer;
  /** The input `choices` answer, or the part of it being decided now. */
  input: PlayerInput;
  /** The same choices as `Decision.choices`, with the engine-side detail. */
  choices: ReadonlyArray<Choice>;
};

/** A decision maker for one seat. */
export interface IPolicy {
  /** Picks the index of one of `decision.choices`. */
  choose(decision: Decision, context: DecisionContext): number | Promise<number>;
}

/** Policy that picks uniformly at random, reproducibly for a given seed. */
export class RandomPolicy implements IPolicy {
  private readonly rng: SeededRandom;

  constructor(seed: number) {
    this.rng = seededRandom(seed);
  }

  public choose(decision: Decision): number {
    return this.rng.nextInt(decision.choices.length);
  }
}

/** Policy that always picks the first choice. */
export class FirstChoicePolicy implements IPolicy {
  public choose(): number {
    return 0;
  }
}
