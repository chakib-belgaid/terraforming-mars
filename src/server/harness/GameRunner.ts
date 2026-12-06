import {Game} from '@/server/Game';
import {IGame} from '@/server/IGame';
import {IPlayer} from '@/server/IPlayer';
import {Player} from '@/server/Player';
import {GameOptions} from '@/server/game/GameOptions';
import {Server} from '@/server/models/ServerModel';
import {isICorporationCard} from '@/server/cards/corporation/ICorporationCard';
import {isIProjectCard} from '@/server/cards/IProjectCard';
import {Color, PLAYER_COLORS} from '@/common/Color';
import {Phase} from '@/common/Phase';
import {toName} from '@/common/utils/utils';
import {ChoiceLimits, DEFAULT_LIMITS, decide} from './Choices';
import {Decision, IPolicy, seededRandom} from './Policy';
import {describeSpaces, observe} from './Observation';

/** Settings for one harness game. */
export type HarnessGameConfig = {
  /** Seeds the game's shuffles and board. The same seed and policies replay the same game. */
  seed: number;
  /** Options passed to the engine. Defaults to the engine defaults: base game and Corporate Era. */
  gameOptions?: Partial<GameOptions>;
  limits?: ChoiceLimits;
  /** Games still running after this many decisions are abandoned. */
  maxDecisions?: number;
  /** Games still running after this many generations are abandoned, e.g. when every player stalls. */
  maxGenerations?: number;
  /**
   * Times one input may be answered with a rejected response before the game is abandoned.
   *
   * A rejected complete response is not offered again for the same input.
   */
  maxRejections?: number;
  /**
   * What each decision carries about the game: nothing (the default), the compact `Observation` (`true`),
   * or the web client's full view (`'full'`).
   */
  observe?: boolean | 'full';
};

/** A player's standing when the game stopped. */
export type PlayerResult = {
  color: Color;
  corporations: Array<string>;
  victoryPoints: number;
  terraformRating: number;
  megacredits: number;
};

/** A response the engine refused. Each one points at a gap in choice enumeration. */
export type Rejection = {
  step: number;
  color: Color;
  inputType: string;
  response: string;
  error: string;
};

/** The outcome of one harness game. */
export type GameResult = {
  gameId: string;
  seed: number;
  /** True when the game reached its end; false when it was abandoned. */
  finished: boolean;
  abandonReason?: string;
  generation: number;
  /** Decisions asked of policies. */
  decisions: number;
  /** Inputs answered without asking because only one choice was legal. */
  forcedChoices: number;
  rejections: Array<Rejection>;
  players: Array<PlayerResult>;
  /** Colors with the most victory points, ties broken by M€. Empty for abandoned games or solo losses. */
  winners: Array<Color>;
};

/** Receives each decision and the index the policy picked. */
export type DecisionListener = (decision: Decision, choice: number) => void;

/** Describes where `player` stands now. */
export function playerResult(player: IPlayer): PlayerResult {
  return {
    color: player.color,
    corporations: player.playedCards.filter(isICorporationCard).map(toName),
    victoryPoints: player.getVictoryPoints().total,
    terraformRating: player.terraformRating,
    megacredits: player.megaCredits,
  };
}

/** Colors with the most victory points, ties broken by M€. */
export function winners(players: ReadonlyArray<PlayerResult>): Array<Color> {
  const best = Math.max(...players.map((p) => p.victoryPoints));
  const leaders = players.filter((p) => p.victoryPoints === best);
  const richest = Math.max(...leaders.map((p) => p.megacredits));
  return leaders.filter((p) => p.megacredits === richest).map((p) => p.color);
}

/** Winning colors of a finished game: solo win check in solo mode, otherwise top VP (ties broken by M€). */
export function gameWinners(game: IGame, players: ReadonlyArray<PlayerResult>): Array<Color> {
  if (game.isSoloMode()) {
    return game.isSoloModeWin() ? players.map((p) => p.color) : [];
  }
  return winners(players);
}

/** Clears per-request card state, as the web route does before processing a player's response. */
export function resetTableauCardState(player: IPlayer): void {
  for (const card of player.tableau) {
    card.clearWarnings();
    if (isIProjectCard(card)) {
      card.additionalProjectCosts = undefined;
    }
  }
}

/**
 * Creates a seeded in-memory game with `seats` players.
 *
 * Outside tests, call `installHarnessEnvironment` first.
 */
export function createGame(config: HarnessGameConfig, seats: number): IGame {
  if (seats < 1 || seats > PLAYER_COLORS.length) {
    throw new Error(`Cannot seat ${seats} players`);
  }
  const players = PLAYER_COLORS.slice(0, seats).map((color) =>
    new Player(color, color, false, 0, `p-${color}-${config.seed}`));
  return Game.newInstance(
    `g-harness-${config.seed}`,
    players,
    players[0].id,
    `s-harness-${config.seed}`,
    config.gameOptions ?? {},
    seededRandom(config.seed));
}

/**
 * Plays one game to its end, seating one player per entry of `policies`.
 *
 * Never throws for problems inside the game: those abandon it, and the result says why.
 * Outside tests, call `installHarnessEnvironment` first.
 */
export async function runGame(
  config: HarnessGameConfig,
  policies: ReadonlyArray<IPolicy>,
  onDecision?: DecisionListener): Promise<GameResult> {
  const game = createGame(config, policies.length);
  const limits = config.limits ?? DEFAULT_LIMITS;
  const maxDecisions = config.maxDecisions ?? 20000;
  const maxGenerations = config.maxGenerations ?? 50;
  const maxRejections = config.maxRejections ?? 5;
  const result: GameResult = {
    gameId: game.id,
    seed: config.seed,
    finished: false,
    generation: 0,
    decisions: 0,
    forcedChoices: 0,
    rejections: [],
    players: [],
    winners: [],
  };

  try {
    let rejected = new Set<string>();
    while (game.phase !== Phase.END) {
      // Optional inputs (the draft repick) are skipped: answering one only re-offers it.
      const seat = game.players.findIndex((p) => p.getWaitingFor() !== undefined && p.getWaitingFor()?.optional !== true);
      const player = game.players[seat];
      const input = player?.getWaitingFor();
      if (player === undefined || input === undefined) {
        result.abandonReason = `No player has anything to do in phase ${game.phase}`;
        break;
      }
      if (result.decisions >= maxDecisions) {
        result.abandonReason = `Exceeded ${maxDecisions} decisions`;
        break;
      }
      if (game.generation > maxGenerations) {
        result.abandonReason = `Exceeded ${maxGenerations} generations`;
        break;
      }
      resetTableauCardState(player);
      let asked = false;
      const response = await decide(input, player, async (prompt, choices, part, pendingCards) => {
        asked = true;
        const decision: Decision = {
          gameId: game.id,
          step: result.decisions++,
          generation: game.generation,
          phase: game.phase,
          color: player.color,
          prompt,
          choices: choices.map((choice) => ({
            label: choice.label,
            response: choice.response,
            ...(choice.meta === undefined ? {} : {meta: choice.meta}),
          })),
          observation: config.observe === 'full' ? Server.getPlayerModel(player) : config.observe ? observe(game, player) : undefined,
          spaces: config.observe === true ? describeSpaces(game, player, choices.map((choice) => choice.response)) : undefined,
          ...(pendingCards === undefined || pendingCards.length === 0 ? {} : {pendingCards}),
        };
        const choice = await policies[seat].choose(decision, {game, player, input: part, choices});
        onDecision?.(decision, choice);
        return choice;
      }, limits, rejected);
      if (!asked) {
        result.forcedChoices++;
      }
      try {
        player.process(response);
        rejected = new Set();
      } catch (err) {
        result.rejections.push({
          step: result.decisions,
          color: player.color,
          inputType: input.type,
          response: JSON.stringify(response),
          error: err instanceof Error ? err.message : String(err),
        });
        rejected.add(JSON.stringify(response));
        if (rejected.size >= maxRejections) {
          result.abandonReason = `Engine rejected ${rejected.size} responses in a row: ${result.rejections[result.rejections.length - 1].error}`;
          break;
        }
      }
    }
    result.finished = game.phase === Phase.END;
  } catch (err) {
    result.abandonReason = err instanceof Error ? `${err.message}\n${err.stack}` : String(err);
  }

  result.generation = game.generation;
  result.players = game.players.map(playerResult);
  result.winners = result.finished ? gameWinners(game, result.players) : [];
  return result;
}
