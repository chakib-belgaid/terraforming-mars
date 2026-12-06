import * as fs from 'fs';
import * as path from 'path';
import {IGame} from '@/server/IGame';
import {IPlayer} from '@/server/IPlayer';
import {PlayerInput} from '@/server/PlayerInput';
import {Phase} from '@/common/Phase';
import {PlayerId, isPlayerId} from '@/common/Types';
import {BotDifficulty, botDifficulty, isBotDifficulty, isBotName} from '@/common/bots/botNames';
import {isObject} from '@/common/utils/utils';
import {Choice, decide} from '@/server/harness/Choices';
import {resetTableauCardState} from '@/server/harness/GameRunner';
import {HeuristicPolicy} from '@/server/harness/HeuristicPolicy';
import {DecisionContext} from '@/server/harness/Policy';
import {HumanRecorder} from './HumanRecorder';
import {LookaheadConfig, chooseWithLookahead, lookaheadFromEnvironment} from './Lookahead';
import {BotDecision, IModel, ModelRegistry, botDecision, modelFromEnvironment, tierModelsFromEnvironment} from './Model';

/** The most moves one wake plays, as a guard against a bot that never stops. */
const MAX_MOVES_PER_WAKE = 2000;
/** Rejected responses tolerated for one input before the bot gives up until the next wake. */
const MAX_REJECTIONS = 3;
/** How long to wait before telling the log again that the model cannot answer. */
const ERROR_LOG_INTERVAL_MS = 60_000;

/* The input `player` must answer before the game goes on, if any. */
function requiredInput(player: IPlayer): PlayerInput | undefined {
  const input = player.getWaitingFor();
  return input?.optional ? undefined : input;
}

/**
 * Plays bot seats with a trained model: seats whose player name starts with "areobot", and seats
 * handed to the bot with `assign` (the `api/tmbot` route).
 *
 * Active only when the environment names a model (see `modelFromEnvironment`): `TMBOT_MODEL`, a
 * model directory with `model.onnx` run in this process, or `TMBOT_URL`, a model service (see
 * ml/tmbot/serve.py). When the model cannot answer, the built-in heuristic decides instead, so a
 * bot seat never blocks the game. Routes call `wake` with the live game after anything that may
 * hand a bot a decision. Assigned seats are kept in `TMBOT_SEATS_FILE`
 * (default db/tmbot-seats.json), so they survive restarts.
 */
export class BotDriver {
  public static readonly INSTANCE = new BotDriver(
    modelFromEnvironment(),
    Number(process.env.TMBOT_DELAY_MS ?? 0),
    process.env.TMBOT_SEATS_FILE ?? path.join('db', 'tmbot-seats.json'),
    lookaheadFromEnvironment(),
    tierModelsFromEnvironment());

  private readonly running = new Set<string>();
  private readonly again = new Set<string>();
  private readonly fallback = new HeuristicPolicy();
  private step = 0;
  private lastModelError = 0;
  /** Handed-over player seats mapped to an explicit difficulty override, or undefined when using name-derived difficulty. */
  private readonly seats: Map<PlayerId, BotDifficulty | undefined>;

  constructor(
    private readonly model: IModel | undefined,
    private readonly delayMs: number = 0,
    private readonly seatsFile: string | undefined = undefined,
    private readonly lookahead: LookaheadConfig | undefined = undefined,
    private readonly tierModels: ModelRegistry = {},
  ) {
    this.seats = new Map(this.readSeats());
  }

  private readSeats(): Array<[PlayerId, BotDifficulty | undefined]> {
    if (this.seatsFile === undefined || !fs.existsSync(this.seatsFile)) {
      return [];
    }
    try {
      const parsed: unknown = JSON.parse(fs.readFileSync(this.seatsFile, 'utf8'));
      if (Array.isArray(parsed)) {
        return parsed
          .filter(isPlayerId)
          .map((id): [PlayerId, undefined] => [id, undefined]);
      }
      if (isObject(parsed)) {
        const entries: Array<[PlayerId, BotDifficulty | undefined]> = [];
        for (const [id, tier] of Object.entries(parsed)) {
          if (isPlayerId(id) && tier !== false) {
            entries.push([id, isBotDifficulty(tier) ? tier : undefined]);
          }
        }
        return entries;
      }
      return [];
    } catch (err) {
      console.warn(`tmbot: cannot read ${this.seatsFile}`, err);
      return [];
    }
  }

  private writeSeats(): void {
    if (this.seatsFile === undefined) {
      return;
    }
    try {
      fs.mkdirSync(path.dirname(this.seatsFile), {recursive: true});
      const serialized: Record<string, BotDifficulty | true> = {};
      for (const [id, tier] of this.seats) {
        serialized[id] = tier ?? true;
      }
      const tmp = `${this.seatsFile}.tmp`;
      fs.writeFileSync(tmp, JSON.stringify(serialized, undefined, 1));
      fs.renameSync(tmp, this.seatsFile);
    } catch (err) {
      console.warn(`tmbot: cannot write ${this.seatsFile}`, err);
    }
  }

  /** Hands `player`'s seat to the bot (with optional `difficulty` override) and starts playing it at once. */
  public assign(player: IPlayer, difficulty?: BotDifficulty): void {
    const tier = difficulty ?? this.seats.get(player.id);
    this.seats.set(player.id, tier);
    this.writeSeats();
    this.wake(player.game);
  }

  /** Gives `player`'s seat back to a person. Seats named "areobot..." stay with the bot. */
  public release(player: IPlayer): void {
    this.seats.delete(player.id);
    this.writeSeats();
  }

  /** True when `release` returns `player`'s seat to human control. */
  public canRelease(player: IPlayer): boolean {
    return !isBotName(player.name) && this.seats.has(player.id);
  }

  /** Active difficulty tier for `player`, or undefined when `player` is not a bot seat. */
  public difficultyOf(player: IPlayer): BotDifficulty | undefined {
    if (!this.isBot(player)) {
      return undefined;
    }
    return this.seats.get(player.id) ?? botDifficulty(player.name);
  }

  /** True when bot seats are played. */
  public get enabled(): boolean {
    return this.model !== undefined;
  }

  /** Which model plays bot seats, or undefined when none does. */
  public get modelName(): string | undefined {
    return this.model?.name;
  }

  /** Difficulty tiers available on this server, weakest to strongest. */
  public get difficulties(): ReadonlyArray<BotDifficulty> {
    if (!this.enabled) {
      return [];
    }
    const tiers: Array<BotDifficulty> = ['easy'];
    if (this.tierModels.medium !== undefined) {
      tiers.push('medium');
    }
    tiers.push('hard');
    return tiers;
  }

  /** True when `player`'s seat belongs to the bot. */
  public isBot(player: IPlayer): boolean {
    return isBotName(player.name) || this.seats.has(player.id);
  }

  /** Starts playing every bot seat in `game` that has a decision to make, and returns at once. */
  public wake(game: IGame): void {
    if (!this.enabled || !game.players.some((p) => this.isBot(p))) {
      return;
    }
    if (this.running.has(game.id)) {
      this.again.add(game.id);
      return;
    }
    this.running.add(game.id);
    this.play(game)
      .catch((err) => console.error(`tmbot: stopped playing ${game.id}`, err))
      .finally(() => this.running.delete(game.id));
  }

  /** Plays bot seats in `game` until none has a decision to make. Exposed for tests. */
  public async play(game: IGame): Promise<void> {
    for (let moves = 0; moves < MAX_MOVES_PER_WAKE; moves++) {
      this.again.delete(game.id);
      if (game.phase === Phase.END) {
        // A bot's move may end the game, after the last move a person made.
        HumanRecorder.INSTANCE.maybeRecordResult(game);
        return;
      }
      // Optional inputs, such as the draft repick offered while others draft, are not turns:
      // answering one re-offers it, so the bot would never stop.
      const player = game.players.find((p) => this.isBot(p) && requiredInput(p) !== undefined);
      const input = player === undefined ? undefined : requiredInput(player);
      if (player === undefined || input === undefined) {
        if (this.again.has(game.id)) {
          continue;
        }
        return;
      }
      if (!await this.move(game, player, input)) {
        return;
      }
      if (this.delayMs > 0) {
        await new Promise((resolve) => setTimeout(resolve, this.delayMs));
      }
    }
  }

  /* Answers `input` for `player`; false when the bot should stop for now. */
  private async move(game: IGame, player: IPlayer, input: PlayerInput): Promise<boolean> {
    const rejected = new Set<string>();
    while (rejected.size < MAX_REJECTIONS) {
      resetTableauCardState(player);
      const response = await decide(input, player, (prompt, choices, part, pendingCards) =>
        this.ask(game, player, prompt, choices, part, pendingCards),
      undefined, rejected);
      if (player.getWaitingFor() !== input) {
        // The game moved on while the bot was thinking (an undo, for instance).
        return true;
      }
      try {
        player.process(response);
        return true;
      } catch (err) {
        rejected.add(JSON.stringify(response));
        console.warn(`tmbot: ${game.id} rejected a ${input.type} response: ${err instanceof Error ? err.message : err}`);
      }
    }
    return false;
  }

  private async ask(
    game: IGame,
    player: IPlayer,
    prompt: string,
    choices: ReadonlyArray<Choice>,
    input: PlayerInput,
    pendingCards?: ReadonlyArray<string>,
  ): Promise<number> {
    const decision = botDecision(game, player, this.step++, prompt, choices, pendingCards);
    const context: DecisionContext = {game, player, input, choices};
    const difficulty = this.difficultyOf(player) ?? botDifficulty(player.name);
    if (difficulty === 'easy' && this.tierModels.easy === undefined) {
      return this.fallback.choose(decision, context);
    }
    const model = this.modelFor(difficulty);
    const choice = await this.askModel(decision, context, model);
    return choice ?? this.fallback.choose(decision, context);
  }

  private modelFor(difficulty: BotDifficulty): IModel | undefined {
    if (difficulty === 'easy') {
      return this.tierModels.easy;
    }
    if (difficulty === 'medium') {
      return this.tierModels.medium ?? this.model;
    }
    return this.model;
  }

  /* The model's pick, or undefined when it cannot give a valid one. */
  private async askModel(
    decision: BotDecision,
    context: DecisionContext,
    model: IModel | undefined = this.model,
  ): Promise<number | undefined> {
    if (model === undefined) {
      return undefined;
    }
    try {
      const choice = this.lookahead !== undefined ?
        await chooseWithLookahead(model, decision, context, this.lookahead) :
        await model.choose(decision);
      if (Number.isInteger(choice) && choice >= 0 && choice < decision.choices.length) {
        return choice;
      }
      throw new Error(`choice ${choice} is not one of the ${decision.choices.length} offered`);
    } catch (err) {
      const now = Date.now();
      if (now - this.lastModelError > ERROR_LOG_INTERVAL_MS) {
        this.lastModelError = now;
        console.warn(`tmbot: ${model.description} failed (${err instanceof Error ? err.message : err}); using the heuristic`);
      }
      return undefined;
    }
  }
}
