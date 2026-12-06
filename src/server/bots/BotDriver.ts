import * as fs from 'fs';
import * as path from 'path';
import {IGame} from '@/server/IGame';
import {IPlayer} from '@/server/IPlayer';
import {PlayerInput} from '@/server/PlayerInput';
import {Phase} from '@/common/Phase';
import {PlayerId} from '@/common/Types';
import {BotDifficulty, botDifficulty, isBotName} from '@/common/bots/botNames';
import {Choice, decide} from '@/server/harness/Choices';
import {resetTableauCardState} from '@/server/harness/GameRunner';
import {HeuristicPolicy} from '@/server/harness/HeuristicPolicy';
import {DecisionContext} from '@/server/harness/Policy';
import {Consent} from './Consent';
import {HumanRecorder} from './HumanRecorder';
import {LookaheadConfig, chooseWithLookahead, lookaheadFromEnvironment} from './Lookahead';
import {BotDecision, IModel, ModelRegistry, Suggestion, SuggestionStep, botDecision, modelFromEnvironment, tierModelsFromEnvironment} from './Model';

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
 * Plays bot seats with a trained model: seats whose player name starts with "tmbot", and seats
 * handed to the bot with `assign` (the `api/tmbot` route).
 *
 * Active only when the environment names a model (see `modelFromEnvironment`): `TMBOT_MODEL`, a
 * model directory with `model.onnx` run in this process, or `TMBOT_URL`, a model service (see
 * ml/tmbot/serve.py). When the model cannot answer, the built-in heuristic decides instead, so a
 * bot seat never blocks the game. Routes call `wake` with the live game after anything that may
 * hand a bot a decision. Assigned seats are kept in `TMBOT_SEATS_FILE`
 * (default db/tmbot-seats.json), so they survive restarts.
 *
 * In Train AI games, the bot also suggests answers to people's inputs (see `suggest`). For people
 * who share their moves (see `Consent`), it works out its answer in the background, unseen, so
 * their recorded decisions say what it would have picked.
 */
export class BotDriver {
  public static readonly INSTANCE = new BotDriver(
    modelFromEnvironment(),
    Number(process.env.TMBOT_DELAY_MS ?? 0),
    process.env.TMBOT_SEATS_FILE ?? path.join('db', 'tmbot-seats.json'),
    Consent.INSTANCE,
    lookaheadFromEnvironment(),
    tierModelsFromEnvironment());

  private readonly running = new Set<string>();
  private readonly again = new Set<string>();
  private readonly fallback = new HeuristicPolicy();
  private step = 0;
  private lastModelError = 0;
  /** Player ids of seats handed to the bot. */
  private readonly seats: Set<PlayerId>;
  /** The last suggestion made to each player. */
  private readonly suggestions = new Map<PlayerId, Suggestion>();
  /** Requests, as "player id:request id", the bot is working out an unseen suggestion for. */
  private readonly shadowing = new Set<string>();

  constructor(
    private readonly model: IModel | undefined,
    private readonly delayMs: number = 0,
    private readonly seatsFile: string | undefined = undefined,
    private readonly consent: Consent = new Consent(false),
    private readonly lookahead: LookaheadConfig | undefined = undefined,
    private readonly tierModels: ModelRegistry = {},
  ) {
    this.seats = new Set(this.readSeats());
  }

  private readSeats(): Array<PlayerId> {
    if (this.seatsFile === undefined || !fs.existsSync(this.seatsFile)) {
      return [];
    }
    try {
      const ids: unknown = JSON.parse(fs.readFileSync(this.seatsFile, 'utf8'));
      return Array.isArray(ids) ? ids.filter((id): id is PlayerId => typeof id === 'string' && id.startsWith('p')) : [];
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
      fs.writeFileSync(this.seatsFile, JSON.stringify([...this.seats], undefined, 1));
    } catch (err) {
      console.warn(`tmbot: cannot write ${this.seatsFile}`, err);
    }
  }

  /** Hands `player`'s seat to the bot, which starts playing it at once. */
  public assign(player: IPlayer): void {
    this.seats.add(player.id);
    this.writeSeats();
    this.wake(player.game);
  }

  /** Gives `player`'s seat back to a person. Seats named "tmbot..." stay with the bot. */
  public release(player: IPlayer): void {
    this.seats.delete(player.id);
    this.writeSeats();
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

  /**
   * True when the bot suggests answers to the person playing `game`: a single-human Train AI
   * game, with a model. Multi-human tables are excluded so advisor mode cannot assist against
   * other human players.
   */
  public advises(game: IGame): boolean {
    if (!this.enabled || game.gameOptions.trainAi !== true) {
      return false;
    }
    const humans = game.players.filter((player) => !this.isBot(player)).length;
    return humans <= 1;
  }

  /** True when the bot works out, unseen, what it would answer for `player`: a person who shares their moves. */
  public shadows(player: IPlayer): boolean {
    return this.enabled && !this.isBot(player) && this.consent.shares(player);
  }

  /**
   * Suggests an answer to the input `player` is waiting for, as the bot would answer it.
   *
   * Leaves the game as it is. Undefined when the bot neither advises in this game nor shadows the
   * player, the player has nothing to answer or the input is optional, or the player's request
   * changed while the bot was thinking.
   */
  public async suggest(player: IPlayer): Promise<Suggestion | undefined> {
    const input = player.getWaitingFor();
    const requestId = player.requestId;
    if (!(this.advises(player.game) || this.shadows(player)) || input === undefined || input.optional || requestId === undefined) {
      return undefined;
    }
    const known = this.suggestionFor(player);
    if (known !== undefined) {
      return known;
    }
    const steps: Array<SuggestionStep> = [];
    resetTableauCardState(player);
    const response = await decide(input, player, async (prompt, choices, part, pendingCards) => {
      const choice = await this.ask(player.game, player, prompt, choices, part, pendingCards, true);
      steps.push({prompt, choices: choices.map((c) => c.label), choice});
      return choice;
    });
    resetTableauCardState(player);
    if (player.requestId !== requestId) {
      return undefined;
    }
    const suggestion: Suggestion = {requestId, response, steps};
    this.suggestions.set(player.id, suggestion);
    return suggestion;
  }

  /** The suggestion made for the request `player` is answering now, if any. */
  public suggestionFor(player: IPlayer): Suggestion | undefined {
    const suggestion = this.suggestions.get(player.id);
    return suggestion?.requestId === player.requestId ? suggestion : undefined;
  }

  /** True when `player`'s seat belongs to the bot. */
  public isBot(player: IPlayer): boolean {
    return isBotName(player.name) || this.seats.has(player.id);
  }

  /**
   * Starts working out, unseen, the answer for each shadowed person in `game` who has one to give.
   *
   * Returns at once. Exposed for tests, which may await the returned promise.
   */
  public shadow(game: IGame): Promise<unknown> {
    const work = game.players.flatMap((player) => {
      const key = `${player.id}:${player.requestId}`;
      if (!this.shadows(player) || requiredInput(player) === undefined ||
        this.suggestionFor(player) !== undefined || this.shadowing.has(key)) {
        return [];
      }
      this.shadowing.add(key);
      return [this.suggest(player)
        .catch((err) => console.warn(`tmbot: cannot shadow a move in ${game.id}: ${err instanceof Error ? err.message : err}`))
        .finally(() => this.shadowing.delete(key))];
    });
    return Promise.all(work);
  }

  /** Starts playing every bot seat in `game` that has a decision to make, and returns at once. */
  public wake(game: IGame): void {
    if (!this.enabled) {
      return;
    }
    if (!game.players.some((p) => this.isBot(p))) {
      void this.shadow(game);
      return;
    }
    if (this.running.has(game.id)) {
      this.again.add(game.id);
      return;
    }
    this.running.add(game.id);
    this.play(game)
      .catch((err) => console.error(`tmbot: stopped playing ${game.id}`, err))
      .finally(() => {
        this.running.delete(game.id);
        void this.shadow(game);
      });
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
    usePrimaryModel: boolean = false,
  ): Promise<number> {
    const decision = botDecision(game, player, this.step++, prompt, choices, pendingCards);
    const context: DecisionContext = {game, player, input, choices};
    const difficulty = usePrimaryModel ? 'hard' : botDifficulty(player.name);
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
