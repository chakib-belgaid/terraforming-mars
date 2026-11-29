import * as fs from 'fs';
import * as path from 'path';
import {IGame} from '@/server/IGame';
import {IPlayer} from '@/server/IPlayer';
import {PlayerInput} from '@/server/PlayerInput';
import {Phase} from '@/common/Phase';
import {PlayerId} from '@/common/Types';
import {Choice, decide} from '@/server/harness/Choices';
import {resetTableauCardState} from '@/server/harness/GameRunner';
import {HeuristicPolicy} from '@/server/harness/HeuristicPolicy';
import {describeSpaces, observe} from '@/server/harness/Observation';
import {Decision, DecisionContext} from '@/server/harness/Policy';

/** The most moves one wake plays, as a guard against a bot that never stops. */
const MAX_MOVES_PER_WAKE = 2000;
/** Rejected responses tolerated for one input before the bot gives up until the next wake. */
const MAX_REJECTIONS = 3;
const SERVICE_TIMEOUT_MS = 10_000;
/** How long to wait before telling the log again that the model service is unreachable. */
const ERROR_LOG_INTERVAL_MS = 60_000;

type Fetch = typeof fetch;

/* The input `player` must answer before the game goes on, if any. */
function requiredInput(player: IPlayer): PlayerInput | undefined {
  const input = player.getWaitingFor();
  return input?.optional ? undefined : input;
}

/**
 * Plays bot seats with a trained model: seats whose player name starts with "tmbot", and seats
 * handed to the bot with `assign` (the `api/tmbot` route).
 *
 * Active only when the `TMBOT_URL` environment variable names a model service (see
 * ml/tmbot/serve.py). When the service cannot answer, the built-in heuristic decides instead,
 * so a bot seat never blocks the game. Routes call `wake` with the live game after anything
 * that may hand a bot a decision. Assigned seats are kept in `TMBOT_SEATS_FILE`
 * (default db/tmbot-seats.json), so they survive restarts.
 */
export class BotDriver {
  public static readonly INSTANCE = new BotDriver(
    process.env.TMBOT_URL,
    Number(process.env.TMBOT_DELAY_MS ?? 0),
    fetch,
    process.env.TMBOT_SEATS_FILE ?? path.join('db', 'tmbot-seats.json'));

  private readonly running = new Set<string>();
  private readonly again = new Set<string>();
  private readonly fallback = new HeuristicPolicy();
  private step = 0;
  private lastServiceError = 0;
  /** Player ids of seats handed to the bot. */
  private readonly seats: Set<PlayerId>;

  constructor(
    private readonly url: string | undefined,
    private readonly delayMs: number = 0,
    private readonly fetchFn: Fetch = fetch,
    private readonly seatsFile: string | undefined = undefined,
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
    return this.url !== undefined && this.url !== '';
  }

  /** True when `player`'s seat belongs to the bot. */
  public isBot(player: IPlayer): boolean {
    return /^tmbot/i.test(player.name) || this.seats.has(player.id);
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
      const response = await decide(input, player, (prompt, choices, part) => this.ask(game, player, prompt, choices, part),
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

  private async ask(game: IGame, player: IPlayer, prompt: string, choices: ReadonlyArray<Choice>, input: PlayerInput): Promise<number> {
    const decision: Decision = {
      gameId: game.id,
      step: this.step++,
      generation: game.generation,
      phase: game.phase,
      color: player.color,
      prompt,
      choices: choices.map((choice) => ({label: choice.label, response: choice.response})),
      observation: observe(game, player),
      spaces: describeSpaces(game, player, choices.map((choice) => choice.response)),
    };
    const context: DecisionContext = {game, player, input, choices};
    const choice = await this.askService(decision);
    return choice ?? this.fallback.choose(decision, context);
  }

  /* The model service's pick, or undefined when it cannot give a valid one. */
  private async askService(decision: Decision): Promise<number | undefined> {
    try {
      const response = await this.fetchFn(`${this.url}/decide`, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({decision}),
        signal: AbortSignal.timeout(SERVICE_TIMEOUT_MS),
      });
      const body: unknown = await response.json();
      const choice = (typeof body === 'object' && body !== null) ? (body as {choice?: unknown}).choice : undefined;
      if (response.ok && typeof choice === 'number' && Number.isInteger(choice) && choice >= 0 && choice < decision.choices.length) {
        return choice;
      }
      throw new Error(`unusable answer ${JSON.stringify(body)}`);
    } catch (err) {
      const now = Date.now();
      if (now - this.lastServiceError > ERROR_LOG_INTERVAL_MS) {
        this.lastServiceError = now;
        console.warn(`tmbot: model service at ${this.url} failed (${err instanceof Error ? err.message : err}); using the heuristic`);
      }
      return undefined;
    }
  }
}
