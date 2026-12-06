import * as fs from 'fs';
import * as path from 'path';
import {IGame} from '@/server/IGame';
import {IPlayer} from '@/server/IPlayer';
import {PlayerInput} from '@/server/PlayerInput';
import {GameId} from '@/common/Types';
import {Phase} from '@/common/Phase';
import {InputResponse} from '@/common/inputs/InputResponse';
import {Choice, titleText} from '@/server/harness/Choices';
import {GameResult, playerResult, resetTableauCardState, winners} from '@/server/harness/GameRunner';
import {replay, sameResponse} from '@/server/harness/Replay';
import {Suggestion, botDecision} from './Model';
import {Consent} from './Consent';

/** The result line of a recorded game: the fields of a harness result that a live game has. */
export type RecordedResult = Pick<GameResult, 'gameId' | 'finished' | 'generation' | 'players' | 'winners'>;

/** What one answer adds to the record, written once the game accepts the answer. */
export type Recording = {
  game: IGame;
  /** JSON lines, without their newlines. */
  lines: ReadonlyArray<string>;
  /** Decision lines among `lines`. */
  decisions: number;
  /** True when the answer matched no sequence of choices. */
  skipped: boolean;
};

/** What a person was advised before answering, and why they answered as they did. */
export type Advice = {
  /** The bot's suggestion for the input answered, when the person was shown one. */
  suggestion?: Suggestion;
  /** The person's own explanation of their answer. */
  reason?: string;
};

/* The advice behind one recorded line. */
type AdviceRecord = {
  /** Index of the choice the bot picked in the same decision, when its suggestion asked it. */
  suggested?: number;
  /** True when the person sent the answer the bot suggested. */
  followed?: boolean;
  reason?: string;
};

/* The index the bot picked when its suggestion asked `prompt` with the same `choices`. */
function suggestedChoice(suggestion: Suggestion | undefined, prompt: string, choices: ReadonlyArray<Choice>): number | undefined {
  const step = suggestion?.steps.find((step) => step.prompt === prompt &&
    step.choices.length === choices.length && step.choices.every((label, i) => label === choices[i].label));
  return step?.choice;
}

/* Running totals for one game, logged when it ends. */
type Tally = {answers: number, decisions: number, skipped: number};

function errorText(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

/**
 * A log of the decisions people make, in the format of the harness's decision logs, for training the bot's model.
 *
 * Each answer a person sends becomes the decisions a bot seat would have been asked for the same
 * input (see `replay`), each with the index of the choice that leads to the person's answer.
 * Answers that no sequence of choices builds are written as `skip` lines instead, so gaps in
 * choice enumeration can be counted. A `result` line follows the last move of each game.
 *
 * Only players who share are recorded (see `Consent`), and each line carries their contributor
 * id. Lines are appended to `TMBOT_RECORD`, or db/human-decisions.jsonl when it is unset.
 * Recording never changes the game: its errors are logged, not thrown.
 */
export class HumanRecorder {
  public static readonly INSTANCE = new HumanRecorder(
    process.env.TMBOT_RECORD || path.join('db', 'human-decisions.jsonl'),
    Consent.INSTANCE);

  private stream: fs.WriteStream | undefined;
  private step = 0;
  private readonly tallies = new Map<GameId, Tally>();
  /** Games whose result has been written. */
  private readonly ended = new Set<GameId>();

  /**
   * @param file the file JSON lines are appended to
   * @param consent who shares, and under which contributor id
   */
  constructor(private readonly file: string, private readonly consent: Consent) {}

  /** True when `player`'s decisions are recorded: they share, and their browser gave its contributor id. */
  public records(player: IPlayer): boolean {
    return this.consent.shares(player) && this.consent.contributor(player) !== undefined;
  }

  /**
   * Captures the decisions behind `response`, `player`'s answer to the input they are waiting for.
   *
   * Call before the game processes the answer, then `commit` once it accepts it. With `advice`, each
   * line also says what the bot suggested and why the person answered as they did. Undefined when
   * there is nothing to record: the player does not share, or the input is an optional one bots never answer.
   */
  public async capture(player: IPlayer, response: InputResponse, advice?: Advice): Promise<Recording | undefined> {
    const input = player.getWaitingFor();
    if (!this.records(player) || input === undefined || input.optional) {
      return undefined;
    }
    const game = player.game;
    const contributor = this.consent.contributor(player);
    try {
      // Bots decide from the same state: see `BotDriver`.
      resetTableauCardState(player);
      const replayed = await replay(input, player, response);
      if (player.getWaitingFor() !== input) {
        return undefined;
      }
      const followed = advice?.suggestion === undefined ? undefined : sameResponse(advice.suggestion.response, response);
      const noted = (record: AdviceRecord) => advice?.suggestion === undefined && advice?.reason === undefined ?
        undefined :
        {...record, followed, reason: advice.reason};
      if (replayed === undefined) {
        return this.skip(player, input, response, 'unmatched', noted({}), contributor);
      }
      const lines = replayed.map(({prompt, choices, choice, pendingCards}) => JSON.stringify({
        type: 'decision',
        decision: botDecision(game, player, this.step++, prompt, choices, pendingCards),
        choice,
        advice: noted({suggested: suggestedChoice(advice?.suggestion, prompt, choices)}),
        contributor,
      }));
      return {game, lines, decisions: lines.length, skipped: false};
    } catch (err) {
      console.warn(`tmbot: cannot record a ${input.type} answer in ${game.id}: ${errorText(err)}`);
      return this.skip(player, input, response, `error: ${errorText(err)}`, undefined, contributor);
    } finally {
      resetTableauCardState(player);
    }
  }

  private skip(
    player: IPlayer, input: PlayerInput, response: InputResponse, reason: string,
    advice: AdviceRecord | undefined, contributor: string | undefined): Recording {
    const game = player.game;
    const line = JSON.stringify({
      type: 'skip',
      gameId: game.id,
      generation: game.generation,
      phase: game.phase,
      color: player.color,
      inputType: input.type,
      prompt: titleText(input.title),
      reason,
      response,
      advice,
      contributor,
    });
    return {game, lines: [line], decisions: 0, skipped: true};
  }

  /** Writes `recording`, and the game's result if the answer ended the game. */
  public commit(recording: Recording | undefined): void {
    if (recording === undefined) {
      return;
    }
    try {
      const gameId = recording.game.id;
      const tally = this.tallies.get(gameId) ?? {answers: 0, decisions: 0, skipped: 0};
      tally.answers++;
      tally.decisions += recording.decisions;
      tally.skipped += recording.skipped ? 1 : 0;
      this.tallies.set(gameId, tally);
      this.write(recording.lines);
    } catch (err) {
      console.warn(`tmbot: cannot record an answer: ${errorText(err)}`);
    }
    this.maybeRecordResult(recording.game);
  }

  /** Writes `game`'s result if it has ended, someone in it shares, and its result is not written yet. */
  public maybeRecordResult(game: IGame): void {
    if (game.phase !== Phase.END || this.ended.has(game.id) || !game.players.some((player) => this.records(player))) {
      return;
    }
    this.ended.add(game.id);
    try {
      const players = game.players.map(playerResult);
      const result: RecordedResult = {gameId: game.id, finished: true, generation: game.generation, players, winners: winners(players)};
      this.write([JSON.stringify({type: 'result', result})]);
      const tally = this.tallies.get(game.id);
      this.tallies.delete(game.id);
      if (tally !== undefined) {
        console.log(`tmbot: recorded ${tally.decisions} decisions from ${tally.answers} answers in ${game.id};` +
          ` ${tally.skipped} answers matched no choices`);
      }
    } catch (err) {
      console.warn(`tmbot: cannot record the result of ${game.id}: ${errorText(err)}`);
    }
  }

  private write(lines: ReadonlyArray<string>): void {
    if (lines.length === 0) {
      return;
    }
    if (this.stream === undefined) {
      const file = this.file;
      fs.mkdirSync(path.dirname(file), {recursive: true});
      const stream = fs.createWriteStream(file, {flags: 'a'});
      stream.on('error', (err) => {
        console.warn(`tmbot: cannot write ${file}: ${errorText(err)}`);
        if (this.stream === stream) {
          this.stream = undefined;
        }
      });
      this.stream = stream;
    }
    this.stream.write(lines.map((line) => line + '\n').join(''));
  }

  /** Finishes writing what was recorded. Later lines open the file again. */
  public close(): Promise<void> {
    const stream = this.stream;
    this.stream = undefined;
    return new Promise((resolve) => stream === undefined ? resolve() : stream.end(resolve));
  }
}
