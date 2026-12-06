import {expect} from 'chai';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import {HumanRecorder} from '@/server/bots/HumanRecorder';
import {Consent} from '@/server/bots/Consent';
import {InputResponse} from '@/common/inputs/InputResponse';
import {Phase} from '@/common/Phase';
import {sameResponse} from '@/server/harness/Replay';
import {IGame} from '@/server/IGame';
import {SelectAmount} from '@/server/inputs/SelectAmount';
import {SelectSpace} from '@/server/inputs/SelectSpace';
import {testGame} from '../TestGame';
import {TestPlayer} from '../TestPlayer';

type Line = {
  type: string;
  decision?: {color: string, choices: Array<{response?: InputResponse}>, observation?: {hand?: unknown}};
  choice?: number;
  reason?: string;
  advice?: unknown;
  contributor?: string;
  result?: {gameId: string, players: Array<unknown>, winners: Array<string>};
};

function readLines(file: string): Array<Line> {
  return fs.readFileSync(file, 'utf8').split('\n').filter((line) => line !== '').map((line) => JSON.parse(line));
}

describe('HumanRecorder', () => {
  let game: IGame;
  let player: TestPlayer;
  let file: string;
  let recorder: HumanRecorder;
  let consent: Consent;
  const contributor = 'c0123456789abcdef0123';

  beforeEach(() => {
    [game, player] = testGame(2);
    file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'tmbot-record-')), 'decisions.jsonl');
    consent = new Consent(false);
    consent.update(player, contributor, true);
    recorder = new HumanRecorder(file, consent);
  });

  /* Records `player`'s `answer` to `input` the way the input route does. */
  async function answer(input: SelectSpace | SelectAmount, response: InputResponse): Promise<void> {
    player.setWaitingFor(input);
    const recording = await recorder.capture(player, response);
    player.process(response);
    recorder.commit(recording);
  }

  it('records an answer as the decision a bot would get, without advice', async () => {
    const spaces = game.board.getAvailableSpacesOnLand(player).slice(0, 3);
    const response: InputResponse = {type: 'space', spaceId: spaces[2].id};

    await answer(new SelectSpace('Place', spaces), response);
    await recorder.close();

    const [line] = readLines(file);
    expect(line.type).eq('decision');
    expect(line.decision?.color).eq(player.color);
    expect(line.decision?.observation?.hand).is.an('array');
    expect(line.contributor).eq(contributor);
    expect(line.advice).is.undefined;
    const chosen = line.decision?.choices[line.choice ?? -1]?.response;
    expect(chosen !== undefined && sameResponse(chosen, response)).is.true;
  });

  it('skips an answer no choices build, and says so', async () => {
    await answer(new SelectAmount('How many', undefined, 0, 20), {type: 'amount', amount: 3});
    await recorder.close();

    expect(readLines(file).map((line) => [line.type, line.reason])).deep.eq([['skip', 'unmatched']]);
  });

  it('writes an answer only once it is committed', async () => {
    const spaces = game.board.getAvailableSpacesOnLand(player).slice(0, 3);
    player.setWaitingFor(new SelectSpace('Place', spaces));

    await recorder.capture(player, {type: 'space', spaceId: spaces[0].id});
    await recorder.close();

    expect(fs.existsSync(file)).is.false;
  });

  it('writes the result once when the game ends', async () => {
    game.phase = Phase.END;

    recorder.maybeRecordResult(game);
    recorder.maybeRecordResult(game);
    await recorder.close();

    const lines = readLines(file);
    expect(lines.map((line) => line.type)).deep.eq(['result']);
    expect(lines[0].result?.gameId).eq(game.id);
    expect(lines[0].result?.players).has.length(2);
    expect(lines[0].result?.winners).is.not.empty;
  });

  it('records only players who share', async () => {
    const [, other] = testGame(2, {}, '-other');
    other.setWaitingFor(new SelectAmount('How many', undefined, 0, 2));
    expect(await recorder.capture(other, {type: 'amount', amount: 1}), 'no contributor id').is.undefined;

    consent.update(other, 'cfedcba9876543210fedc', undefined);
    expect(await recorder.capture(other, {type: 'amount', amount: 1}), 'default is off').is.undefined;

    consent.update(other, 'cfedcba9876543210fedc', true);
    expect(await recorder.capture(other, {type: 'amount', amount: 1})).is.not.undefined;

    consent.update(other, 'cfedcba9876543210fedc', false);
    expect(await recorder.capture(other, {type: 'amount', amount: 1}), 'withdrawn').is.undefined;
  });

  it('stays completely inactive when no record file is configured', async () => {
    const disabled = new HumanRecorder(undefined, consent);
    expect(disabled.enabled).is.false;
    expect(disabled.records(player)).is.false;

    const spaces = game.board.getAvailableSpacesOnLand(player).slice(0, 3);
    player.setWaitingFor(new SelectSpace('Place', spaces));
    expect(await disabled.capture(player, {type: 'space', spaceId: spaces[0].id})).is.undefined;
  });

  it('invalidates a game on undo and skips future decisions and result', async () => {
    const spaces = game.board.getAvailableSpacesOnLand(player).slice(0, 3);
    await answer(new SelectSpace('Place', spaces), {type: 'space', spaceId: spaces[0].id});

    recorder.recordUndo(game);
    expect(recorder.records(player)).is.false;
    await answer(new SelectSpace('Place', spaces), {type: 'space', spaceId: spaces[1].id});
    game.phase = Phase.END;
    recorder.maybeRecordResult(game);
    await recorder.close();

    const lines = readLines(file);
    expect(lines.map((line) => line.type)).deep.eq(['decision', 'undo']);
  });

  it('does not record games restored with undoCount > 0', async () => {
    game.undoCount = 1;
    expect(recorder.records(player)).is.false;

    const spaces = game.board.getAvailableSpacesOnLand(player).slice(0, 3);
    player.setWaitingFor(new SelectSpace('Place', spaces));
    expect(await recorder.capture(player, {type: 'space', spaceId: spaces[0].id})).is.undefined;
    game.phase = Phase.END;
    recorder.maybeRecordResult(game);
    await recorder.close();
    expect(fs.existsSync(file)).is.false;
  });

  it('records empty winners for a solo loss and the player color for a solo win', async () => {
    const [soloLoss, lossPlayer] = testGame(1, {}, '-solo-loss');
    consent.update(lossPlayer, contributor, true);
    soloLoss.phase = Phase.END;
    recorder.maybeRecordResult(soloLoss);

    const [soloTrLoss, trLossPlayer] = testGame(1, {soloTR: true}, '-solo-tr-loss');
    consent.update(trLossPlayer, contributor, true);
    trLossPlayer.setTerraformRating(62);
    soloTrLoss.phase = Phase.END;
    recorder.maybeRecordResult(soloTrLoss);

    const [soloTrWin, trWinPlayer] = testGame(1, {soloTR: true}, '-solo-tr-win');
    consent.update(trWinPlayer, contributor, true);
    trWinPlayer.setTerraformRating(63);
    soloTrWin.phase = Phase.END;
    recorder.maybeRecordResult(soloTrWin);

    await recorder.close();

    const lines = readLines(file);
    expect(lines.map((line) => [line.result?.gameId, line.result?.winners])).deep.eq([
      [soloLoss.id, []],
      [soloTrLoss.id, []],
      [soloTrWin.id, [trWinPlayer.color]],
    ]);
  });
});
