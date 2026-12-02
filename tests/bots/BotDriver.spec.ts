import {expect} from 'chai';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import {BotDriver} from '@/server/bots/BotDriver';
import {BotDecision, IModel, ServiceModel} from '@/server/bots/Model';
import {observe} from '@/server/harness/Observation';
import {Color} from '@/common/Color';
import {Game} from '@/server/Game';
import {IGame} from '@/server/IGame';
import {Player} from '@/server/Player';
import {SelectInitialCards} from '@/server/inputs/SelectInitialCards';
import {SeededRandom} from '@/common/utils/Random';
import {GameOptions} from '@/server/game/GameOptions';
import {Consent} from '@/server/bots/Consent';

function newGame(options: Partial<GameOptions> = {}): [IGame, Player, Player] {
  const human = new Player('human', 'red', false, 0, 'p-red-bot-test');
  const bot = new Player('tmbot', 'blue', false, 0, 'p-blue-bot-test');
  const game = Game.newInstance('g-bot-test', [human, bot], human, 's-bot-test', options, new SeededRandom(0.25));
  return [game, human, bot];
}

/* A fetch that answers every decision with `choice` and records what it was asked. */
function fakeService(choice: number, asked: Array<unknown>): typeof fetch {
  return (async (_url: unknown, init?: {body?: unknown}) => {
    asked.push(JSON.parse(String(init?.body)));
    return new Response(JSON.stringify({choice}), {status: 200});
  }) as typeof fetch;
}

const unreachable = (async () => {
  throw new Error('connection refused');
}) as typeof fetch;

describe('BotDriver', () => {
  it('recognizes bot seats by name', () => {
    const [, human, bot] = newGame();
    const driver = new BotDriver(new ServiceModel('http://model', unreachable), 0);

    expect(driver.isBot(bot)).is.true;
    expect(driver.isBot(human)).is.false;
  });

  it('plays a seat assigned to it, and remembers the assignment', async () => {
    const human = new Player('alice', 'red', false, 0, 'p-red-assign');
    const other = new Player('bob', 'green', false, 0, 'p-green-assign');
    const game = Game.newInstance('g-assign', [human, other], human, 's-assign', {}, new SeededRandom(0.5));
    const file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'tmbot-')), 'seats.json');
    const driver = new BotDriver(new ServiceModel('http://model', unreachable), 0, file);

    driver.assign(other);
    await driver.play(game);

    expect(other.getWaitingFor()).is.undefined;
    expect(human.getWaitingFor()).instanceOf(SelectInitialCards);
    expect(new BotDriver(new ServiceModel('http://model', unreachable), 0, file).isBot(other)).is.true;

    driver.release(other);
    expect(new BotDriver(new ServiceModel('http://model', unreachable), 0, file).isBot(other)).is.false;
  });

  it('does nothing without a model service', async () => {
    const [game, , bot] = newGame();
    const driver = new BotDriver(undefined);

    driver.wake(game);
    await new Promise((resolve) => setImmediate(resolve));

    expect(driver.enabled).is.false;
    expect(bot.getWaitingFor()).instanceOf(SelectInitialCards);
  });

  it('plays its seat with the model service and leaves the human alone', async () => {
    const [game, human, bot] = newGame();
    const asked: Array<unknown> = [];

    await new BotDriver(new ServiceModel('http://model', fakeService(0, asked)), 0).play(game);

    expect(bot.getWaitingFor()).is.undefined;
    expect(bot.pickedCorporationCard).is.not.undefined;
    expect(human.getWaitingFor()).instanceOf(SelectInitialCards);
    expect(asked).is.not.empty;
    const decision = (asked[0] as {decision: {color: string, observation: {hand: unknown}}}).decision;
    expect(decision.color).eq('blue');
    expect(decision.observation).to.have.property('hand');
  });

  it('plays each bot seat from that seat alone', async () => {
    const human = new Player('human', 'red', false, 0, 'p-red-two-bots');
    const first = new Player('tmbot 1', 'blue', false, 0, 'p-blue-two-bots');
    const second = new Player('tmbot 2', 'green', false, 0, 'p-green-two-bots');
    const game = Game.newInstance('g-two-bots', [human, first, second], human, 's-two-bots', {}, new SeededRandom(0.5));
    const offered = new Map<Color, Array<string>>();
    const model: IModel = {
      description: 'a model that checks what each seat is shown',
      async choose(decision: BotDecision): Promise<number> {
        const seat = game.players.find((player) => player.color === decision.color);
        expect(seat).is.not.undefined;
        if (seat !== undefined) {
          expect(decision.observation).deep.eq(observe(game, seat));
        }
        if (decision.prompt === 'Select corporation') {
          offered.set(decision.color, decision.choices.map((choice) => choice.label));
        }
        return 0;
      },
    };

    await new BotDriver(model, 0).play(game);

    expect(first.getWaitingFor()).is.undefined;
    expect(second.getWaitingFor()).is.undefined;
    expect(human.getWaitingFor()).instanceOf(SelectInitialCards);
    for (const bot of [first, second]) {
      expect(offered.get(bot.color)).deep.eq(bot.dealtCorporationCards.map((card) => `cards ${card.name}`));
    }
  });

  it('falls back to the heuristic when the service is unreachable', async () => {
    const [game, , bot] = newGame();

    await new BotDriver(new ServiceModel('http://model', unreachable), 0).play(game);

    expect(bot.getWaitingFor()).is.undefined;
    expect(bot.pickedCorporationCard).is.not.undefined;
  });

  it('drafts once and leaves the optional repick alone while others draft', async () => {
    const human = new Player('human', 'red', false, 0, 'p-red-draft');
    const bot = new Player('tmbot', 'blue', false, 0, 'p-blue-draft');
    const game = Game.newInstance('g-draft', [human, bot], human, 's-draft', {initialDraftVariant: true}, new SeededRandom(0.75));
    const asked: Array<unknown> = [];

    await new BotDriver(new ServiceModel('http://model', fakeService(0, asked)), 0).play(game);

    expect(asked).has.length(1);
    expect(bot.getWaitingFor()?.optional).is.true;
    expect(human.needsToDraft).is.true;
  });

  it('suggests an answer to a person in a Train AI game, without changing the game', async () => {
    const [, human] = newGame({trainAi: true});
    const driver = new BotDriver(new ServiceModel('http://model', fakeService(0, [])), 0);
    const input = human.getWaitingFor();

    const suggestion = await driver.suggest(human);

    expect(human.getWaitingFor()).eq(input);
    expect(suggestion?.requestId).eq(human.requestId);
    expect(suggestion?.steps[0].prompt).eq('Select corporation');
    expect(driver.suggestionFor(human)).eq(suggestion);
    human.process(suggestion!.response);
    expect(human.pickedCorporationCard?.name).eq(human.dealtCorporationCards[0].name);
    expect(driver.suggestionFor(human)).is.undefined;
  });

  it('suggests nothing outside Train AI games', async () => {
    const [game, human] = newGame();
    const driver = new BotDriver(new ServiceModel('http://model', fakeService(0, [])), 0);

    expect(driver.advises(game)).is.false;
    expect(await driver.suggest(human)).is.undefined;
  });

  it('works out, unseen, what it would answer for a person who shares', async () => {
    const [game, human] = newGame();
    const consent = new Consent(false);
    const driver = new BotDriver(new ServiceModel('http://model', fakeService(0, [])), 0, undefined, consent);
    await driver.shadow(game);
    expect(driver.suggestionFor(human), 'not sharing').is.undefined;

    consent.update(human, 'c0123456789abcdef0123', true);
    await driver.shadow(game);

    expect(driver.suggestionFor(human)?.requestId).eq(human.requestId);
    expect(human.getWaitingFor()).instanceOf(SelectInitialCards);
  });

  it('ignores answers outside the choices', async () => {
    const [game, , bot] = newGame();

    await new BotDriver(new ServiceModel('http://model', fakeService(10_000, [])), 0).play(game);

    expect(bot.pickedCorporationCard).is.not.undefined;
  });
});
