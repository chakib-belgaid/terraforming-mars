import {expect} from 'chai';
import {BotDriver} from '@/server/bots/BotDriver';
import {Game} from '@/server/Game';
import {IGame} from '@/server/IGame';
import {Player} from '@/server/Player';
import {SelectInitialCards} from '@/server/inputs/SelectInitialCards';
import {SeededRandom} from '@/common/utils/Random';

function newGame(): [IGame, Player, Player] {
  const human = new Player('human', 'red', false, 0, 'p-red-bot-test');
  const bot = new Player('tmbot', 'blue', false, 0, 'p-blue-bot-test');
  const game = Game.newInstance('g-bot-test', [human, bot], human, 's-bot-test', {}, new SeededRandom(0.25));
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

    expect(BotDriver.isBot(bot)).is.true;
    expect(BotDriver.isBot(human)).is.false;
  });

  it('does nothing without a model service', async () => {
    const [game, , bot] = newGame();
    const driver = new BotDriver(undefined, 0, unreachable);

    driver.wake(game);
    await new Promise((resolve) => setImmediate(resolve));

    expect(driver.enabled).is.false;
    expect(bot.getWaitingFor()).instanceOf(SelectInitialCards);
  });

  it('plays its seat with the model service and leaves the human alone', async () => {
    const [game, human, bot] = newGame();
    const asked: Array<unknown> = [];

    await new BotDriver('http://model', 0, fakeService(0, asked)).play(game);

    expect(bot.getWaitingFor()).is.undefined;
    expect(bot.pickedCorporationCard).is.not.undefined;
    expect(human.getWaitingFor()).instanceOf(SelectInitialCards);
    expect(asked).is.not.empty;
    const decision = (asked[0] as {decision: {color: string, observation: {hand: unknown}}}).decision;
    expect(decision.color).eq('blue');
    expect(decision.observation).to.have.property('hand');
  });

  it('falls back to the heuristic when the service is unreachable', async () => {
    const [game, , bot] = newGame();

    await new BotDriver('http://model', 0, unreachable).play(game);

    expect(bot.getWaitingFor()).is.undefined;
    expect(bot.pickedCorporationCard).is.not.undefined;
  });

  it('ignores answers outside the choices', async () => {
    const [game, , bot] = newGame();

    await new BotDriver('http://model', 0, fakeService(10_000, [])).play(game);

    expect(bot.pickedCorporationCard).is.not.undefined;
  });
});
