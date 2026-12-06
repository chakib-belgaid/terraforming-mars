import {expect} from 'chai';
import {ApiTmbotAdvice} from '@/server/routes/ApiTmbotAdvice';
import {BotDriver} from '@/server/bots/BotDriver';
import {IModel} from '@/server/bots/Model';
import {Game} from '@/server/Game';
import {Player} from '@/server/Player';
import {SeededRandom} from '@/common/utils/Random';
import {statusCode} from '@/common/http/statusCode';
import {AdviceResponseModel} from '@/common/models/AdviceModel';
import {MockResponse} from './HttpMocks';
import {RouteTestScaffolding} from './RouteTestScaffolding';

const firstChoice: IModel = {
  description: 'a model that picks the first choice',
  choose: () => Promise.resolve(0),
};

describe('ApiTmbotAdvice', () => {
  let scaffolding: RouteTestScaffolding;
  let res: MockResponse;

  beforeEach(() => {
    scaffolding = new RouteTestScaffolding();
    res = new MockResponse();
  });

  async function seat(trainAi: boolean): Promise<Player> {
    const human = new Player('human', 'red', false, 0, 'p-red-advice');
    const bot = new Player('tmbot', 'blue', false, 0, 'p-blue-advice');
    const game = Game.newInstance('g-advice', [human, bot], human.id, 's-advice', {trainAi}, new SeededRandom(0.5));
    await scaffolding.ctx.gameLoader.add(game);
    scaffolding.url = `/api/tmbot/advice?id=${human.id}`;
    return human;
  }

  it('is not found outside a Train AI game', async () => {
    await seat(false);
    await scaffolding.get(new ApiTmbotAdvice(new BotDriver(firstChoice)), res);
    expect(res.statusCode).eq(statusCode.notFound);
  });

  it('suggests how a person should answer in a Train AI game', async () => {
    const human = await seat(true);

    await scaffolding.get(new ApiTmbotAdvice(new BotDriver(firstChoice)), res);

    expect(res.statusCode).eq(statusCode.ok);
    const {advice} = JSON.parse(res.content) as AdviceResponseModel;
    expect(advice?.requestId).eq(human.requestId);
    expect(advice?.labels[0]).eq(`cards ${human.dealtCorporationCards[0].name}`);
    expect(advice?.response.type).eq('initialCards');
  });

  it('is not found in a multi-human Train AI game', async () => {
    const alice = new Player('alice', 'red', false, 0, 'p-red-multi');
    const bob = new Player('bob', 'green', false, 0, 'p-green-multi');
    const bot = new Player('tmbot', 'blue', false, 0, 'p-blue-multi');
    const game = Game.newInstance('g-advice-multi', [alice, bob, bot], alice.id, 's-advice-multi', {trainAi: true}, new SeededRandom(0.5));
    await scaffolding.ctx.gameLoader.add(game);
    scaffolding.url = `/api/tmbot/advice?id=${alice.id}`;

    await scaffolding.get(new ApiTmbotAdvice(new BotDriver(firstChoice)), res);

    expect(res.statusCode).eq(statusCode.notFound);
  });
});
