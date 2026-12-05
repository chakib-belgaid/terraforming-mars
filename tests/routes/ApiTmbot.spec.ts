import {expect} from 'chai';
import {ApiTmbot} from '@/server/routes/ApiTmbot';
import {BotDriver} from '@/server/bots/BotDriver';
import {ServiceModel} from '@/server/bots/Model';
import {statusCode} from '@/common/http/statusCode';
import {MockResponse} from './HttpMocks';
import {RouteTestScaffolding} from './RouteTestScaffolding';

describe('ApiTmbot', () => {
  let scaffolding: RouteTestScaffolding;
  let res: MockResponse;

  beforeEach(() => {
    scaffolding = new RouteTestScaffolding();
    res = new MockResponse();
  });

  it('says the bot is on without a player id', async () => {
    scaffolding.url = '/api/tmbot';
    await scaffolding.get(new ApiTmbot(new BotDriver(new ServiceModel('http://model'))), res);
    expect(res.statusCode).eq(statusCode.ok);
    expect(JSON.parse(res.content)).deep.eq({enabled: true, model: 'service http://model'});
  });

  it('says the bot is off without a model', async () => {
    scaffolding.url = '/api/tmbot';
    await scaffolding.get(new ApiTmbot(new BotDriver(undefined)), res);
    expect(res.statusCode).eq(statusCode.ok);
    expect(JSON.parse(res.content)).deep.eq({enabled: false});
  });

  it('refuses a seat while the bot is off', async () => {
    scaffolding.url = '/api/tmbot?id=p-some-player-id';
    await scaffolding.get(new ApiTmbot(new BotDriver(undefined)), res);
    expect(res.statusCode).eq(statusCode.badRequest);
  });
});
