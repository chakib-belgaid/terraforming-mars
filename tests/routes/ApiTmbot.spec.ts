import {expect} from 'chai';
import {ApiTmbot} from '@/server/routes/ApiTmbot';
import {BotDriver} from '@/server/bots/BotDriver';
import {Consent} from '@/server/bots/Consent';
import {HumanRecorder} from '@/server/bots/HumanRecorder';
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

  it('says the bot is on without a player id, with available difficulties', async () => {
    scaffolding.url = '/api/tmbot';
    const disabled = new HumanRecorder(undefined, new Consent(false));
    await scaffolding.get(new ApiTmbot(new BotDriver(new ServiceModel('http://model')), disabled), res);
    expect(res.statusCode).eq(statusCode.ok);
    expect(JSON.parse(res.content)).deep.eq({
      enabled: true,
      model: 'service http://model',
      difficulties: ['easy', 'hard'],
    });
  });

  it('advertises recording when a record file is configured', async () => {
    scaffolding.url = '/api/tmbot';
    const enabled = new HumanRecorder('db/human-decisions.jsonl', new Consent(false));
    await scaffolding.get(new ApiTmbot(new BotDriver(new ServiceModel('http://model')), enabled), res);
    expect(res.statusCode).eq(statusCode.ok);
    expect(JSON.parse(res.content)).deep.eq({
      enabled: true,
      model: 'service http://model',
      difficulties: ['easy', 'hard'],
      recording: true,
    });
  });

  it('includes medium difficulty when a medium tier model is configured', async () => {
    scaffolding.url = '/api/tmbot';
    const driver = new BotDriver(
      new ServiceModel('http://hard'),
      0,
      undefined,
      undefined,
      {medium: new ServiceModel('http://medium')},
    );
    const disabled = new HumanRecorder(undefined, new Consent(false));
    await scaffolding.get(new ApiTmbot(driver, disabled), res);
    expect(res.statusCode).eq(statusCode.ok);
    expect(JSON.parse(res.content)).deep.eq({
      enabled: true,
      model: 'service http://hard',
      difficulties: ['easy', 'medium', 'hard'],
    });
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
