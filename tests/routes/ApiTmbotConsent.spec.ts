import {expect} from 'chai';
import {ApiTmbotConsent} from '@/server/routes/ApiTmbotConsent';
import {BotDriver} from '@/server/bots/BotDriver';
import {Consent} from '@/server/bots/Consent';
import {HumanRecorder} from '@/server/bots/HumanRecorder';
import {IModel} from '@/server/bots/Model';
import {Game} from '@/server/Game';
import {Player} from '@/server/Player';
import {SeededRandom} from '@/common/utils/Random';
import {statusCode} from '@/common/http/statusCode';
import {ConsentModel} from '@/common/models/ConsentModel';
import {MockRequest, MockResponse} from './HttpMocks';
import {RouteTestScaffolding} from './RouteTestScaffolding';

const firstChoice: IModel = {
  name: 'test-model',
  description: 'a model that picks the first choice',
  choose: () => Promise.resolve(0),
};

describe('ApiTmbotConsent', () => {
  let scaffolding: RouteTestScaffolding;
  let req: MockRequest;
  let res: MockResponse;
  let consent: Consent;
  let route: ApiTmbotConsent;
  let human: Player;
  let bot: Player;

  beforeEach(async () => {
    req = new MockRequest();
    res = new MockResponse();
    scaffolding = new RouteTestScaffolding(req);
    consent = new Consent(false);
    route = new ApiTmbotConsent(new BotDriver(firstChoice), consent, new HumanRecorder('db/human-decisions.jsonl', consent));
    human = new Player('human', 'red', false, 0, 'p-red-consent');
    bot = new Player('areobot 1', 'blue', false, 0, 'p-blue-consent');
    await scaffolding.ctx.gameLoader.add(Game.newInstance('g-consent', [human, bot], human.id, 's-consent', {trainAi: true}, new SeededRandom(0.5)));
    scaffolding.url = `/api/tmbot/consent?id=${human.id}`;
  });

  async function post(body: unknown): Promise<void> {
    const sent = scaffolding.post(route, res);
    const emit = Promise.resolve().then(() => {
      req.emitString(JSON.stringify(body));
      req.emitter.emit('end');
    });
    await Promise.all([emit, sent]);
  }

  it('says the opt-in default applies until the player decides, even in Train AI games', async () => {
    await scaffolding.get(route, res);
    expect(JSON.parse(res.content)).deep.eq({enabled: true, share: false, decided: false, defaultShare: false});
  });

  it('disables consent on bot seats', async () => {
    scaffolding.url = `/api/tmbot/consent?id=${bot.id}`;
    await scaffolding.get(route, res);
    expect((JSON.parse(res.content) as ConsentModel).enabled).is.false;
  });

  it('records the choice a player makes', async () => {
    await post({contributor: 'c0123456789abcdef0123', share: true});

    expect(res.statusCode).eq(statusCode.ok);
    expect((JSON.parse(res.content) as ConsentModel).share).is.true;
    expect(consent.contributor(human)).eq('c0123456789abcdef0123');
  });

  it('refuses a malformed contributor id', async () => {
    await post({contributor: 'not an id', share: true});
    expect(res.statusCode).eq(statusCode.badRequest);
  });

  it('reports disabled on GET and 404 on POST when move recording is off', async () => {
    const disabledRoute = new ApiTmbotConsent(new BotDriver(firstChoice), consent, new HumanRecorder(undefined, consent));
    await scaffolding.get(disabledRoute, res);
    expect(JSON.parse(res.content)).deep.eq({enabled: false, share: false, decided: false, defaultShare: false});

    res = new MockResponse();
    const sent = scaffolding.post(disabledRoute, res);
    const emit = Promise.resolve().then(() => {
      req.emitString(JSON.stringify({contributor: 'c0123456789abcdef0123', share: true}));
      req.emitter.emit('end');
    });
    await Promise.all([emit, sent]);
    expect(res.statusCode).eq(statusCode.notFound);
  });

  it('returns 500 when consent persistence fails so the client can retry withdrawal', async () => {
    const failingConsent = new Consent(false);
    failingConsent.update = () => {
      throw new Error('ENOSPC: disk full');
    };
    const failingRoute = new ApiTmbotConsent(new BotDriver(firstChoice), failingConsent, new HumanRecorder('db/human-decisions.jsonl', failingConsent));

    const sent = scaffolding.post(failingRoute, res);
    const emit = Promise.resolve().then(() => {
      req.emitString(JSON.stringify({contributor: 'c0123456789abcdef0123', share: false}));
      req.emitter.emit('end');
    });
    await Promise.all([emit, sent]);

    expect(res.statusCode).eq(statusCode.internalServerError);
  });
});
