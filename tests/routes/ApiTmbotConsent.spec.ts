import {expect} from 'chai';
import {ApiTmbotConsent} from '@/server/routes/ApiTmbotConsent';
import {BotDriver} from '@/server/bots/BotDriver';
import {Consent} from '@/server/bots/Consent';
import {IModel} from '@/server/bots/Model';
import {Game} from '@/server/Game';
import {Player} from '@/server/Player';
import {SeededRandom} from '@/common/utils/Random';
import {statusCode} from '@/common/http/statusCode';
import {ConsentModel} from '@/common/models/ConsentModel';
import {MockRequest, MockResponse} from './HttpMocks';
import {RouteTestScaffolding} from './RouteTestScaffolding';

const firstChoice: IModel = {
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

  beforeEach(async () => {
    req = new MockRequest();
    res = new MockResponse();
    scaffolding = new RouteTestScaffolding(req);
    consent = new Consent(false);
    route = new ApiTmbotConsent(new BotDriver(firstChoice), consent);
    human = new Player('human', 'red', false, 0, 'p-red-consent');
    const bot = new Player('tmbot', 'blue', false, 0, 'p-blue-consent');
    await scaffolding.ctx.gameLoader.add(Game.newInstance('g-consent', [human, bot], human.id, 's-consent', {}, new SeededRandom(0.5)));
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

  it('says the default applies until the player decides', async () => {
    await scaffolding.get(route, res);
    expect(JSON.parse(res.content)).deep.eq({enabled: true, share: false, decided: false, defaultShare: false});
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
});
