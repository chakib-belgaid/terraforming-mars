import {expect} from 'chai';
import {ApiTmbot} from '@/server/routes/ApiTmbot';
import {BotDriver} from '@/server/bots/BotDriver';
import {Consent} from '@/server/bots/Consent';
import {HumanRecorder} from '@/server/bots/HumanRecorder';
import {IModel, ServiceModel} from '@/server/bots/Model';
import {Game} from '@/server/Game';
import {Player} from '@/server/Player';
import {SeededRandom} from '@/common/utils/Random';
import {statusCode} from '@/common/http/statusCode';
import {MockRequest, MockResponse} from './HttpMocks';
import {RouteTestScaffolding} from './RouteTestScaffolding';

const firstChoice: IModel = {
  name: 'test-model',
  description: 'a model that picks the first choice',
  choose: () => Promise.resolve(0),
};

describe('ApiTmbot', () => {
  let req: MockRequest;
  let scaffolding: RouteTestScaffolding;
  let res: MockResponse;

  beforeEach(() => {
    req = new MockRequest();
    scaffolding = new RouteTestScaffolding(req);
    res = new MockResponse();
  });

  async function post(route: ApiTmbot, body: unknown): Promise<void> {
    const sent = scaffolding.post(route, res);
    const emit = Promise.resolve().then(() => {
      req.emitString(JSON.stringify(body));
      req.emitter.emit('end');
    });
    await Promise.all([emit, sent]);
  }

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

  it('lists game seats, inspects status without mutating, and assigns or releases with difficulty', async () => {
    const driver = new BotDriver(firstChoice);
    const route = new ApiTmbot(driver, new HumanRecorder(undefined, new Consent(false)));
    const alice = new Player('Alice', 'red', false, 0, 'p-alice-tmbot');
    const bot = new Player('areobot 1 (easy)', 'blue', false, 0, 'p-bot-tmbot');
    const game = Game.newInstance('g-tmbot-seats', [alice, bot], alice.id, 's-tmbot-seats', {}, new SeededRandom(0.5));
    await scaffolding.ctx.gameLoader.add(game);

    scaffolding.url = `/api/tmbot?gameId=${game.id}`;
    await scaffolding.get(route, res);
    expect(res.statusCode).eq(statusCode.ok);
    expect(JSON.parse(res.content)).deep.eq({
      game: 'g-tmbot-seats',
      name: game.name,
      phase: game.phase,
      spectatorId: 's-tmbot-seats',
      seats: [
        {
          game: 'g-tmbot-seats',
          phase: game.phase,
          id: 'p-alice-tmbot',
          player: 'Alice',
          color: 'red',
          bot: false,
          releasable: false,
        },
        {
          game: 'g-tmbot-seats',
          phase: game.phase,
          id: 'p-bot-tmbot',
          player: 'areobot 1 (easy)',
          color: 'blue',
          bot: true,
          difficulty: 'easy',
          releasable: false,
        },
      ],
    });

    res = new MockResponse();
    scaffolding.url = `/api/tmbot?id=${alice.id}&status=true`;
    await scaffolding.get(route, res);
    expect(res.statusCode).eq(statusCode.ok);
    expect(driver.isBot(alice)).is.false;

    res = new MockResponse();
    scaffolding.url = '/api/tmbot';
    await post(route, {id: alice.id, difficulty: 'easy'});
    expect(res.statusCode).eq(statusCode.ok);
    expect(JSON.parse(res.content)).to.include({
      id: 'p-alice-tmbot',
      bot: true,
      difficulty: 'easy',
      releasable: true,
    });

    res = new MockResponse();
    scaffolding.url = '/api/tmbot';
    await post(route, {id: alice.id, release: true});
    expect(res.statusCode).eq(statusCode.ok);
    expect(JSON.parse(res.content)).to.include({
      id: 'p-alice-tmbot',
      bot: false,
      releasable: false,
    });

    res = new MockResponse();
    scaffolding.url = `/api/tmbot?id=${alice.id}&difficulty=impossible`;
    await scaffolding.get(route, res);
    expect(res.statusCode).eq(statusCode.badRequest);
  });
});
