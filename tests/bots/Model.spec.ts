import {expect} from 'chai';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import {BotDriver} from '@/server/bots/BotDriver';
import {BotDecision, IModel, OnnxModel, ServiceModel, modelFromEnvironment, tierModelsFromEnvironment} from '@/server/bots/Model';
import {Game} from '@/server/Game';
import {Player} from '@/server/Player';
import {SelectInitialCards} from '@/server/inputs/SelectInitialCards';
import {SeededRandom} from '@/common/utils/Random';

const MODEL = path.join('ml', 'models', 'v2-ppo-val');
const V3_MODEL = path.join('ml', 'models', 'v3-ppo-pilot-i6');

/* A model that counts the answers and failures of `inner`. */
class Counting implements IModel {
  public answers = 0;
  public failures = 0;

  constructor(private readonly inner: IModel) {}

  public get description(): string {
    return this.inner.description;
  }

  public get name(): string {
    return this.inner.name;
  }

  public async choose(decision: BotDecision): Promise<number> {
    try {
      const choice = await this.inner.choose(decision);
      this.answers++;
      return choice;
    } catch (err) {
      this.failures++;
      throw err;
    }
  }
}

function newGame(id: string) {
  const human = new Player('human', 'red', false, 0, `p-red-${id}`);
  const bot = new Player('areobot', 'blue', false, 0, `p-blue-${id}`);
  const game = Game.newInstance(`g-${id}`, [human, bot], human.id, `s-${id}`, {}, new SeededRandom(0.25));
  return {game, human, bot};
}

describe('Model', () => {
  it('runs a model directory with model.onnx in process, or else uses the service', () => {
    expect(modelFromEnvironment({TMBOT_MODEL: MODEL, TMBOT_URL: 'http://model'})).instanceOf(OnnxModel);
    expect(modelFromEnvironment({TMBOT_MODEL: 'no/such/model', TMBOT_URL: 'http://model'})).instanceOf(ServiceModel);
    expect(modelFromEnvironment({TMBOT_URL: 'http://model'})).instanceOf(ServiceModel);
    expect(modelFromEnvironment({})).is.undefined;
  });

  it('loads optional tier models from TMBOT_MODEL_MEDIUM and TMBOT_MODEL_EASY', () => {
    const tiers = tierModelsFromEnvironment({TMBOT_MODEL_MEDIUM: MODEL, TMBOT_MODEL_EASY: 'no/such/model'});
    expect(tiers.medium).instanceOf(OnnxModel);
    expect(tiers.easy).is.undefined;
    expect(tierModelsFromEnvironment({})).deep.eq({});
  });

  it('names a model by its directory and model.onnx fingerprint', () => {
    expect(new OnnxModel(MODEL).name).matches(/^v2-ppo-val@[0-9a-f]{7}$/);
    const copied = fs.mkdtempSync(path.join(os.tmpdir(), 'tmbot-model-'));
    try {
      fs.writeFileSync(path.join(copied, 'name'), 'v9-test\n');
      fs.writeFileSync(path.join(copied, 'model.onnx'), 'not really a model');
      expect(new OnnxModel(copied).name).eq('v9-test@29a6a9f');
    } finally {
      fs.rmSync(copied, {recursive: true});
    }
    expect(new ServiceModel('http://model').name).eq('service http://model');
  });

  it('plays a bot seat with the exported model', async () => {
    const {game, human, bot} = newGame('onnx');
    const model = new Counting(new OnnxModel(MODEL));

    await new BotDriver(model).play(game);

    expect(model.failures).eq(0);
    expect(model.answers).is.greaterThan(0);
    expect(bot.getWaitingFor()).is.undefined;
    expect(bot.pickedCorporationCard).is.not.undefined;
    expect(human.getWaitingFor()).instanceOf(SelectInitialCards);
  });

  it('scores v4-encoded decisions cleanly with v2 and v3 ONNX models via trailing slicing', async () => {
    const dirs = [MODEL, V3_MODEL].filter((dir) => fs.existsSync(path.join(dir, 'model.onnx')));
    expect(dirs.length).is.greaterThan(0);
    for (const dir of dirs) {
      const {game, bot} = newGame(`compat-${path.basename(dir)}`);
      const model = new Counting(new OnnxModel(dir));
      await new BotDriver(model).play(game);
      expect(model.failures, dir).eq(0);
      expect(model.answers, dir).is.greaterThan(0);
      expect(bot.pickedCorporationCard, dir).is.not.undefined;
    }
  });

  it('falls back to the heuristic when the model cannot load', async () => {
    const {game, bot} = newGame('no-onnx');
    const model = new Counting(new OnnxModel('no/such/model'));

    await new BotDriver(model).play(game);

    expect(model.answers).eq(0);
    expect(model.failures).is.greaterThan(0);
    expect(bot.pickedCorporationCard).is.not.undefined;
  });
});
