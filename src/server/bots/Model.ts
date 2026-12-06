import * as crypto from 'crypto';
import * as fs from 'fs';
import * as path from 'path';
import type * as Ort from 'onnxruntime-web';
import {IGame} from '@/server/IGame';
import {IPlayer} from '@/server/IPlayer';
import {BotDifficulty} from '@/common/bots/botNames';
import {InputResponse} from '@/common/inputs/InputResponse';
import {Choice} from '@/server/harness/Choices';
import {describeSpaces, observe} from '@/server/harness/Observation';
import {Decision} from '@/server/harness/Policy';
import {CardTable} from './CardTable';
import {EncodableDecision, encodeDecision} from './Encoder';

const SERVICE_TIMEOUT_MS = 10_000;

/** A decision as the bot's models see it: the harness decision, with its observation and space facts typed. */
export type BotDecision = Decision & EncodableDecision;

/** Raw policy logits and value head outputs from one model forward pass. */
export type ModelScore = {
  logits: Float32Array;
  value: Float32Array;
};

/** One decision the bot made while answering an input. */
export type SuggestionStep = {
  prompt: string;
  /** Labels of the choices offered. */
  choices: ReadonlyArray<string>;
  /** Index of the choice the bot picked. */
  choice: number;
};

/** The bot's answer to the input a person is waiting for, offered as advice. */
export type Suggestion = {
  /** The player's request this answers. Stale once the player's request id changes. */
  requestId: string;
  response: InputResponse;
  /** Each decision the bot made on the way to `response`, in order. */
  steps: ReadonlyArray<SuggestionStep>;
};

/**
 * Builds the decision `player` faces when picking one of `choices` for `prompt`, as `player` sees `game` now.
 *
 * `pendingCards` are the cards already picked earlier in the same input, such as a draft's first pick.
 */
export function botDecision(
  game: IGame,
  player: IPlayer,
  step: number,
  prompt: string,
  choices: ReadonlyArray<Choice>,
  pendingCards?: ReadonlyArray<string>,
): BotDecision {
  return {
    gameId: game.id,
    step,
    generation: game.generation,
    phase: game.phase,
    color: player.color,
    prompt,
    choices: choices.map((choice) => ({
      label: choice.label,
      response: choice.response,
      ...(choice.meta === undefined ? {} : {meta: choice.meta}),
    })),
    observation: observe(game, player),
    spaces: describeSpaces(game, player, choices.map((choice) => choice.response)),
    ...(pendingCards === undefined || pendingCards.length === 0 ? {} : {pendingCards}),
  };
}

/** A trained model that picks one of a decision's choices. */
export interface IModel {
  /** Where the model runs, for log messages. */
  readonly description: string;
  /** Which model this is, for the interface's debug tag. */
  readonly name: string;
  /** Picks the index of one of `decision.choices`; rejects when the model cannot answer. */
  choose(decision: BotDecision): Promise<number>;
  /** Optional raw logits and value head outputs, used by 1-ply value-head lookahead. */
  score?(decision: BotDecision): Promise<ModelScore>;
}

function sigmoid(x: number): number {
  const clamped = Math.max(-30, Math.min(30, x));
  return 1 / (1 + Math.exp(-clamped));
}

/**
 * Scalar expected outcome in (0, 1) matching `tmbot.dataset.composite_reward`:
 * 70% win probability + 20% normalized rank + 10% smooth VP margin (falls back to win probability for 2-output models).
 */
export function compositeValue(value: Float32Array): number {
  const win = sigmoid(value[0] ?? 0);
  if (value.length < 3) {
    return win;
  }
  const margin = (value[1] ?? 0) * 20;
  const rank = sigmoid(value[2] ?? 0);
  return 0.7 * win + 0.2 * rank + 0.1 * sigmoid(margin / 10);
}

/** A model served over HTTP by ml/tmbot/serve.py. */
export class ServiceModel implements IModel {
  constructor(private readonly url: string, private readonly fetchFn: typeof fetch = fetch) {}

  public get description(): string {
    return `model service at ${this.url}`;
  }

  public get name(): string {
    return `service ${this.url}`;
  }

  public async choose(decision: BotDecision): Promise<number> {
    const response = await this.fetchFn(`${this.url}/decide`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({decision}),
      signal: AbortSignal.timeout(SERVICE_TIMEOUT_MS),
    });
    const body: unknown = await response.json();
    const choice = (typeof body === 'object' && body !== null) ? (body as {choice?: unknown}).choice : undefined;
    if (!response.ok || typeof choice !== 'number') {
      throw new Error(`unusable answer ${JSON.stringify(body)}`);
    }
    return choice;
  }
}

type Loaded = {
  ort: typeof Ort;
  session: Ort.InferenceSession;
  cards: CardTable;
  expectedLastDim: ReadonlyMap<string, number>;
};

/**
 * A model exported by ml/tmbot/export_onnx.py, run in this process with ONNX Runtime's WebAssembly build.
 *
 * `dir` holds `model.onnx` and the `cards.json` it was trained with. The model loads on first use,
 * and picks the choice it scores highest.
 */
export class OnnxModel implements IModel {
  private loaded: Promise<Loaded> | undefined;
  /** The last run queued; runs go one at a time, as a session answers one at a time. */
  private queue: Promise<unknown> = Promise.resolve();

  private cachedName: string | undefined;

  constructor(private readonly dir: string) {}

  public get description(): string {
    return `model at ${this.dir}`;
  }

  /**
   * The model's name and the start of its `model.onnx` SHA-256, e.g. `v2-ppo-val@3f2a1b9`.
   *
   * The name is the one in the directory's `name` file, which images write as they copy a model
   * out of its directory, or else the directory's own name, with symbolic links like `current` resolved.
   */
  public get name(): string {
    if (this.cachedName === undefined) {
      const nameFile = path.join(this.dir, 'name');
      let name: string;
      try {
        name = fs.existsSync(nameFile) ? fs.readFileSync(nameFile, 'utf8').trim() : path.basename(fs.realpathSync(this.dir));
      } catch {
        name = path.basename(this.dir);
      }
      try {
        const hash = crypto.createHash('sha256').update(fs.readFileSync(path.join(this.dir, 'model.onnx'))).digest('hex');
        name = `${name}@${hash.substring(0, 7)}`;
      } catch {
        // No model.onnx to fingerprint: the name alone.
      }
      this.cachedName = name;
    }
    return this.cachedName;
  }

  private load(): Promise<Loaded> {
    this.loaded ??= (async () => {
      // Required here: onnxruntime-web is an optional dependency, needed only with a model to run.
      const ort = require('onnxruntime-web') as typeof Ort;
      ort.env.wasm.numThreads = 1;
      const session = await ort.InferenceSession.create(fs.readFileSync(path.join(this.dir, 'model.onnx')));
      const cards = new CardTable(JSON.parse(fs.readFileSync(path.join(this.dir, 'cards.json'), 'utf8')));
      const expectedLastDim = new Map<string, number>();
      const metaList = (session as unknown as {inputMetadata?: ReadonlyArray<{name?: string, shape?: ReadonlyArray<unknown>}>}).inputMetadata;
      if (Array.isArray(metaList)) {
        for (const meta of metaList) {
          if (typeof meta.name === 'string' && Array.isArray(meta.shape) && meta.shape.length > 0) {
            const last = meta.shape[meta.shape.length - 1];
            if (typeof last === 'number' && last > 0) {
              expectedLastDim.set(meta.name, last);
            }
          }
        }
      }
      return {ort, session, cards, expectedLastDim};
    })();
    return this.loaded;
  }

  public async score(decision: BotDecision): Promise<ModelScore> {
    const {ort, session, cards, expectedLastDim} = await this.load();
    const encoded = encodeDecision(cards, decision);
    const feeds: Record<string, Ort.Tensor> = {};
    for (const name of session.inputNames) {
      const tensor = encoded[name];
      if (tensor === undefined) {
        continue;
      }
      const dims = [...tensor.dims];
      const expected = expectedLastDim.get(name);
      const actual = dims[dims.length - 1];
      if (expected !== undefined && expected < actual) {
        // Slice trailing appended features so older ONNX models (e.g. v2) keep working cleanly.
        const rows = tensor.data.length / actual;
        const sliced = tensor.type === 'float32' ? new Float32Array(rows * expected) : new Int32Array(rows * expected);
        for (let r = 0; r < rows; r++) {
          const src = r * actual;
          const dst = r * expected;
          for (let c = 0; c < expected; c++) {
            sliced[dst + c] = tensor.data[src + c];
          }
        }
        dims[dims.length - 1] = expected;
        feeds[name] = new ort.Tensor(tensor.type, sliced, dims);
      } else {
        feeds[name] = new ort.Tensor(tensor.type, tensor.data, dims);
      }
    }
    const run = this.queue.then(() => session.run(feeds, ['logits', 'value']));
    this.queue = run.catch(() => undefined);
    const out = await run;
    const logits = out.logits.data;
    const value = out.value.data;
    if (!(logits instanceof Float32Array) || !(value instanceof Float32Array)) {
      throw new Error('the model returned no float32 logits/value');
    }
    return {logits, value};
  }

  public async choose(decision: BotDecision): Promise<number> {
    const {logits} = await this.score(decision);
    let best = 0;
    for (let i = 1; i < decision.choices.length; i++) {
      if (logits[i] > logits[best]) {
        best = i;
      }
    }
    return best;
  }
}

/** Optional per-difficulty models loaded alongside the primary (`hard`) model. */
export type ModelRegistry = Partial<Record<BotDifficulty, IModel>>;

function onnxFromDir(envName: string, dir: string | undefined): IModel | undefined {
  if (dir === undefined || dir === '') {
    return undefined;
  }
  if (fs.existsSync(path.join(dir, 'model.onnx'))) {
    return new OnnxModel(dir);
  }
  console.warn(`tmbot: ${envName} ${dir} has no model.onnx (see ml/tmbot/export_onnx.py)`);
  return undefined;
}

/**
 * The model the environment names, or undefined for none.
 *
 * `TMBOT_MODEL`, a model directory holding `model.onnx`, runs in this process. Otherwise
 * `TMBOT_URL` names a model service.
 */
export function modelFromEnvironment(env: Readonly<Record<string, string | undefined>> = process.env): IModel | undefined {
  const onnx = onnxFromDir('TMBOT_MODEL', env.TMBOT_MODEL);
  if (onnx !== undefined) {
    return onnx;
  }
  const url = env.TMBOT_URL;
  return url !== undefined && url !== '' ? new ServiceModel(url) : undefined;
}

/**
 * Optional lower-tier ONNX models named by `TMBOT_MODEL_MEDIUM` and `TMBOT_MODEL_EASY`.
 *
 * When `TMBOT_MODEL_EASY` is unset, `easy` bot seats use the built-in heuristic policy directly.
 */
export function tierModelsFromEnvironment(env: Readonly<Record<string, string | undefined>> = process.env): ModelRegistry {
  const models: ModelRegistry = {};
  const medium = onnxFromDir('TMBOT_MODEL_MEDIUM', env.TMBOT_MODEL_MEDIUM);
  if (medium !== undefined) {
    models.medium = medium;
  }
  const easy = onnxFromDir('TMBOT_MODEL_EASY', env.TMBOT_MODEL_EASY);
  if (easy !== undefined) {
    models.easy = easy;
  }
  return models;
}
