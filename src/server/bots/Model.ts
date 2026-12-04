import * as fs from 'fs';
import * as path from 'path';
import type * as Ort from 'onnxruntime-web';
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

/** A trained model that picks one of a decision's choices. */
export interface IModel {
  /** Where the model runs, for log messages. */
  readonly description: string;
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

type Loaded = {ort: typeof Ort, session: Ort.InferenceSession, cards: CardTable};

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

  constructor(private readonly dir: string) {}

  public get description(): string {
    return `model at ${this.dir}`;
  }

  private load(): Promise<Loaded> {
    this.loaded ??= (async () => {
      // Required here: onnxruntime-web is an optional dependency, needed only with a model to run.
      const ort = require('onnxruntime-web') as typeof Ort;
      ort.env.wasm.numThreads = 1;
      const session = await ort.InferenceSession.create(fs.readFileSync(path.join(this.dir, 'model.onnx')));
      const cards = new CardTable(JSON.parse(fs.readFileSync(path.join(this.dir, 'cards.json'), 'utf8')));
      return {ort, session, cards};
    })();
    return this.loaded;
  }

  public async score(decision: BotDecision): Promise<ModelScore> {
    const {ort, session, cards} = await this.load();
    const feeds: Record<string, Ort.Tensor> = {};
    for (const [name, tensor] of Object.entries(encodeDecision(cards, decision))) {
      feeds[name] = new ort.Tensor(tensor.type, tensor.data, tensor.dims);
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

/**
 * The model the environment names, or undefined for none.
 *
 * `TMBOT_MODEL`, a model directory holding `model.onnx`, runs in this process. Otherwise
 * `TMBOT_URL` names a model service.
 */
export function modelFromEnvironment(env: Readonly<Record<string, string | undefined>> = process.env): IModel | undefined {
  const dir = env.TMBOT_MODEL;
  if (dir !== undefined && dir !== '') {
    if (fs.existsSync(path.join(dir, 'model.onnx'))) {
      return new OnnxModel(dir);
    }
    console.warn(`tmbot: TMBOT_MODEL ${dir} has no model.onnx (see ml/tmbot/export_onnx.py)`);
  }
  const url = env.TMBOT_URL;
  return url !== undefined && url !== '' ? new ServiceModel(url) : undefined;
}
