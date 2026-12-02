import * as fs from 'fs';
import * as path from 'path';
import type * as Ort from 'onnxruntime-web';
import {IGame} from '@/server/IGame';
import {IPlayer} from '@/server/IPlayer';
import {InputResponse} from '@/common/inputs/InputResponse';
import {Choice} from '@/server/harness/Choices';
import {describeSpaces, observe} from '@/server/harness/Observation';
import {Decision} from '@/server/harness/Policy';
import {CardTable} from './CardTable';
import {EncodableDecision, encodeDecision} from './Encoder';

const SERVICE_TIMEOUT_MS = 10_000;

/** A decision as the bot's models see it: the harness decision, with its observation and space facts typed. */
export type BotDecision = Decision & EncodableDecision;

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

/** Builds the decision `player` faces when picking one of `choices` for `prompt`, as `player` sees `game` now. */
export function botDecision(game: IGame, player: IPlayer, step: number, prompt: string, choices: ReadonlyArray<Choice>): BotDecision {
  return {
    gameId: game.id,
    step,
    generation: game.generation,
    phase: game.phase,
    color: player.color,
    prompt,
    choices: choices.map((choice) => ({label: choice.label, response: choice.response})),
    observation: observe(game, player),
    spaces: describeSpaces(game, player, choices.map((choice) => choice.response)),
  };
}

/** A trained model that picks one of a decision's choices. */
export interface IModel {
  /** Where the model runs, for log messages. */
  readonly description: string;
  /** Picks the index of one of `decision.choices`; rejects when the model cannot answer. */
  choose(decision: BotDecision): Promise<number>;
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

  public async choose(decision: BotDecision): Promise<number> {
    const {ort, session, cards} = await this.load();
    const feeds: Record<string, Ort.Tensor> = {};
    for (const [name, tensor] of Object.entries(encodeDecision(cards, decision))) {
      feeds[name] = new ort.Tensor(tensor.type, tensor.data, tensor.dims);
    }
    const run = this.queue.then(() => session.run(feeds, ['logits']));
    this.queue = run.catch(() => undefined);
    const logits = (await run).logits.data;
    if (!(logits instanceof Float32Array)) {
      throw new Error('the model returned no float32 logits');
    }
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
