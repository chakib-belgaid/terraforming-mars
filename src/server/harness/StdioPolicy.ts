import * as readline from 'readline';
import {Readable, Writable} from 'stream';
import {Decision, IPolicy} from './Policy';

/** A line the harness writes to an external controller. */
export type OutgoingMessage =
  {type: 'decision', seat: number, decision: Decision} |
  {type: 'result', result: unknown} |
  {type: 'done'};

/**
 * JSON-lines connection to an external controller, such as a Python training loop.
 *
 * Each decision goes out as one line; the controller answers each with one line `{"choice": n}`.
 */
export class StdioConnection {
  private readonly lines: Array<string> = [];
  private readonly waiting: Array<(line: string | undefined) => void> = [];
  private closed = false;

  constructor(input: Readable = process.stdin, private readonly output: Writable = process.stdout) {
    const rl = readline.createInterface({input, terminal: false});
    rl.on('line', (line) => {
      if (line.trim() === '') {
        return;
      }
      const resolve = this.waiting.shift();
      if (resolve !== undefined) {
        resolve(line);
      } else {
        this.lines.push(line);
      }
    });
    rl.on('close', () => {
      this.closed = true;
      for (const resolve of this.waiting.splice(0)) {
        resolve(undefined);
      }
    });
  }

  public send(message: OutgoingMessage): void {
    this.output.write(JSON.stringify(message) + '\n');
  }

  private nextLine(): Promise<string | undefined> {
    const line = this.lines.shift();
    if (line !== undefined || this.closed) {
      return Promise.resolve(line);
    }
    return new Promise((resolve) => this.waiting.push(resolve));
  }

  /** Sends `decision` for `seat` and waits for the controller's choice. */
  public async ask(seat: number, decision: Decision): Promise<number> {
    this.send({type: 'decision', seat, decision});
    const line = await this.nextLine();
    if (line === undefined) {
      throw new Error('Controller closed its input before answering');
    }
    const reply: unknown = JSON.parse(line);
    const choice = (typeof reply === 'object' && reply !== null) ? (reply as {choice?: unknown}).choice : undefined;
    if (typeof choice !== 'number' || !Number.isInteger(choice) || choice < 0 || choice >= decision.choices.length) {
      throw new Error(`Controller sent an invalid choice: ${line}`);
    }
    return choice;
  }
}

/** Policy for one seat that defers every decision to an external controller. */
export class StdioPolicy implements IPolicy {
  constructor(private readonly connection: StdioConnection, private readonly seat: number) {}

  public choose(decision: Decision): Promise<number> {
    return this.connection.ask(this.seat, decision);
  }
}
