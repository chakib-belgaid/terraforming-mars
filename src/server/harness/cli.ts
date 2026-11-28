import * as fs from 'fs';
import {parseArgs} from 'util';
import {DEFAULT_EXPANSIONS} from '@/common/cards/GameModule';
import {GameOptions} from '@/server/game/GameOptions';
import {installHarnessEnvironment} from './Environment';
import {GameResult, runGame} from './GameRunner';
import {FirstChoicePolicy, IPolicy, RandomPolicy} from './Policy';
import {StdioConnection, StdioPolicy} from './StdioPolicy';

const USAGE = `Plays Terraforming Mars games in memory for bots and self-play.

Usage: npx tsx src/server/harness/cli.ts [options]

  --games N         Games to play (default 1)
  --seed N          Seed of the first game; game i uses seed + i (default 1)
  --seats LIST      One policy per seat: random, first or stdio (default random,random)
  --expansions LIST Expansions besides the base game, e.g. corpera,prelude (default corpera)
  --draft           Use the draft variant
  --observe         Include each player's full game view in every decision
  --log FILE        Write every decision and result as JSON lines to FILE
  --help            Show this message

With a stdio seat, decisions go to stdout as JSON lines and each needs a {"choice": n} line on stdin.
The summary always goes to stderr.`;

type Expansion = keyof typeof DEFAULT_EXPANSIONS;

function expansionsFrom(list: string): GameOptions['expansions'] {
  const expansions: Record<Expansion, boolean> = {...DEFAULT_EXPANSIONS};
  for (const key of Object.keys(expansions) as Array<Expansion>) {
    expansions[key] = false;
  }
  for (const name of list.split(',').map((s) => s.trim()).filter((s) => s !== '')) {
    if (!(name in expansions)) {
      throw new Error(`Unknown expansion ${name}. Known: ${Object.keys(expansions).join(', ')}`);
    }
    expansions[name as Expansion] = true;
  }
  return expansions;
}

async function main() {
  const {values} = parseArgs({
    options: {
      games: {type: 'string', default: '1'},
      seed: {type: 'string', default: '1'},
      seats: {type: 'string', default: 'random,random'},
      expansions: {type: 'string', default: 'corpera'},
      draft: {type: 'boolean', default: false},
      observe: {type: 'boolean', default: false},
      log: {type: 'string'},
      help: {type: 'boolean', default: false},
    },
  });
  if (values.help) {
    console.error(USAGE);
    return;
  }

  installHarnessEnvironment();
  const seats = values.seats.split(',').map((s) => s.trim());
  const usesStdio = seats.includes('stdio');
  if (usesStdio) {
    // stdout carries the protocol, so stray engine logging must go elsewhere.
    console.log = console.error;
  }
  const connection = usesStdio ? new StdioConnection() : undefined;
  const games = Number(values.games);
  const firstSeed = Number(values.seed);
  const gameOptions: Partial<GameOptions> = {
    expansions: expansionsFrom(values.expansions),
    draftVariant: values.draft,
  };
  const log = values.log !== undefined ? fs.createWriteStream(values.log) : undefined;

  const results: Array<GameResult> = [];
  const started = Date.now();
  for (let i = 0; i < games; i++) {
    const seed = firstSeed + i;
    const policies: Array<IPolicy> = seats.map((kind, seat) => {
      switch (kind) {
      case 'random': return new RandomPolicy(seed * 31 + seat);
      case 'first': return new FirstChoicePolicy();
      case 'stdio':
        if (connection === undefined) {
          throw new Error('unreachable');
        }
        return new StdioPolicy(connection, seat);
      default: throw new Error(`Unknown policy ${kind}`);
      }
    });
    const result = await runGame({seed, gameOptions, observe: values.observe}, policies, (decision, choice) => {
      log?.write(JSON.stringify({type: 'decision', decision, choice}) + '\n');
    });
    results.push(result);
    log?.write(JSON.stringify({type: 'result', result}) + '\n');
    connection?.send({type: 'result', result});
    if (!result.finished) {
      console.error(`seed ${seed}: abandoned at generation ${result.generation}: ${result.abandonReason}`);
    }
  }
  connection?.send({type: 'done'});
  log?.end();

  const finished = results.filter((r) => r.finished);
  const average = (f: (r: GameResult) => number) => finished.length === 0 ? 0 : finished.reduce((acc, r) => acc + f(r), 0) / finished.length;
  const rejections = results.reduce((acc, r) => acc + r.rejections.length, 0);
  const seconds = (Date.now() - started) / 1000;
  console.error([
    `games ${results.length}, finished ${finished.length}, rejected responses ${rejections}`,
    `average generations ${average((r) => r.generation).toFixed(1)}, decisions ${average((r) => r.decisions).toFixed(0)}`,
    `${seconds.toFixed(1)}s total, ${(seconds / Math.max(results.length, 1)).toFixed(2)}s per game`,
  ].join('\n'));
  if (finished.length < results.length) {
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
