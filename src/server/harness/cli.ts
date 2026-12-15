import * as fs from 'fs';
import * as zlib from 'zlib';
import {Writable} from 'stream';
import {parseArgs} from 'util';
import {BoardName, normalizeBoardName} from '@/common/boards/BoardName';
import {GameOptions} from '@/server/game/GameOptions';
import {installHarnessEnvironment} from './Environment';
import {ExpansionMix} from './ExpansionMix';
import {GameResult, runGame} from './GameRunner';
import {FirstChoicePolicy, IPolicy, RandomPolicy} from './Policy';
import {DEFAULT_WEIGHTS, ENGINE_WEIGHTS, HeuristicPolicy, RUSH_WEIGHTS} from './HeuristicPolicy';
import {StdioConnection, StdioPolicy} from './StdioPolicy';

const USAGE = `Plays Terraforming Mars games in memory for bots and self-play.

Usage: npx tsx src/server/harness/cli.ts [options]

  --games N         Games to play (default 1)
  --seed N          Seed of the first game; game i uses seed + i (default 1)
  --seats LIST      One policy per seat: random, first, heuristic, heuristic:NOISE, engine, rush,
                    rush:NOISE or stdio (default random,random). NOISE adds up to that many M€ of
                    jitter per choice.
  --expansions LIST Expansions besides the base game, e.g. corpera,prelude (default corpera).
                    A name ending in ? is on in about half the games, as the seed decides, e.g.
                    "corpera,prelude,venus?,colonies?".
  --boards LIST     Boards to play on, e.g. tharsis or "tharsis,amazonis planitia" (default tharsis).
                    With several, the game with seed s plays on board s mod their count.
  --draft           Use the draft variant
  --observe         Include a compact view of the game, as the deciding player sees it, in every decision
  --observe-full    Include the web client's full view instead (about 24 KB per decision)
  --log FILE        Write every decision and result as JSON lines to FILE (gzipped if FILE ends in .gz)
  --help            Show this message

With a stdio seat, decisions go to stdout as JSON lines and each needs a {"choice": n} line on stdin.
The summary always goes to stderr.`;

function boardsFrom(list: string): Array<BoardName> {
  return list.split(',').map((s) => s.trim()).filter((s) => s !== '').map((name) => {
    const board = Object.values(BoardName).find((b) => b === normalizeBoardName(name));
    if (board === undefined) {
      throw new Error(`Unknown board ${name}. Known: ${Object.values(BoardName).join(', ')}`);
    }
    return board;
  });
}

function openLog(path: string): Writable {
  const file = fs.createWriteStream(path);
  if (!path.endsWith('.gz')) {
    return file;
  }
  const gzip = zlib.createGzip();
  gzip.pipe(file);
  return gzip;
}

async function main() {
  const {values} = parseArgs({
    options: {
      'games': {type: 'string', default: '1'},
      'seed': {type: 'string', default: '1'},
      'seats': {type: 'string', default: 'random,random'},
      'expansions': {type: 'string', default: 'corpera'},
      'boards': {type: 'string', default: BoardName.THARSIS},
      'draft': {type: 'boolean', default: false},
      'observe': {type: 'boolean', default: false},
      'observe-full': {type: 'boolean', default: false},
      'log': {type: 'string'},
      'help': {type: 'boolean', default: false},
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
  const boards = boardsFrom(values.boards);
  const expansions = ExpansionMix.parse(values.expansions);
  const gameOptions: Partial<GameOptions> = {
    draftVariant: values.draft,
  };
  const log = values.log === undefined ? undefined : openLog(values.log);

  const results: Array<GameResult> = [];
  const started = Date.now();
  for (let i = 0; i < games; i++) {
    const seed = firstSeed + i;
    const policies: Array<IPolicy> = seats.map((seatSpec, seat) => {
      const [kind, parameter] = seatSpec.split(':');
      switch (kind) {
      case 'random': return new RandomPolicy(seed * 31 + seat);
      case 'first': return new FirstChoicePolicy();
      case 'heuristic': return new HeuristicPolicy(seed * 31 + seat, Number(parameter ?? 0));
      case 'engine': return new HeuristicPolicy(seed * 31 + seat, Number(parameter ?? 0), ENGINE_WEIGHTS);
      case 'rush': return new HeuristicPolicy(seed * 31 + seat, Number(parameter ?? 0), RUSH_WEIGHTS);
      case 'custom': return new HeuristicPolicy(seed * 31 + seat, Number(parameter ?? 0), {...DEFAULT_WEIGHTS, ...JSON.parse(process.env.TMBOT_WEIGHTS ?? '{}')});
      case 'stdio':
        if (connection === undefined) {
          throw new Error('unreachable');
        }
        return new StdioPolicy(connection, seat);
      default: throw new Error(`Unknown policy ${seatSpec}`);
      }
    });
    const observe = values['observe-full'] ? 'full' : values.observe;
    const boardName = boards[seed % boards.length];
    const result = await runGame({seed, gameOptions: {...gameOptions, boardName, expansions: expansions.forSeed(seed)}, observe}, policies, (decision, choice) => {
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
  const seatLines = seats.map((seatSpec, seat) => {
    const wins = finished.filter((r) => r.winners.includes(r.players[seat].color)).length;
    const vp = average((r) => r.players[seat].victoryPoints);
    const rate = finished.length === 0 ? 0 : 100 * wins / finished.length;
    return `seat ${seat} (${seatSpec}): won ${wins} (${rate.toFixed(0)}%), average VP ${vp.toFixed(1)}`;
  });
  console.error([
    ...seatLines,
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
