import {isContributorId} from '@/common/models/ConsentModel';

/** What an export kept and left out. */
export type ExportCounts = {
  decisions: number;
  skips: number;
  results: number;
  /** Lines left out: no contributor, a withdrawn one, an undone game, or a result of a game with no rows kept. */
  dropped: number;
};

type Line = Record<string, unknown> & {type?: unknown};

function gameIdOf(line: Line): string | undefined {
  const holder = (line.type === 'decision' ? line.decision : line.type === 'result' ? line.result : line) as {gameId?: unknown} | undefined;
  return typeof holder?.gameId === 'string' ? holder.gameId : undefined;
}

/**
 * Turns recorded lines into lines fit to publish.
 *
 * Keeps decision and skip lines whose contributor shared and did not withdraw, and the results of
 * games they come from. Game ids become random ids, and each row's `contributor` becomes
 * "PREFIX-SUFFIX": the browser's contributor id, then a random id for the seat in that game, so all
 * of one contributor's rows match the prefix. Nothing else names the server, the game or the seat.
 *
 * @param randomId makes a fresh random id with the given first letter
 */
export function anonymize(
  lines: ReadonlyArray<string>,
  isWithdrawn: (contributor: string) => boolean,
  randomId: (prefix: string) => string): {lines: Array<string>, counts: ExportCounts} {
  const parsed: Array<Line> = lines.filter((line) => line.trim() !== '').map((line) => JSON.parse(line));
  const games = new Map<string, string>();
  const seats = new Map<string, string>();
  const counts: ExportCounts = {decisions: 0, skips: 0, results: 0, dropped: 0};
  const out: Array<string> = [];

  const undone = new Set<string>();
  for (const line of parsed) {
    if (line.type === 'undo') {
      const gameId = gameIdOf(line);
      if (gameId !== undefined) {
        undone.add(gameId);
      }
    }
  }

  const kept = (line: Line): boolean => (line.type === 'decision' || line.type === 'skip') &&
    isContributorId(line.contributor) && !isWithdrawn(line.contributor);
  for (const line of parsed) {
    const gameId = gameIdOf(line);
    if (kept(line) && gameId !== undefined && !undone.has(gameId) && !games.has(gameId)) {
      games.set(gameId, randomId('g'));
    }
  }

  for (const line of parsed) {
    const gameId = gameIdOf(line);
    const game = gameId === undefined ? undefined : games.get(gameId);
    if (line.type === 'result' && game !== undefined) {
      out.push(JSON.stringify({...line, result: {...line.result as object, gameId: game}}));
      counts.results++;
      continue;
    }
    if (!kept(line) || game === undefined) {
      counts.dropped++;
      continue;
    }
    const color = line.type === 'decision' ? (line.decision as {color?: unknown}).color : line.color;
    const seatKey = `${gameId}:${String(color)}:${String(line.contributor)}`;
    const seat = seats.get(seatKey) ?? randomId('s');
    seats.set(seatKey, seat);
    const contributor = `${String(line.contributor)}-${seat}`;
    if (line.type === 'decision') {
      out.push(JSON.stringify({...line, decision: {...line.decision as object, gameId: game}, contributor}));
      counts.decisions++;
    } else {
      out.push(JSON.stringify({...line, gameId: game, contributor}));
      counts.skips++;
    }
  }
  return {lines: out, counts};
}
