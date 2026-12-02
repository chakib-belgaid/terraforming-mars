import {DEFAULT_EXPANSIONS, EXPANSIONS, Expansion, Expansions} from '@/common/cards/GameModule';

/**
 * The expansions of each game in a series, as `--expansions` lists them.
 *
 * A name ending in "?" is on in about half the games, as each game's seed decides; the other
 * names are on in every game. The same seed always gets the same expansions.
 */
export class ExpansionMix {
  private constructor(
    private readonly always: ReadonlyArray<Expansion>,
    private readonly sometimes: ReadonlyArray<Expansion>) {}

  /** Parses a comma-separated list, e.g. "corpera,prelude,venus?". */
  public static parse(list: string): ExpansionMix {
    const always: Array<Expansion> = [];
    const sometimes: Array<Expansion> = [];
    for (const entry of list.split(',').map((s) => s.trim()).filter((s) => s !== '')) {
      const optional = entry.endsWith('?');
      const name = optional ? entry.slice(0, -1) : entry;
      const expansion = EXPANSIONS.find((e) => e === name);
      if (expansion === undefined) {
        throw new Error(`Unknown expansion ${name}. Known: ${EXPANSIONS.join(', ')}`);
      }
      (optional ? sometimes : always).push(expansion);
    }
    return new ExpansionMix(always, sometimes);
  }

  /** The expansions of the game with `seed`. */
  public forSeed(seed: number): Expansions {
    const expansions: Expansions = {...DEFAULT_EXPANSIONS};
    for (const expansion of EXPANSIONS) {
      expansions[expansion] = this.always.includes(expansion);
    }
    // Bits of a hash of the seed, so the choice does not follow the board, which is seed mod boards.
    const bits = mix(seed);
    this.sometimes.forEach((expansion, i) => {
      expansions[expansion] = ((bits >>> i) & 1) === 1;
    });
    return expansions;
  }
}

/* An integer hash with well-spread bits (the finalizer of MurmurHash3). */
function mix(n: number): number {
  let h = n | 0;
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return (h ^ (h >>> 16)) >>> 0;
}
