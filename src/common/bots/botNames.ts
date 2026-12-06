/** The start of every seat name the bot plays, in any case. */
export const BOT_NAME_PREFIX = 'areobot';

/** Selectable bot strength tiers, ordered from weakest to strongest. */
export type BotDifficulty = 'easy' | 'medium' | 'hard';

export const BOT_DIFFICULTIES: ReadonlyArray<BotDifficulty> = ['easy', 'medium', 'hard'];
export const DEFAULT_BOT_DIFFICULTY: BotDifficulty = 'hard';

const BOT_NUMBER_PATTERN = /^areobot\s+(\d+)(?:\s|$|\()/i;
const EASY_PATTERN = /(?:\b|\()easy(?:\b|\))/i;
const MEDIUM_PATTERN = /(?:\b|\()medium(?:\b|\))/i;

/** True when `value` names a selectable bot strength tier. */
export function isBotDifficulty(value: unknown): value is BotDifficulty {
  return typeof value === 'string' && (BOT_DIFFICULTIES as ReadonlyArray<string>).includes(value);
}

/** True when a seat named `name` belongs to the bot. */
export function isBotName(name: string): boolean {
  return name.toLowerCase().startsWith(BOT_NAME_PREFIX);
}

/** Difficulty tier parsed from a bot seat name; defaults to `'hard'` for plain `"areobot..."` or non-bot names. */
export function botDifficulty(name: string): BotDifficulty {
  if (!isBotName(name)) {
    return DEFAULT_BOT_DIFFICULTY;
  }
  if (EASY_PATTERN.test(name)) {
    return 'easy';
  }
  if (MEDIUM_PATTERN.test(name)) {
    return 'medium';
  }
  return DEFAULT_BOT_DIFFICULTY;
}

/**
 * The first of `"areobot 1 (<difficulty>)"`, `"areobot 2 (<difficulty>)"`, ... whose number no
 * seat in `names` uses.
 */
export function nextBotName(
  names: ReadonlyArray<string>,
  difficulty: BotDifficulty = DEFAULT_BOT_DIFFICULTY,
): string {
  const takenNumbers = new Set<number>();
  for (const raw of names) {
    const match = raw.trim().match(BOT_NUMBER_PATTERN);
    if (match !== null) {
      takenNumbers.add(Number(match[1]));
    }
  }
  let n = 1;
  while (takenNumbers.has(n)) {
    n++;
  }
  return `${BOT_NAME_PREFIX} ${n} (${difficulty})`;
}
