/** The start of every seat name the bot plays, in any case. */
export const BOT_NAME_PREFIX = 'tmbot';

/** True when a seat named `name` belongs to the bot. */
export function isBotName(name: string): boolean {
  return name.toLowerCase().startsWith(BOT_NAME_PREFIX);
}

/** The first of "tmbot 1", "tmbot 2", ... that no seat in `names` uses. */
export function nextBotName(names: ReadonlyArray<string>): string {
  const taken = new Set(names.map((name) => name.trim().toLowerCase()));
  for (let n = 1; n <= names.length; n++) {
    const name = `${BOT_NAME_PREFIX} ${n}`;
    if (!taken.has(name)) {
      return name;
    }
  }
  return `${BOT_NAME_PREFIX} ${names.length + 1}`;
}
