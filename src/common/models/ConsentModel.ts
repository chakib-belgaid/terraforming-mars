/** A player's sharing settings, as `api/tmbot/consent` answers them. */
export type ConsentModel = {
  /** True when this server records moves to train its bot at all. Otherwise the rest is moot. */
  enabled: boolean;
  /** True when this player's moves are recorded now. */
  share: boolean;
  /** True when the player decided for themselves; false when the default applies. */
  decided: boolean;
  /** What applies when the player has not decided: false unless the host enabled default sharing. */
  defaultShare: boolean;
};

/**
 * What the client sends `api/tmbot/consent`: the browser's contributor id, when it has one, and the player's decision, once made.
 *
 * The browser makes a contributor id only once the player shares, or the default is to share.
 */
export type ConsentRequest = {
  contributor?: string;
  share?: boolean;
};

/** True when `value` looks like a contributor id: "c" and 16 to 32 lowercase hex digits. */
export function isContributorId(value: unknown): value is string {
  return typeof value === 'string' && /^c[0-9a-f]{16,32}$/.test(value);
}
