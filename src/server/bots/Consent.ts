import * as fs from 'fs';
import * as path from 'path';
import {IPlayer} from '@/server/IPlayer';
import {PlayerId} from '@/common/Types';
import {isContributorId} from '@/common/models/ConsentModel';

/** One seat's sharing settings, as its player sent them. */
type SeatConsent = {
  /** The contributor id of the browser playing the seat; undefined until the browser makes one, after the player shares. */
  contributor?: string;
  /** The player's own decision, or undefined when they have not made one and the default applies. */
  share?: boolean;
};

type ConsentFile = {
  seats: Record<string, SeatConsent>;
  withdrawn: Array<string>;
};

/**
 * Whether each player's moves on this server are recorded to train the bot, and under which contributor id.
 *
 * The host sets the default with `TMBOT_SHARE` (`on`, or off when unset). Recording is opt-in by
 * default until the player explicitly shares, including in Train AI games. Each player can
 * override the default for themselves. A contributor who stops sharing is withdrawn for good:
 * rows recorded under their id are left out of every export. Choices are kept in
 * `TMBOT_CONSENT_FILE` (default db/tmbot-consent.json), so they survive restarts.
 */
export class Consent {
  public static readonly INSTANCE = new Consent(
    process.env.TMBOT_SHARE === 'on',
    process.env.TMBOT_CONSENT_FILE ?? path.join('db', 'tmbot-consent.json'));

  private readonly seats = new Map<PlayerId, SeatConsent>();
  private readonly withdrawn = new Set<string>();

  /**
   * @param defaultShare true when players share unless they decline
   * @param file where choices are kept, or undefined to keep them in memory only
   */
  constructor(public readonly defaultShare: boolean, private readonly file: string | undefined = undefined) {
    this.read();
  }

  private read(): void {
    if (this.file === undefined || !fs.existsSync(this.file)) {
      return;
    }
    try {
      const data = JSON.parse(fs.readFileSync(this.file, 'utf8')) as Partial<ConsentFile>;
      for (const [id, seat] of Object.entries(data.seats ?? {})) {
        if (id.startsWith('p')) {
          this.seats.set(id as PlayerId, {
            contributor: isContributorId(seat.contributor) ? seat.contributor : undefined,
            share: typeof seat.share === 'boolean' ? seat.share : undefined,
          });
        }
      }
      (data.withdrawn ?? []).filter(isContributorId).forEach((id) => this.withdrawn.add(id));
    } catch (err) {
      console.warn(`areobot: cannot read ${this.file}`, err);
    }
  }

  private writeData(data: ConsentFile): void {
    if (this.file === undefined) {
      return;
    }
    const dir = path.dirname(this.file);
    const tmp = `${this.file}.${process.pid}.${Date.now()}.tmp`;
    try {
      fs.mkdirSync(dir, {recursive: true});
      fs.writeFileSync(tmp, JSON.stringify(data, undefined, 1));
      fs.renameSync(tmp, this.file);
    } catch (err) {
      try {
        if (fs.existsSync(tmp)) {
          fs.unlinkSync(tmp);
        }
      } catch {
        // Ignore temp cleanup failure.
      }
      console.warn(`areobot: cannot write ${this.file}`, err);
      throw err;
    }
  }

  /** True when `player` decided for themselves, rather than leaving the default. */
  public decided(player: IPlayer): boolean {
    return this.seats.get(player.id)?.share !== undefined;
  }

  /** True when `player`'s moves are recorded: their own decision, or the default, and a contributor id to record them under. */
  public shares(player: IPlayer): boolean {
    const seat = this.seats.get(player.id);
    if (seat?.contributor === undefined || this.withdrawn.has(seat.contributor)) {
      return false;
    }
    return seat.share ?? this.defaultShare;
  }

  /** The contributor id of the browser playing `player`'s seat, once it has said. */
  public contributor(player: IPlayer): string | undefined {
    return this.seats.get(player.id)?.contributor;
  }

  /** True when `contributor` stopped sharing: their rows never leave this server. */
  public isWithdrawn(contributor: string): boolean {
    return this.withdrawn.has(contributor);
  }

  /**
   * Records which browser plays `player`'s seat and, when given, the player's own decision.
   *
   * Declining withdraws the seat's contributor id, and `contributor`, for good; the browser makes
   * a new id if the player shares again. Throws without mutating in-memory state if the consent
   * file cannot be persisted.
   */
  public update(player: IPlayer, contributor: string | undefined, share: boolean | undefined): void {
    const previous = this.seats.get(player.id);
    const nextSeats = new Map(this.seats);
    const nextWithdrawn = new Set(this.withdrawn);
    if (share === false) {
      for (const id of [previous?.contributor, contributor]) {
        if (id !== undefined) {
          nextWithdrawn.add(id);
        }
      }
    }
    nextSeats.set(player.id, {
      contributor: share === false ? undefined : contributor ?? previous?.contributor,
      share: share ?? previous?.share,
    });
    this.writeData({seats: Object.fromEntries(nextSeats), withdrawn: [...nextWithdrawn]});
    this.seats.clear();
    nextSeats.forEach((value, key) => this.seats.set(key, value));
    this.withdrawn.clear();
    nextWithdrawn.forEach((id) => this.withdrawn.add(id));
  }
}
