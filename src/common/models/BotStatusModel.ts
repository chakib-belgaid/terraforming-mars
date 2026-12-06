import {Color} from '@/common/Color';
import {Phase} from '@/common/Phase';
import {GameId, PlayerId, SpectatorId} from '@/common/Types';
import {BotDifficulty} from '@/common/bots/botNames';

/** Whether this server plays bot seats, as `api/tmbot` answers without a player id. */
export type BotStatusModel = {
  /** True when a model plays the seats named "areobot...". */
  enabled: boolean;
  /** Which model plays them, e.g. `v2-ppo-val@3f2a1b9`, when one does. */
  model?: string;
  /** Difficulty tiers available on this server when `enabled` is true, weakest to strongest. */
  difficulties?: ReadonlyArray<BotDifficulty>;
  /** True when opt-in human move recording (`TMBOT_RECORD`) is enabled on this server. */
  recording?: boolean;
};

/** Bot control state of a single player seat in a game. */
export type BotSeatStatusModel = {
  /** Game id (`g...`) containing this seat. */
  game: GameId;
  /** Current game phase. */
  phase: Phase;
  /** Secret player id (`p...`) of this seat. */
  id: PlayerId;
  /** Display name of the player seat. */
  player: string;
  /** Seat cube color. */
  color: Color;
  /** True when the bot currently plays this seat. */
  bot: boolean;
  /** Active bot difficulty when `bot` is true. */
  difficulty?: BotDifficulty;
  /** True when `release` can return this seat to human control. */
  releasable: boolean;
};

/** Bot control state of every seat in a game, returned when querying by `gameId`. */
export type BotGameSeatsModel = {
  /** Game id (`g...`). */
  game: GameId;
  /** Game display name. */
  name: string;
  /** Current game phase. */
  phase: Phase;
  /** Spectator id (`s...`), when spectator mode is enabled. */
  spectatorId?: SpectatorId;
  /** Seats in generation turn order. */
  seats: ReadonlyArray<BotSeatStatusModel>;
};
