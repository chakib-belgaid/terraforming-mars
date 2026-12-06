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
