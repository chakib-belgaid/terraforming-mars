/** Whether this server plays bot seats, as `api/tmbot` answers without a player id. */
export type BotStatusModel = {
  /** True when a model plays the seats named "tmbot...". */
  enabled: boolean;
};
