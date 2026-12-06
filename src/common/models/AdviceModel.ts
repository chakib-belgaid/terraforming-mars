import {InputResponse} from '@/common/inputs/InputResponse';

/** The bot's suggested answer to the input a player is waiting for. */
export type AdviceModel = {
  /** The request the suggestion answers. Stale once the player's request id changes. */
  requestId: string;
  /** The suggested answer, ready to send as the player's input. */
  response: InputResponse;
  /** The choices the bot picked, in the order it decided them. */
  labels: ReadonlyArray<string>;
};

/** What `api/tmbot/advice` answers: a suggestion, or none when the player has nothing to answer. */
export type AdviceResponseModel = {
  advice: AdviceModel | undefined;
};
