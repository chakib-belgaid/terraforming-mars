import * as responses from '../server/responses';
import {BotDriver} from '../bots/BotDriver';
import {Handler} from './Handler';
import {Context} from './IHandler';
import {Request} from '../Request';
import {Response} from '../Response';
import {RouteError} from './RouteError';
import {AdviceModel, AdviceResponseModel} from '@/common/models/AdviceModel';

/**
 * Suggests how the player whose id is given should answer the input they are waiting for, as the bot would.
 *
 * Not found unless the game is a Train AI game and the server runs with a model.
 */
export class ApiTmbotAdvice extends Handler {
  public static readonly INSTANCE = new ApiTmbotAdvice();

  /** @param driver for testing */
  constructor(private readonly driver: BotDriver = BotDriver.INSTANCE) {
    super();
  }

  public override async get(_req: Request, res: Response, ctx: Context): Promise<void> {
    const playerId = ctx.urlParams.playerId('id');
    const game = await ctx.gameLoader.getGame(playerId);
    const player = game?.players.find((p) => p.id === playerId);
    if (player === undefined) {
      throw RouteError.notFound('cannot find a game for that player');
    }
    if (!this.driver.advises(player.game)) {
      throw RouteError.notFound('The bot advises only in single-human Train AI games, on a server with a model.');
    }
    if (!this.isUser(player.user, ctx)) {
      throw RouteError.forbidden();
    }
    let advice: AdviceModel | undefined;
    try {
      const suggestion = this.driver.isBot(player) ? undefined : await this.driver.suggest(player);
      if (suggestion !== undefined) {
        advice = {
          requestId: suggestion.requestId,
          response: suggestion.response,
          labels: suggestion.steps.map((step) => step.choices[step.choice]),
        };
      }
    } catch (err) {
      console.warn(`tmbot: cannot suggest an answer in ${player.game.id}: ${err instanceof Error ? err.message : err}`);
    }
    const body: AdviceResponseModel = {advice};
    responses.writeJson(res, ctx, body);
  }
}
