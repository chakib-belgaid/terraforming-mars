import * as responses from '../server/responses';
import {BotDriver} from '../bots/BotDriver';
import {HumanRecorder} from '../bots/HumanRecorder';
import {Handler} from './Handler';
import {Context} from './IHandler';
import {Request} from '../Request';
import {Response} from '../Response';
import {RouteError} from './RouteError';
import {BotStatusModel} from '@/common/models/BotStatusModel';

/**
 * Hands a seat to the bot, or gives it back with `release=true`.
 *
 * Takes the seat's player id, the same secret that is in the seat's link, so anyone who could
 * play the seat can let the bot play it. A GET, like `Autopass`, so the link can be pasted into a
 * browser. Without a player id, it answers whether the bot is on, as a `BotStatusModel`.
 */
export class ApiTmbot extends Handler {
  public static readonly INSTANCE = new ApiTmbot();

  /** @param driver, recorder for testing */
  constructor(
    private readonly driver: BotDriver = BotDriver.INSTANCE,
    private readonly recorder: HumanRecorder = HumanRecorder.INSTANCE) {
    super();
  }

  public override async get(_req: Request, res: Response, ctx: Context): Promise<void> {
    if (ctx.urlParams.stringOrUndefined('id') === undefined) {
      const status: BotStatusModel = {
        enabled: this.driver.enabled,
        model: this.driver.modelName,
        ...(this.driver.enabled ? {difficulties: this.driver.difficulties} : {}),
        ...(this.driver.enabled && this.recorder.enabled ? {recording: true} : {}),
      };
      responses.writeJson(res, ctx, status);
      return;
    }
    if (!this.driver.enabled) {
      throw RouteError.badRequest('The bot is off: start the server with TMBOT_MODEL or TMBOT_URL set.');
    }
    const playerId = ctx.urlParams.playerId('id');
    const release = ctx.urlParams.stringOrUndefined('release') === 'true';
    const game = await ctx.gameLoader.getGame(playerId);
    if (game === undefined) {
      throw RouteError.notFound('cannot find a game for that player');
    }
    const player = game.getPlayerById(playerId);
    if (!this.isUser(player.user, ctx)) {
      throw RouteError.forbidden();
    }
    if (release) {
      this.driver.release(player);
    } else {
      this.driver.assign(player);
    }
    responses.writeJson(res, ctx, {
      game: game.id,
      player: player.name,
      color: player.color,
      bot: this.driver.isBot(player),
    });
  }
}
