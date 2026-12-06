import * as responses from '../server/responses';
import {BotDriver} from '../bots/BotDriver';
import {Consent} from '../bots/Consent';
import {HumanRecorder} from '../bots/HumanRecorder';
import {Handler} from './Handler';
import {Context} from './IHandler';
import {Request} from '../Request';
import {Response} from '../Response';
import {RouteError} from './RouteError';
import {readBody} from './readBody';
import {IPlayer} from '../IPlayer';
import {ConsentModel, isContributorId} from '@/common/models/ConsentModel';

/**
 * Reads, on GET, and sets, on POST, whether the player whose id is given shares their moves to train the bot.
 *
 * POST takes a `ConsentRequest`. Both answer a `ConsentModel`.
 */
export class ApiTmbotConsent extends Handler {
  public static readonly INSTANCE = new ApiTmbotConsent();

  /** @param driver, consent, recorder for testing */
  constructor(
    private readonly driver: BotDriver = BotDriver.INSTANCE,
    private readonly consent: Consent = Consent.INSTANCE,
    private readonly recorder: HumanRecorder = HumanRecorder.INSTANCE) {
    super();
  }

  private async player(ctx: Context): Promise<IPlayer> {
    const playerId = ctx.urlParams.playerId('id');
    const game = await ctx.gameLoader.getGame(playerId);
    const player = game?.players.find((p) => p.id === playerId);
    if (player === undefined) {
      throw RouteError.notFound('cannot find a game for that player');
    }
    if (!this.isUser(player.user, ctx)) {
      throw RouteError.forbidden();
    }
    return player;
  }

  private model(player: IPlayer): ConsentModel {
    const active = this.driver.enabled && this.recorder.enabled && !this.driver.isBot(player);
    return {
      enabled: active,
      share: active && this.consent.shares(player),
      decided: this.consent.decided(player),
      defaultShare: active && this.consent.defaultShare,
    };
  }

  public override async get(_req: Request, res: Response, ctx: Context): Promise<void> {
    responses.writeJson(res, ctx, this.model(await this.player(ctx)));
  }

  public override async post(req: Request, res: Response, ctx: Context): Promise<void> {
    if (!this.driver.enabled || !this.recorder.enabled) {
      throw RouteError.notFound('move recording is disabled on this server');
    }
    const text = await readBody(req);
    const player = await this.player(ctx);
    let body: {contributor?: unknown, share?: unknown};
    try {
      body = JSON.parse(text);
    } catch {
      throw RouteError.badRequest('expected a JSON body');
    }
    if (body.contributor !== undefined && !isContributorId(body.contributor)) {
      throw RouteError.badRequest('contributor must be "c" and 16 to 32 hex digits');
    }
    if (body.share !== undefined && typeof body.share !== 'boolean') {
      throw RouteError.badRequest('share must be true or false');
    }
    this.consent.update(player, body.contributor, body.share);
    responses.writeJson(res, ctx, this.model(player));
  }
}
