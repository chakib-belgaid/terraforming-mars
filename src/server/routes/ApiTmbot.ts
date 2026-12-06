import * as responses from '../server/responses';
import {BotDriver} from '../bots/BotDriver';
import {HumanRecorder} from '../bots/HumanRecorder';
import {IGame} from '../IGame';
import {IPlayer} from '../IPlayer';
import {Handler} from './Handler';
import {Context} from './IHandler';
import {Request} from '../Request';
import {Response} from '../Response';
import {RouteError} from './RouteError';
import {readBody} from './readBody';
import {isPlayerId} from '@/common/Types';
import {BotDifficulty, isBotDifficulty} from '@/common/bots/botNames';
import {BotGameSeatsModel, BotSeatStatusModel, BotStatusModel} from '@/common/models/BotStatusModel';

/**
 * Inspects or updates bot control for seats in a running game.
 *
 * Without query parameters on GET, answers `BotStatusModel`. With `gameId` on GET, answers
 * `BotGameSeatsModel` for every seat in that game. With `id` on GET (`status=true` to inspect
 * without changing control) or a JSON body on POST, assigns, updates difficulty, or releases
 * (`release=true`) a single player seat and answers `BotSeatStatusModel`.
 */
export class ApiTmbot extends Handler {
  public static readonly INSTANCE = new ApiTmbot();

  /** @param driver, recorder for testing */
  constructor(
    private readonly driver: BotDriver = BotDriver.INSTANCE,
    private readonly recorder: HumanRecorder = HumanRecorder.INSTANCE) {
    super();
  }

  private ensureEnabled(): void {
    if (!this.driver.enabled) {
      throw RouteError.badRequest('The bot is off: start the server with TMBOT_MODEL or TMBOT_URL set.');
    }
  }

  private parseDifficulty(raw: unknown): BotDifficulty | undefined {
    if (raw === undefined) {
      return undefined;
    }
    if (!isBotDifficulty(raw)) {
      throw RouteError.badRequest('invalid difficulty; expected easy, medium, or hard');
    }
    return raw;
  }

  private seatModel(game: IGame, player: IPlayer): BotSeatStatusModel {
    const bot = this.driver.isBot(player);
    const difficulty = this.driver.difficultyOf(player);
    return {
      game: game.id,
      phase: game.phase,
      id: player.id,
      player: player.name,
      color: player.color,
      bot,
      ...(bot && difficulty !== undefined ? {difficulty} : {}),
      releasable: this.driver.canRelease(player),
    };
  }

  private gameSeatsModel(game: IGame): BotGameSeatsModel {
    return {
      game: game.id,
      name: game.name,
      phase: game.phase,
      ...(game.spectatorId !== undefined ? {spectatorId: game.spectatorId} : {}),
      seats: game.playersInGenerationOrder.map((player) => this.seatModel(game, player)),
    };
  }

  private async authorizedPlayer(playerId: string, ctx: Context): Promise<{game: IGame, player: IPlayer}> {
    if (!isPlayerId(playerId)) {
      throw RouteError.badRequest('invalid player id');
    }
    const game = await ctx.gameLoader.getGame(playerId);
    const player = game?.players.find((p) => p.id === playerId);
    if (game === undefined || player === undefined) {
      throw RouteError.notFound('cannot find a game for that player');
    }
    if (!this.isUser(player.user, ctx)) {
      throw RouteError.forbidden();
    }
    return {game, player};
  }

  public override async get(_req: Request, res: Response, ctx: Context): Promise<void> {
    const rawId = ctx.urlParams.stringOrUndefined('id');
    const rawGameId = ctx.urlParams.stringOrUndefined('gameId');
    if (rawId === undefined && rawGameId === undefined) {
      const status: BotStatusModel = {
        enabled: this.driver.enabled,
        model: this.driver.modelName,
        ...(this.driver.enabled ? {difficulties: this.driver.difficulties} : {}),
        ...(this.driver.enabled && this.recorder.enabled ? {recording: true} : {}),
      };
      responses.writeJson(res, ctx, status);
      return;
    }
    this.ensureEnabled();
    if (rawGameId !== undefined) {
      const gameId = ctx.urlParams.gameId('gameId');
      const game = await ctx.gameLoader.getGame(gameId);
      if (game === undefined) {
        throw RouteError.notFound('cannot find that game');
      }
      responses.writeJson(res, ctx, this.gameSeatsModel(game));
      return;
    }
    const playerId = ctx.urlParams.playerId('id');
    const {game, player} = await this.authorizedPlayer(playerId, ctx);
    if (ctx.urlParams.stringOrUndefined('status') === 'true') {
      responses.writeJson(res, ctx, this.seatModel(game, player));
      return;
    }
    const release = ctx.urlParams.stringOrUndefined('release') === 'true';
    const difficulty = this.parseDifficulty(ctx.urlParams.stringOrUndefined('difficulty'));
    if (release) {
      this.driver.release(player);
    } else {
      this.driver.assign(player, difficulty);
    }
    responses.writeJson(res, ctx, this.seatModel(game, player));
  }

  public override async post(req: Request, res: Response, ctx: Context): Promise<void> {
    this.ensureEnabled();
    const text = await readBody(req);
    let body: {id?: unknown, release?: unknown, difficulty?: unknown};
    try {
      body = JSON.parse(text);
    } catch {
      throw RouteError.badRequest('expected a JSON body');
    }
    const rawId = body.id ?? ctx.urlParams.stringOrUndefined('id');
    if (typeof rawId !== 'string' || !isPlayerId(rawId)) {
      throw RouteError.badRequest('invalid player id');
    }
    if (body.release !== undefined && typeof body.release !== 'boolean') {
      throw RouteError.badRequest('release must be true or false');
    }
    const difficulty = this.parseDifficulty(body.difficulty);
    const {game, player} = await this.authorizedPlayer(rawId, ctx);
    if (body.release === true) {
      this.driver.release(player);
    } else {
      this.driver.assign(player, difficulty);
    }
    responses.writeJson(res, ctx, this.seatModel(game, player));
  }
}
