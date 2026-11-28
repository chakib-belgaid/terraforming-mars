import {IGame} from '@/server/IGame';
import {IPlayer} from '@/server/IPlayer';
import {Color} from '@/common/Color';
import {Tag} from '@/common/cards/Tag';
import {TileType} from '@/common/TileType';
import {Units} from '@/common/Units';

/** A card in play and the resources on it. */
export type TableauCard = {name: string, resources: number};

/** What everyone can see about one player. */
export type PublicPlayer = {
  color: Color;
  terraformRating: number;
  victoryPoints: number;
  stock: Units;
  production: Units;
  steelValue: number;
  titaniumValue: number;
  tags: Partial<Record<Tag, number>>;
  tableau: Array<TableauCard>;
  handSize: number;
  /** True when the player has passed this generation. */
  passed: boolean;
  colonies: number;
  fleetSize: number;
};

/** One occupied board space. */
export type BoardTile = {space: string, tile: string, owner: Color | undefined};

/**
 * A compact view of the game for one player, holding only what that player may know.
 *
 * Opponents' hands appear only as their sizes. Meant for training data, where the web client's
 * full view is far too large.
 */
export type Observation = {
  generation: number;
  phase: string;
  temperature: number;
  oxygen: number;
  oceans: number;
  venus: number;
  deckSize: number;
  /** The player observing, then the others in seat order after them. */
  players: Array<PublicPlayer>;
  hand: Array<string>;
  preludes: Array<string>;
  board: Array<BoardTile>;
  milestones: Array<{name: string, claimedBy: Color | undefined}>;
  awards: Array<{name: string, fundedBy: Color | undefined, scores: Array<number>}>;
  rulingParty: string | undefined;
};

function publicPlayer(player: IPlayer): PublicPlayer {
  const tags: Partial<Record<Tag, number>> = {};
  for (const [tag, count] of Object.entries(player.tags.countAllTags()) as Array<[Tag, number]>) {
    if (count > 0) {
      tags[tag] = count;
    }
  }
  return {
    color: player.color,
    terraformRating: player.terraformRating,
    victoryPoints: player.getVictoryPoints().total,
    stock: player.stock.asUnits(),
    production: player.production.asUnits(),
    steelValue: player.getSteelValue(),
    titaniumValue: player.getTitaniumValue(),
    tags,
    tableau: player.tableau.asArray().map((card) => ({name: card.name, resources: card.resourceCount})),
    handSize: player.cardsInHand.length,
    passed: player.game.getPassedPlayers().includes(player.color),
    colonies: player.getColoniesCount(),
    fleetSize: player.colonies.getFleetSize(),
  };
}

/** Builds the compact view of `game` for `player`. */
export function observe(game: IGame, player: IPlayer): Observation {
  const seat = game.players.indexOf(player);
  const players = [...game.players.slice(seat), ...game.players.slice(0, seat)];
  return {
    generation: game.generation,
    phase: game.phase,
    temperature: game.getTemperature(),
    oxygen: game.getOxygenLevel(),
    oceans: game.board.getOceanSpaces().length,
    venus: game.getVenusScaleLevel(),
    deckSize: game.projectDeck.drawPile.length,
    players: players.map(publicPlayer),
    hand: player.cardsInHand.map((card) => card.name),
    preludes: player.preludeCardsInHand.map((card) => card.name),
    board: game.board.spaces.flatMap((space) => space.tile === undefined ? [] : [{
      space: space.id,
      tile: TileType[space.tile.tileType],
      owner: space.player?.color,
    }]),
    milestones: game.milestones.map((milestone) => ({
      name: milestone.name,
      claimedBy: game.claimedMilestones.find((c) => c.milestone === milestone)?.player.color,
    })),
    awards: game.awards.map((award) => ({
      name: award.name,
      fundedBy: game.fundedAwards.find((f) => f.award === award)?.player.color,
      scores: players.map((p) => award.getScore(p)),
    })),
    rulingParty: game.turmoil?.rulingParty.name,
  };
}
