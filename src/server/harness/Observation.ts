import {IGame} from '@/server/IGame';
import {IPlayer} from '@/server/IPlayer';
import {Color} from '@/common/Color';
import {Tag} from '@/common/cards/Tag';
import {TileType} from '@/common/TileType';
import {Units} from '@/common/Units';
import {SpaceBonus} from '@/common/boards/SpaceBonus';
import {SpaceType} from '@/common/boards/SpaceType';
import {InputResponse} from '@/common/inputs/InputResponse';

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

/** What a choice of one space offers: the space's kind, its placement bonuses and its neighbors. */
export type SpaceFacts = {
  type: string;
  bonus: Array<string>;
  adjacent: {
    ocean: number,
    greenery: number,
    city: number,
    otherTile: number,
    mine: number,
    opponents: number,
    emptyLand: number,
  };
};

/* Every space id named anywhere in `response`. */
function spaceIds(response: InputResponse | undefined, into: Set<string>): Set<string> {
  if (response === undefined) {
    return into;
  }
  if (response.type === 'space') {
    into.add(response.spaceId);
  } else if (response.type === 'or') {
    spaceIds(response.response, into);
  } else if (response.type === 'and' || response.type === 'initialCards') {
    response.responses.forEach((r) => spaceIds(r, into));
  }
  return into;
}

/** Describes, for `player`, every space the given responses name. */
export function describeSpaces(
  game: IGame, player: IPlayer, responses: ReadonlyArray<InputResponse | undefined>): Record<string, SpaceFacts> {
  const ids = new Set<string>();
  responses.forEach((response) => spaceIds(response, ids));
  const result: Record<string, SpaceFacts> = {};
  for (const id of ids) {
    const moon = game.moonData?.moon;
    const mars = game.board.spaces.find((s) => s.id === id);
    const board = mars !== undefined ? game.board : moon;
    const space = mars ?? moon?.spaces.find((s) => s.id === id);
    if (space === undefined || board === undefined) {
      continue;
    }
    const adjacent = {ocean: 0, greenery: 0, city: 0, otherTile: 0, mine: 0, opponents: 0, emptyLand: 0};
    for (const neighbor of board.getAdjacentSpaces(space)) {
      const tile = neighbor.tile?.tileType;
      if (tile === TileType.OCEAN) {
        adjacent.ocean++;
      } else if (tile === TileType.GREENERY) {
        adjacent.greenery++;
      } else if (tile === TileType.CITY || tile === TileType.CAPITAL) {
        adjacent.city++;
      } else if (tile !== undefined) {
        adjacent.otherTile++;
      } else if (neighbor.spaceType === SpaceType.LAND) {
        adjacent.emptyLand++;
      }
      if (neighbor.player === player) {
        adjacent.mine++;
      } else if (neighbor.player !== undefined) {
        adjacent.opponents++;
      }
    }
    result[id] = {type: space.spaceType, bonus: space.bonus.map((b) => SpaceBonus[b]), adjacent};
  }
  return result;
}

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
