import {IGame} from '@/server/IGame';
import {IPlayer} from '@/server/IPlayer';
import {Board} from '@/server/boards/Board';
import {Space} from '@/server/boards/Space';
import {Delegate} from '@/server/turmoil/Turmoil';
import {Color} from '@/common/Color';
import {CardResource} from '@/common/CardResource';
import {CardType} from '@/common/cards/CardType';
import {Tag} from '@/common/cards/Tag';
import {TileType} from '@/common/TileType';
import {Units} from '@/common/Units';
import {SpaceBonus} from '@/common/boards/SpaceBonus';
import {SpaceType} from '@/common/boards/SpaceType';
import {InputResponse} from '@/common/inputs/InputResponse';
import {asArray} from '@/common/utils/utils';

/** A card in play, the resources on it, and whether its action has been used this generation. */
export type TableauCard = {name: string, resources: number, tapped?: boolean};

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
  cardDiscount?: number;
  engineCards?: number;
  animalTargets?: number;
  microbeTargets?: number;
  floaterTargets?: number;
};

/** One occupied board space. */
export type BoardTile = {space: string, tile: string, owner: Color | undefined, x?: number, y?: number};

/** One colony tile in play. */
export type ColonyObservation = {
  name: string;
  track: number;
  traded: boolean;
  owners: Array<Color>;
};

/** One Turmoil party's delegate standing in observer-relative player order. */
export type TurmoilPartyObservation = {
  name: string;
  leader: Color | 'NEUTRAL' | undefined;
  delegates: Array<number>;
  neutralDelegates: number;
};

/** Public Turmoil state plus the observing player's influence and free-delegate status. */
export type TurmoilObservation = {
  dominantParty: string;
  chairman: Color | 'NEUTRAL' | undefined;
  influence: number;
  lobbyAvailable: boolean;
  parties: Array<TurmoilPartyObservation>;
};

/** Public board summary of open city/greenery opportunities and current city VP standings. */
export type MapSummary = {
  emptyLand: number;
  totalLand: number;
  legalCityCount: number;
  bestCityAdjGreenery: number;
  citySpots2PlusGreenery: number;
  bestCityAdjEmpty: number;
  bestCityAdjOcean: number;
  openSlotsMyCities: number;
  openSlotsOppCities: number;
  bestGreeneryNetCityVp: number;
  myCityVp: number;
  bestOppCityVp: number;
};

/**
 * A compact view of the game for one player, holding only what that player may know.
 *
 * Opponents' hands appear only as their sizes. Meant for training data, where the web client's
 * full view is far too large.
 */
export type Observation = {
  generation: number;
  phase: string;
  boardName?: string;
  temperature: number;
  oxygen: number;
  oceans: number;
  venus: number;
  maxTemperature?: number;
  maxOxygen?: number;
  maxOceans?: number;
  maxVenus?: number;
  deckSize: number;
  actionsTaken?: number;
  firstPlayer?: Color;
  expansions?: Array<string>;
  milestoneClaimedCount?: number;
  awardFundedCount?: number;
  awardFundingCost?: number;
  /** The player observing, then the others in seat order after them. */
  players: Array<PublicPlayer>;
  hand: Array<string>;
  preludes: Array<string>;
  board: Array<BoardTile>;
  mapSummary?: MapSummary;
  milestones: Array<{name: string, claimedBy: Color | undefined, scores?: Array<number>, canClaim?: boolean}>;
  awards: Array<{name: string, fundedBy: Color | undefined, scores: Array<number>}>;
  colonies?: Array<ColonyObservation>;
  turmoil?: TurmoilObservation;
  rulingParty: string | undefined;
};

/** 2-hop city-legality, blocking, and city-triangle geometry around one candidate space. */
export type SpaceTwoHop = {
  isLegalCity: 0 | 1;
  adjLegalCitySpots: number;
  adjBlockedHighVpCitySpots: number;
  adjCityBlockedByMine: number;
  twoHopMyCity: number;
  twoHopOppCity: number;
  twoHopGreenery: number;
};

/** What a choice of one space offers: the space's kind, coordinates, placement bonuses and neighbors. */
export type SpaceFacts = {
  type: string;
  bonus: Array<string>;
  x?: number;
  y?: number;
  adjacent: {
    ocean: number,
    greenery: number,
    city: number,
    otherTile: number,
    mine: number,
    opponents: number,
    emptyLand: number,
    myGreenery?: number,
    oppGreenery?: number,
    myCity?: number,
    oppCity?: number,
  };
  twoHop?: SpaceTwoHop;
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

function isLegalCitySpot(board: Board, cand: Space): boolean {
  if (!board.canPlaceTile(cand)) {
    return false;
  }
  return !board.getAdjacentSpaces(cand).some((adj) => Board.isCitySpace(adj));
}

/** Summarizes open city/greenery opportunities and current city VP standings on Mars for `player`. */
export function computeMapSummary(game: IGame, player: IPlayer): MapSummary {
  const board = game.board;
  const landSpaces = board.getAvailableSpacesOnLand(player);
  const legalCitySpaces = board.getAvailableSpacesForCity(player, undefined, landSpaces);
  const legalGreenerySpaces = board.getAvailableSpacesForGreenery(player);

  let emptyLand = 0;
  let totalLand = 0;
  let openSlotsMyCities = 0;
  let openSlotsOppCities = 0;
  let myCityVp = 0;
  const oppCityVpByPlayer = new Map<IPlayer, number>();

  for (const space of board.spaces) {
    if (space.spaceType === SpaceType.LAND) {
      totalLand++;
      if (space.tile === undefined && space.cube === undefined) {
        emptyLand++;
      }
    }
    if (Board.isCitySpace(space)) {
      let adjGreenery = 0;
      let adjEmpty = 0;
      for (const adj of board.getAdjacentSpaces(space)) {
        if (Board.isGreenerySpace(adj)) {
          adjGreenery++;
        } else if (board.canPlaceTile(adj)) {
          adjEmpty++;
        }
      }
      if (space.player === player) {
        myCityVp += adjGreenery;
        openSlotsMyCities += adjEmpty;
      } else if (space.player !== undefined) {
        oppCityVpByPlayer.set(space.player, (oppCityVpByPlayer.get(space.player) ?? 0) + adjGreenery);
        openSlotsOppCities += adjEmpty;
      }
    }
  }

  let bestOppCityVp = 0;
  for (const vp of oppCityVpByPlayer.values()) {
    if (vp > bestOppCityVp) {
      bestOppCityVp = vp;
    }
  }

  let bestCityAdjGreenery = 0;
  let citySpots2PlusGreenery = 0;
  let bestCityAdjEmpty = 0;
  let bestCityAdjOcean = 0;
  for (const space of legalCitySpaces) {
    let adjGreenery = 0;
    let adjEmpty = 0;
    let adjOcean = 0;
    for (const adj of board.getAdjacentSpaces(space)) {
      if (Board.isGreenerySpace(adj)) {
        adjGreenery++;
      }
      if (Board.isOceanSpace(adj)) {
        adjOcean++;
      }
      if (board.canPlaceTile(adj)) {
        adjEmpty++;
      }
    }
    if (adjGreenery > bestCityAdjGreenery) {
      bestCityAdjGreenery = adjGreenery;
    }
    if (adjGreenery >= 2) {
      citySpots2PlusGreenery++;
    }
    if (adjEmpty > bestCityAdjEmpty) {
      bestCityAdjEmpty = adjEmpty;
    }
    if (adjOcean > bestCityAdjOcean) {
      bestCityAdjOcean = adjOcean;
    }
  }

  let bestGreeneryNetCityVp = 0;
  if (legalGreenerySpaces.length > 0) {
    bestGreeneryNetCityVp = -Infinity;
    for (const space of legalGreenerySpaces) {
      let net = 0;
      for (const adj of board.getAdjacentSpaces(space)) {
        if (Board.isCitySpace(adj)) {
          if (adj.player === player) {
            net++;
          } else if (adj.player !== undefined) {
            net--;
          }
        }
      }
      if (net > bestGreeneryNetCityVp) {
        bestGreeneryNetCityVp = net;
      }
    }
  }

  return {
    emptyLand,
    totalLand,
    legalCityCount: legalCitySpaces.length,
    bestCityAdjGreenery,
    citySpots2PlusGreenery,
    bestCityAdjEmpty,
    bestCityAdjOcean,
    openSlotsMyCities,
    openSlotsOppCities,
    bestGreeneryNetCityVp,
    myCityVp,
    bestOppCityVp,
  };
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
    const adjacent = {
      ocean: 0, greenery: 0, city: 0, otherTile: 0, mine: 0, opponents: 0, emptyLand: 0,
      myGreenery: 0, oppGreenery: 0, myCity: 0, oppCity: 0,
    };
    const n1 = board.getAdjacentSpaces(space);
    const n1Ids = new Set<string>(n1.map((s) => s.id));
    const n2 = new Map<string, Space>();
    let adjLegalCitySpots = 0;
    let adjBlockedHighVpCitySpots = 0;
    let adjCityBlockedByMine = 0;

    for (const neighbor of n1) {
      const tile = neighbor.tile?.tileType;
      const isMine = neighbor.player === player;
      const isOpp = neighbor.player !== undefined && !isMine;
      if (tile === TileType.OCEAN) {
        adjacent.ocean++;
      } else if (tile === TileType.GREENERY) {
        adjacent.greenery++;
        if (isMine) {
          adjacent.myGreenery++;
        } else if (isOpp) {
          adjacent.oppGreenery++;
        }
      } else if (tile === TileType.CITY || tile === TileType.CAPITAL) {
        adjacent.city++;
        if (isMine) {
          adjacent.myCity++;
        } else if (isOpp) {
          adjacent.oppCity++;
        }
      } else if (tile !== undefined) {
        adjacent.otherTile++;
      } else if (neighbor.spaceType === SpaceType.LAND) {
        adjacent.emptyLand++;
      }
      if (isMine) {
        adjacent.mine++;
      } else if (isOpp) {
        adjacent.opponents++;
      }

      const neighborAdj = board.getAdjacentSpaces(neighbor);
      for (const hop2 of neighborAdj) {
        if (hop2.id !== space.id && !n1Ids.has(hop2.id)) {
          n2.set(hop2.id, hop2);
        }
      }

      if (board.canPlaceTile(neighbor)) {
        let hasCity = false;
        let hasMyCity = false;
        let adjGreeneries = 0;
        for (const hop2 of neighborAdj) {
          if (Board.isCitySpace(hop2)) {
            hasCity = true;
            if (hop2.player === player) {
              hasMyCity = true;
            }
          } else if (Board.isGreenerySpace(hop2)) {
            adjGreeneries++;
          }
        }
        if (!hasCity) {
          adjLegalCitySpots++;
          if (adjGreeneries >= 2) {
            adjBlockedHighVpCitySpots++;
          }
        } else if (hasMyCity) {
          adjCityBlockedByMine++;
        }
      }
    }

    let twoHopMyCity = 0;
    let twoHopOppCity = 0;
    let twoHopGreenery = 0;
    for (const hop2 of n2.values()) {
      if (Board.isCitySpace(hop2)) {
        if (hop2.player === player) {
          twoHopMyCity++;
        } else if (hop2.player !== undefined) {
          twoHopOppCity++;
        }
      } else if (Board.isGreenerySpace(hop2)) {
        twoHopGreenery++;
      }
    }

    const twoHop: SpaceTwoHop = {
      isLegalCity: isLegalCitySpot(board, space) ? 1 : 0,
      adjLegalCitySpots,
      adjBlockedHighVpCitySpots,
      adjCityBlockedByMine,
      twoHopMyCity,
      twoHopOppCity,
      twoHopGreenery,
    };
    result[id] = {type: space.spaceType, bonus: space.bonus.map((b) => SpaceBonus[b]), x: space.x, y: space.y, adjacent, twoHop};
  }
  return result;
}

function delegateColor(delegate: Delegate | undefined): Color | 'NEUTRAL' | undefined {
  if (delegate === undefined || delegate === 'NEUTRAL') {
    return delegate;
  }
  return delegate.color;
}

function activeExpansions(game: IGame): Array<string> {
  const exp = game.gameOptions.expansions;
  const active: Array<string> = [];
  for (const key of ['corpera', 'prelude', 'prelude2', 'venus', 'colonies', 'turmoil', 'promo'] as const) {
    if (exp[key]) {
      active.push(key);
    }
  }
  if (game.gameOptions.draftVariant) {
    active.push('draft');
  }
  return active;
}

function publicPlayer(player: IPlayer): PublicPlayer {
  const tags: Partial<Record<Tag, number>> = {};
  for (const [tag, count] of Object.entries(player.tags.countAllTags()) as Array<[Tag, number]>) {
    if (count > 0) {
      tags[tag] = count;
    }
  }
  const tableauCards = player.tableau.asArray();
  let cardDiscount = 0;
  let engineCards = 0;
  let animalTargets = 0;
  let microbeTargets = 0;
  let floaterTargets = 0;
  for (const card of tableauCards) {
    if (card.cardDiscount !== undefined) {
      for (const d of asArray(card.cardDiscount)) {
        if (d.tag === undefined) {
          cardDiscount += d.amount;
        }
      }
    }
    if (card.type === CardType.ACTIVE) {
      engineCards++;
    }
    if (card.resourceType === CardResource.ANIMAL) {
      animalTargets++;
    } else if (card.resourceType === CardResource.MICROBE) {
      microbeTargets++;
    } else if (card.resourceType === CardResource.FLOATER) {
      floaterTargets++;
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
    tableau: tableauCards.map((card) => ({
      name: card.name,
      resources: card.resourceCount,
      tapped: player.actionsThisGeneration.has(card.name),
    })),
    handSize: player.cardsInHand.length,
    passed: player.game.getPassedPlayers().includes(player.color),
    colonies: player.getColoniesCount(),
    fleetSize: player.colonies.getFleetSize(),
    cardDiscount,
    engineCards,
    animalTargets,
    microbeTargets,
    floaterTargets,
  };
}

/** Builds the compact view of `game` for `player`. */
export function observe(game: IGame, player: IPlayer): Observation {
  const seat = game.players.indexOf(player);
  const players = [...game.players.slice(seat), ...game.players.slice(0, seat)];
  const colorById = new Map(game.players.map((p) => [p.id, p.color]));
  const turmoil = game.turmoil;
  return {
    generation: game.generation,
    phase: game.phase,
    boardName: game.gameOptions.boardName,
    temperature: game.getTemperature(),
    oxygen: game.getOxygenLevel(),
    oceans: game.board.getOceanSpaces().length,
    venus: game.getVenusScaleLevel(),
    maxTemperature: game.max.temperature,
    maxOxygen: game.max.oxygen,
    maxOceans: game.max.oceans,
    maxVenus: game.max.venus,
    deckSize: game.projectDeck.drawPile.length,
    actionsTaken: player.actionsTakenThisRound,
    firstPlayer: game.first.color,
    expansions: activeExpansions(game),
    milestoneClaimedCount: game.claimedMilestones.length,
    awardFundedCount: game.fundedAwards.length,
    awardFundingCost: game.getAwardFundingCost(),
    players: players.map(publicPlayer),
    hand: player.cardsInHand.map((card) => card.name),
    preludes: player.preludeCardsInHand.map((card) => card.name),
    board: game.board.spaces.flatMap((space) => space.tile === undefined ? [] : [{
      space: space.id,
      tile: TileType[space.tile.tileType],
      owner: space.player?.color,
      x: space.x,
      y: space.y,
    }]),
    mapSummary: computeMapSummary(game, player),
    milestones: game.milestones.map((milestone) => ({
      name: milestone.name,
      claimedBy: game.claimedMilestones.find((c) => c.milestone === milestone)?.player.color,
      scores: players.map((p) => milestone.getScore(p)),
      canClaim: milestone.canClaim(player),
    })),
    awards: game.awards.map((award) => ({
      name: award.name,
      fundedBy: game.fundedAwards.find((f) => f.award === award)?.player.color,
      scores: players.map((p) => award.getScore(p)),
    })),
    colonies: game.colonies.map((colony) => ({
      name: colony.name,
      track: colony.trackPosition,
      traded: colony.visitors.length > 0,
      owners: colony.colonies.flatMap((id) => {
        const c = colorById.get(id);
        return c === undefined ? [] : [c];
      }),
    })),
    turmoil: turmoil === undefined ? undefined : {
      dominantParty: turmoil.dominantParty.name,
      chairman: delegateColor(turmoil.chairman),
      influence: turmoil.getInfluence(player),
      lobbyAvailable: !turmoil.usedFreeDelegateAction.has(player) && turmoil.delegateReserve.has(player),
      parties: turmoil.parties.map((party) => ({
        name: party.name,
        leader: delegateColor(party.partyLeader),
        delegates: players.map((p) => party.delegates.get(p)),
        neutralDelegates: party.delegates.get('NEUTRAL'),
      })),
    },
    rulingParty: turmoil?.rulingParty.name,
  };
}
