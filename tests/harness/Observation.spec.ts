import {expect} from 'chai';
import {TileType} from '@/common/TileType';
import {SpaceType} from '@/common/boards/SpaceType';
import {describeSpaces, observe} from '@/server/harness/Observation';
import {testGame} from '../TestGame';

describe('Observation', () => {
  it('summarizes open city/greenery opportunities and city VP standings in mapSummary', () => {
    const [game, p1, p2] = testGame(2);
    const land = game.board.getAvailableSpacesOnLand(p1);
    // Pick a central land space with at least 3 empty land neighbors.
    const citySpot = land.find((s) =>
      game.board.getAdjacentSpaces(s).filter((a) => a.spaceType === SpaceType.LAND && a.tile === undefined).length >= 4,
    );
    if (citySpot === undefined) {
      throw new Error('no suitable central space');
    }
    const adjLand = game.board.getAdjacentSpaces(citySpot).filter((a) => a.spaceType === SpaceType.LAND);

    // Place two greeneries next to `citySpot` (making `citySpot` a 2-greenery legal city spot)
    // and place an opponent city away from `citySpot` with one greenery beside it.
    game.simpleAddTile(p1, adjLand[0], {tileType: TileType.GREENERY});
    game.simpleAddTile(p1, adjLand[1], {tileType: TileType.GREENERY});

    const oppCity = land.find((s) =>
      s.id !== citySpot.id &&
      !adjLand.includes(s) &&
      !game.board.getAdjacentSpaces(s).some((a) => a.id === citySpot.id || adjLand.includes(a)) &&
      game.board.getAdjacentSpaces(s).some((a) => a.spaceType === SpaceType.LAND && a.tile === undefined),
    );
    if (oppCity === undefined) {
      throw new Error('no suitable opponent city spot');
    }
    game.simpleAddTile(p2, oppCity, {tileType: TileType.CITY});
    const oppAdj = game.board.getAdjacentSpaces(oppCity).find((a) => a.spaceType === SpaceType.LAND && a.tile === undefined)!;
    game.simpleAddTile(p2, oppAdj, {tileType: TileType.GREENERY});

    const beforeCity = observe(game, p1).mapSummary!;
    expect(beforeCity.totalLand).greaterThan(40);
    expect(beforeCity.emptyLand).lessThan(beforeCity.totalLand);
    expect(beforeCity.legalCityCount).greaterThan(0);
    expect(beforeCity.bestCityAdjGreenery).greaterThanOrEqual(2);
    expect(beforeCity.citySpots2PlusGreenery).greaterThanOrEqual(1);
    expect(beforeCity.myCityVp).eq(0);
    expect(beforeCity.bestOppCityVp).eq(1);
    expect(beforeCity.openSlotsOppCities).greaterThan(0);

    // Now place p1's city on `citySpot`: myCityVp becomes 2 and bestGreeneryNetCityVp becomes >= 1.
    game.simpleAddTile(p1, citySpot, {tileType: TileType.CITY});
    const afterCity = observe(game, p1).mapSummary!;
    expect(afterCity.myCityVp).eq(2);
    expect(afterCity.openSlotsMyCities).greaterThan(0);
    expect(afterCity.bestGreeneryNetCityVp).greaterThanOrEqual(1);
  });

  it('computes 2-hop city-legality, blocking, and city-triangle geometry in describeSpaces', () => {
    const [game, p1, p2] = testGame(2);
    const board = game.board;
    // Find a space `center` with at least 2 empty land neighbors and a strictly 2-hop land space `tri`.
    const center = board.getAvailableSpacesOnLand(p1).find((s) => {
      const n1 = board.getAdjacentSpaces(s);
      const n1Ids = new Set(n1.map((a) => a.id));
      const emptyN1 = n1.filter((a) => board.canPlaceTile(a));
      const hop2Land = emptyN1.flatMap((a) => board.getAdjacentSpaces(a))
        .filter((b) => b.id !== s.id && !n1Ids.has(b.id) && board.canPlaceTile(b));
      return emptyN1.length >= 4 && hop2Land.length >= 2;
    });
    if (center === undefined) {
      throw new Error('no suitable board geometry');
    }

    const n1 = board.getAdjacentSpaces(center);
    const n1Ids = new Set(n1.map((a) => a.id));
    const emptyN1 = n1.filter((a) => board.canPlaceTile(a));
    // Place p1's city at a strictly 2-hop land space (city triangle with `center`)
    // and p2's city at another 2-hop land space.
    const hop2Unique = Array.from(new Map(
      emptyN1.flatMap((a) => board.getAdjacentSpaces(a))
        .filter((b) => b.id !== center.id && !n1Ids.has(b.id) && board.canPlaceTile(b))
        .map((b) => [b.id, b]),
    ).values());
    const myTriCity = hop2Unique[0];
    const oppTriCity = hop2Unique.find((b) => b.id !== myTriCity.id && !board.getAdjacentSpaces(myTriCity).includes(b))!;
    game.simpleAddTile(p1, myTriCity, {tileType: TileType.CITY});
    game.simpleAddTile(p2, oppTriCity, {tileType: TileType.CITY});

    // Neighbor of `center` that IS adjacent to `myTriCity` is blocked from city placement by p1's city.
    const blockedByMyCity = emptyN1.find((a) => board.getAdjacentSpaces(a).some((x) => x.id === myTriCity.id))!;

    // Pick one empty neighbor of `center` that is NOT adjacent to either city, and surround it with 2 greeneries
    // (avoiding `center` and `blockedByMyCity`) so it becomes a high-VP legal city spot adjacent to `center`.
    const highVpSpot = emptyN1.find((a) =>
      a.id !== blockedByMyCity.id &&
      !board.getAdjacentSpaces(a).some((x) => x.id === myTriCity.id || x.id === oppTriCity.id) &&
      board.getAdjacentSpaces(a).filter((x) => x.id !== center.id && x.id !== blockedByMyCity.id && board.canPlaceTile(x)).length >= 2,
    );
    if (highVpSpot === undefined) {
      throw new Error('no suitable high-VP spot');
    }
    const gSpots = board.getAdjacentSpaces(highVpSpot)
      .filter((x) => x.id !== center.id && x.id !== blockedByMyCity.id && board.canPlaceTile(x))
      .slice(0, 2);
    game.simpleAddTile(p1, gSpots[0], {tileType: TileType.GREENERY});
    game.simpleAddTile(p1, gSpots[1], {tileType: TileType.GREENERY});

    const described = describeSpaces(game, p1, [
      {type: 'space', spaceId: center.id},
      {type: 'space', spaceId: blockedByMyCity.id},
    ]);

    const centerHop = described[center.id].twoHop!;
    expect(centerHop.isLegalCity).eq(1);
    expect(centerHop.adjLegalCitySpots).greaterThanOrEqual(1);
    expect(centerHop.adjBlockedHighVpCitySpots).greaterThanOrEqual(1);
    expect(centerHop.adjCityBlockedByMine).greaterThanOrEqual(1);
    expect(centerHop.twoHopMyCity).eq(1);
    expect(centerHop.twoHopOppCity).eq(1);

    // `blockedByMyCity` is adjacent to `myTriCity`, so it is NOT a legal city spot.
    expect(described[blockedByMyCity.id].twoHop!.isLegalCity).eq(0);
  });
});
