import {expect} from 'chai';
import {range} from '@/common/utils/utils';
import {ExpansionMix} from '@/server/harness/ExpansionMix';

describe('ExpansionMix', () => {
  it('turns on the listed expansions in every game', () => {
    const mix = ExpansionMix.parse('corpera, prelude');

    for (const seed of range(50)) {
      const expansions = mix.forSeed(seed);
      expect(expansions.corpera).is.true;
      expect(expansions.prelude).is.true;
      expect(expansions.venus).is.false;
    }
  });

  it('turns on each optional expansion in about half the games', () => {
    const mix = ExpansionMix.parse('corpera,venus?,colonies?');
    const games = range(1200).map((seed) => mix.forSeed(seed));

    expect(games.every((expansions) => expansions.corpera)).is.true;
    expect(games.filter((expansions) => expansions.venus).length).within(500, 700);
    expect(games.filter((expansions) => expansions.colonies).length).within(500, 700);
    const pairs = new Set(games.map((expansions) => `${expansions.venus},${expansions.colonies}`));
    expect(pairs.size).eq(4);
  });

  it('mixes expansions independently of the board', () => {
    const mix = ExpansionMix.parse('venus?');
    const onOneBoard = range(100).map((n) => mix.forSeed(n * 12).venus);

    expect(onOneBoard).includes(true);
    expect(onOneBoard).includes(false);
  });

  it('gives a seed the same expansions every time', () => {
    const mix = ExpansionMix.parse('corpera,venus?,colonies?,turmoil?');

    expect(mix.forSeed(1234567)).deep.eq(ExpansionMix.parse('corpera,venus?,colonies?,turmoil?').forSeed(1234567));
  });

  it('rejects an unknown expansion', () => {
    expect(() => ExpansionMix.parse('corpera,venuss?')).to.throw(/Unknown expansion venuss/);
  });
});
