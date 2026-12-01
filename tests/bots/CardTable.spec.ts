import {expect} from 'chai';
import {CardTable, PAD, UNKNOWN} from '@/server/bots/CardTable';

describe('CardTable', () => {
  it('reserves padding and unknown', () => {
    const table = new CardTable([{name: 'Asteroid'}, {name: 'Comet'}]);

    expect(table.id(undefined)).eq(PAD);
    expect(table.id('Nope')).eq(UNKNOWN);
    expect(table.id('Asteroid')).eq(2);
    expect(table.id('Comet')).eq(3);
    expect(table.size).eq(4);
  });
});
