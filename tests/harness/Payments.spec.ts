import {expect} from 'chai';
import {Payment} from '@/common/inputs/Payment';
import {Units} from '@/common/Units';
import {buildPayment, buildPayments} from '@/server/harness/Payments';
import {testGame} from '../TestGame';
import {TestPlayer} from '../TestPlayer';

describe('Payments', () => {
  let player: TestPlayer;

  beforeEach(() => {
    [/* game */, player] = testGame(1);
  });

  it('spends steel before M€ by default', () => {
    player.megaCredits = 10;
    player.steel = 3;

    expect(buildPayment(player, 10, {steel: true})).deep.eq(Payment.of({steel: 3, megacredits: 4}));
  });

  it('keeps steel when paying M€ first', () => {
    player.megaCredits = 10;
    player.steel = 3;

    expect(buildPayment(player, 10, {steel: true}, Units.EMPTY, 'megacreditsFirst')).deep.eq(Payment.of({megacredits: 10}));
  });

  it('overpays with a resource when M€ run out', () => {
    player.megaCredits = 0;
    player.titanium = 2;

    expect(buildPayment(player, 4, {titanium: true})).deep.eq(Payment.of({titanium: 2}));
  });

  it('ignores resources the payment cannot use', () => {
    player.megaCredits = 2;
    player.steel = 10;

    expect(buildPayment(player, 5, {titanium: true})).is.undefined;
  });

  it('leaves reserved units alone', () => {
    player.megaCredits = 3;
    player.titanium = 2;

    expect(buildPayment(player, 6, {titanium: true}, Units.of({titanium: 1}))).deep.eq(Payment.of({titanium: 1, megacredits: 3}));
    expect(buildPayment(player, 7, {titanium: true}, Units.of({titanium: 1}))).is.undefined;
  });

  it('offers each distinct payment once', () => {
    player.megaCredits = 10;

    expect(buildPayments(player, 5, {})).deep.eq([Payment.of({megacredits: 5})]);
  });
});
