import {expect} from 'chai';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import {Consent} from '@/server/bots/Consent';
import {testGame} from '../TestGame';

describe('Consent', () => {
  const first = 'c0123456789abcdef0123';
  const second = 'cfedcba9876543210fedc';

  it('applies the host default until the player decides', () => {
    const [, player] = testGame(1);
    const consent = new Consent(true);
    consent.update(player, first, undefined);

    expect(consent.decided(player)).is.false;
    expect(consent.shares(player)).is.true;

    consent.update(player, undefined, false);
    expect(consent.decided(player)).is.true;
    expect(consent.shares(player)).is.false;
  });

  it('requires explicit opt-in even in Train AI games when defaultShare is off', () => {
    const [, player] = testGame(1, {trainAi: true});
    const consent = new Consent(false);
    consent.update(player, first, undefined);

    expect(consent.decided(player)).is.false;
    expect(consent.shares(player)).is.false;

    consent.update(player, first, true);
    expect(consent.decided(player)).is.true;
    expect(consent.shares(player)).is.true;
  });

  it('withdraws a contributor for good, and lets a new id share', () => {
    const [, player] = testGame(1);
    const consent = new Consent(false);
    consent.update(player, first, true);
    consent.update(player, undefined, false);

    expect(consent.isWithdrawn(first)).is.true;
    expect(consent.contributor(player)).is.undefined;

    consent.update(player, first, true);
    expect(consent.shares(player), 'a withdrawn id').is.false;
    consent.update(player, second, true);
    expect(consent.shares(player)).is.true;
  });

  it('remembers choices across restarts', () => {
    const [, player] = testGame(1);
    const file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'tmbot-consent-')), 'consent.json');
    const consent = new Consent(false, file);
    consent.update(player, first, true);
    consent.update(player, undefined, false);
    consent.update(player, second, true);

    const reloaded = new Consent(false, file);
    expect(reloaded.contributor(player)).eq(second);
    expect(reloaded.shares(player)).is.true;
    expect(reloaded.isWithdrawn(first)).is.true;
  });

  it('propagates persistence errors and leaves in-memory state unchanged', () => {
    const [, player] = testGame(1);
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'tmbot-consent-err-'));
    // Pointing the consent file at an existing directory guarantees atomic rename fails.
    const consent = new Consent(false, dir);

    expect(() => consent.update(player, first, true)).to.throw();
    expect(consent.shares(player)).is.false;
    expect(consent.contributor(player)).is.undefined;
    expect(consent.decided(player)).is.false;
  });
});
