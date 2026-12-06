import {expect} from 'chai';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import {exportRecordedFile, readWithdrawn} from '@/server/bots/exportRecords';

describe('exportRecords', () => {
  const kept = 'c0123456789abcdef0123';
  const withdrawn = 'cfedcba9876543210fedc';

  it('refuses to export when the consent registry file does not exist', () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'tmbot-export-missing-'));
    const records = path.join(dir, 'human-decisions.jsonl');
    const consent = path.join(dir, 'missing-consent.json');
    const out = path.join(dir, 'export.jsonl');
    fs.writeFileSync(records, JSON.stringify({type: 'decision', decision: {gameId: 'g1', color: 'red'}, choice: 0, contributor: kept}) + '\n');

    expect(() => exportRecordedFile(records, consent, out)).to.throw(/Consent file not found/);
    expect(fs.existsSync(out)).is.false;
  });

  it('refuses invalid consent files without a withdrawn array', () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'tmbot-export-bad-'));
    const consent = path.join(dir, 'bad-consent.json');
    fs.writeFileSync(consent, JSON.stringify({seats: {}}));

    expect(() => readWithdrawn(consent)).to.throw(/withdrawn/);
  });

  it('exports kept rows and excludes withdrawn contributors using the consent registry', () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'tmbot-export-ok-'));
    const records = path.join(dir, 'human-decisions.jsonl');
    const consent = path.join(dir, 'tmbot-consent.json');
    const out = path.join(dir, 'export.jsonl');
    fs.writeFileSync(consent, JSON.stringify({seats: {}, withdrawn: [withdrawn]}));
    fs.writeFileSync(records, [
      JSON.stringify({type: 'decision', decision: {gameId: 'g1', color: 'red'}, choice: 0, contributor: kept}),
      JSON.stringify({type: 'decision', decision: {gameId: 'g1', color: 'blue'}, choice: 0, contributor: withdrawn}),
      JSON.stringify({type: 'result', result: {gameId: 'g1', players: []}}),
    ].join('\n') + '\n');

    const counts = exportRecordedFile(records, consent, out);
    expect(counts).deep.eq({decisions: 1, skips: 0, results: 1, dropped: 1});
    const written = fs.readFileSync(out, 'utf8');
    expect(written).contains(kept);
    expect(written).not.contains(withdrawn);
  });
});
