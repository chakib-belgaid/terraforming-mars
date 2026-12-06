import * as crypto from 'crypto';
import * as fs from 'fs';
import * as path from 'path';
import {parseArgs} from 'util';
import {anonymize} from './anonymize';

const USAGE = `Writes the recorded decisions of players who share, fit to publish.

Usage: npx tsx src/server/bots/exportRecords.ts [options]

  --records FILE  Recorded lines (default $TMBOT_RECORD or db/human-decisions.jsonl)
  --consent FILE  Sharing choices (default $TMBOT_CONSENT_FILE or db/tmbot-consent.json)
  --out FILE      Where to write the export (required)

Rows of withdrawn contributors are left out. Game ids become random ids, and each row's
contributor becomes "PREFIX-SUFFIX": the player's contributor id and a random seat id.`;

function main(): void {
  const {values} = parseArgs({
    options: {
      records: {type: 'string', default: process.env.TMBOT_RECORD || path.join('db', 'human-decisions.jsonl')},
      consent: {type: 'string', default: process.env.TMBOT_CONSENT_FILE ?? path.join('db', 'tmbot-consent.json')},
      out: {type: 'string'},
      help: {type: 'boolean', default: false},
    },
  });
  if (values.help || values.out === undefined) {
    console.error(USAGE);
    process.exitCode = values.help ? 0 : 1;
    return;
  }
  const consent = fs.existsSync(values.consent) ? JSON.parse(fs.readFileSync(values.consent, 'utf8')) as {withdrawn?: Array<string>} : {};
  const withdrawn = new Set(consent.withdrawn ?? []);
  const lines = fs.readFileSync(values.records, 'utf8').split('\n');
  const result = anonymize(lines, (id) => withdrawn.has(id), (prefix) => prefix + crypto.randomBytes(8).toString('hex'));
  fs.writeFileSync(values.out, result.lines.map((line) => line + '\n').join(''));
  const {decisions, skips, results, dropped} = result.counts;
  console.error(`wrote ${decisions} decisions, ${skips} skips and ${results} results to ${values.out}; left out ${dropped} lines`);
}

main();
