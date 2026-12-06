import * as crypto from 'crypto';
import * as fs from 'fs';
import * as path from 'path';
import {parseArgs} from 'util';
import {ExportCounts, anonymize} from './anonymize';

const USAGE = `Writes the recorded decisions of players who share, fit to publish.

Usage: npx tsx src/server/bots/exportRecords.ts [options]

  --records FILE  Recorded lines (default $TMBOT_RECORD or db/human-decisions.jsonl)
  --consent FILE  Sharing choices (default $TMBOT_CONSENT_FILE or db/tmbot-consent.json; must exist)
  --out FILE      Where to write the export (required)

Rows of withdrawn contributors are left out. Game ids become random ids, and each row's
contributor becomes "PREFIX-SUFFIX": the player's contributor id and a random seat id.`;

/** Reads the withdrawn contributor list from `consentFile`, failing if the registry is missing or invalid. */
export function readWithdrawn(consentFile: string): Set<string> {
  if (!fs.existsSync(consentFile)) {
    throw new Error(`Consent file not found: ${consentFile}. Refusing to export without the withdrawal registry.`);
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(fs.readFileSync(consentFile, 'utf8'));
  } catch (err) {
    throw new Error(`Cannot parse consent file ${consentFile}: ${err instanceof Error ? err.message : String(err)}`);
  }
  if (parsed === null || typeof parsed !== 'object' || !Array.isArray((parsed as {withdrawn?: unknown}).withdrawn)) {
    throw new Error(`Invalid consent file ${consentFile}: expected JSON object with a "withdrawn" array.`);
  }
  const withdrawn = (parsed as {withdrawn: Array<unknown>}).withdrawn;
  if (!withdrawn.every((id): id is string => typeof id === 'string')) {
    throw new Error(`Invalid consent file ${consentFile}: "withdrawn" entries must be strings.`);
  }
  return new Set(withdrawn);
}

/** Exports anonymized records from `recordsFile` using `consentFile` to `outFile`. */
export function exportRecordedFile(recordsFile: string, consentFile: string, outFile: string): ExportCounts {
  const withdrawn = readWithdrawn(consentFile);
  const lines = fs.readFileSync(recordsFile, 'utf8').split('\n');
  const result = anonymize(lines, (id) => withdrawn.has(id), (prefix) => prefix + crypto.randomBytes(8).toString('hex'));
  fs.writeFileSync(outFile, result.lines.map((line) => line + '\n').join(''));
  return result.counts;
}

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
  try {
    const {decisions, skips, results, dropped} = exportRecordedFile(values.records, values.consent, values.out);
    console.error(`wrote ${decisions} decisions, ${skips} skips and ${results} results to ${values.out}; left out ${dropped} lines`);
  } catch (err) {
    console.error(err instanceof Error ? err.message : String(err));
    process.exitCode = 1;
  }
}

if (require.main === module) {
  main();
}
