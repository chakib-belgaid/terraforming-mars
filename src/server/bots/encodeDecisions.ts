import * as fs from 'fs';
import * as readline from 'readline';
import {CardTable} from './CardTable';
import {EncodableDecision, encodeDecision} from './Encoder';

/*
 * Encodes logged decisions with the TypeScript encoders, to compare them with ml/tmbot/encode.py.
 *
 *   npx tsx src/server/bots/encodeDecisions.ts CARDS.json < decisions.jsonl > encoded.jsonl
 *
 * Reads JSON lines holding a `decision`, as harness and self-play logs do, and skips other lines.
 * Writes one line per decision: each model input's `dims` and `data`. JSON nulls read as absent
 * keys, the way Python's `dict.get` treats them.
 */
async function main(): Promise<void> {
  const cardsPath = process.argv[2];
  if (cardsPath === undefined) {
    throw new Error('usage: encodeDecisions.ts CARDS.json < decisions.jsonl');
  }
  const cards = new CardTable(JSON.parse(fs.readFileSync(cardsPath, 'utf8')));
  const lines = readline.createInterface({input: process.stdin, terminal: false});
  for await (const line of lines) {
    if (line.trim() === '') {
      continue;
    }
    const message = JSON.parse(line, (_key, value) => value === null ? undefined : value);
    const decision: EncodableDecision | undefined = message?.decision;
    if (decision === undefined) {
      continue;
    }
    const inputs = encodeDecision(cards, decision);
    const out: Record<string, {dims: ReadonlyArray<number>, data: Array<number>}> = {};
    for (const [name, tensor] of Object.entries(inputs)) {
      out[name] = {dims: tensor.dims, data: Array.from(tensor.data)};
    }
    process.stdout.write(JSON.stringify(out) + '\n');
  }
}

if (require.main === module) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
