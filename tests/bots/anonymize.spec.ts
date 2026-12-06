import {expect} from 'chai';
import {anonymize} from '@/server/bots/anonymize';

describe('anonymize', () => {
  const kept = 'c0123456789abcdef0123';
  const withdrawn = 'cfedcba9876543210fedc';
  let next = 0;
  const randomId = (prefix: string) => `${prefix}${++next}`;

  function decision(gameId: string, color: string, contributor: string | undefined) {
    return JSON.stringify({type: 'decision', decision: {gameId, color, prompt: 'Pick'}, choice: 0, contributor});
  }

  it('keeps sharing contributors, hides game ids and gives each row a prefix-suffix id', () => {
    next = 0;
    const lines = [
      decision('g-real-1', 'red', kept),
      decision('g-real-1', 'red', kept),
      decision('g-real-1', 'blue', withdrawn),
      decision('g-real-2', 'red', undefined),
      JSON.stringify({type: 'result', result: {gameId: 'g-real-1', players: []}}),
      JSON.stringify({type: 'result', result: {gameId: 'g-real-2', players: []}}),
    ];

    const {lines: out, counts} = anonymize(lines, (id) => id === withdrawn, randomId);

    expect(counts).deep.eq({decisions: 2, skips: 0, results: 1, dropped: 3});
    const rows = out.map((line) => JSON.parse(line));
    expect(rows.map((row) => row.contributor)).deep.eq([`${kept}-s2`, `${kept}-s2`, undefined]);
    expect(rows.map((row) => row.decision?.gameId ?? row.result?.gameId)).deep.eq(['g1', 'g1', 'g1']);
    expect(out.join('\n')).not.contains('g-real');
  });

  it('drops every line of games that recorded an undo', () => {
    next = 0;
    const lines = [
      decision('g-undone', 'red', kept),
      JSON.stringify({type: 'undo', gameId: 'g-undone'}),
      JSON.stringify({type: 'result', result: {gameId: 'g-undone', players: []}}),
      decision('g-clean', 'red', kept),
      JSON.stringify({type: 'result', result: {gameId: 'g-clean', players: []}}),
    ];

    const {lines: out, counts} = anonymize(lines, () => false, randomId);

    expect(counts).deep.eq({decisions: 1, skips: 0, results: 1, dropped: 3});
    expect(out.join('\n')).not.contains('g-undone');
  });
});
