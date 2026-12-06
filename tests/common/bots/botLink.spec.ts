import {expect} from 'chai';
import {parseBotLink} from '@/common/bots/botLink';

describe('botLink', () => {
  it('parses full and relative player links and bare player ids', () => {
    expect(parseBotLink('http://localhost:8080/player?id=p1234abcd')).deep.eq({
      kind: 'player',
      id: 'p1234abcd',
      host: 'localhost:8080',
    });
    expect(parseBotLink('https://mars.example/the-end?id=p99&noredirect')).deep.eq({
      kind: 'player',
      id: 'p99',
      host: 'mars.example',
    });
    expect(parseBotLink('player?id=p-seat-1')).deep.eq({
      kind: 'player',
      id: 'p-seat-1',
    });
    expect(parseBotLink('  p1234abcd  ')).deep.eq({
      kind: 'player',
      id: 'p1234abcd',
    });
  });

  it('parses full and relative game links and bare game ids', () => {
    expect(parseBotLink('http://localhost:8080/game?id=g1234abcd')).deep.eq({
      kind: 'game',
      id: 'g1234abcd',
      host: 'localhost:8080',
    });
    expect(parseBotLink('/game?id=g-run-7')).deep.eq({
      kind: 'game',
      id: 'g-run-7',
    });
    expect(parseBotLink('g1234abcd')).deep.eq({
      kind: 'game',
      id: 'g1234abcd',
    });
  });

  it('classifies spectator links separately from controllable seats', () => {
    expect(parseBotLink('http://localhost:8080/spectator?id=s1234abcd')).deep.eq({
      kind: 'spectator',
      id: 's1234abcd',
      host: 'localhost:8080',
    });
    expect(parseBotLink('s1234abcd')).deep.eq({
      kind: 'spectator',
      id: 's1234abcd',
    });
  });

  it('rejects empty, malformed, or non-id strings without misclassifying path prefixes', () => {
    expect(parseBotLink('')).is.undefined;
    expect(parseBotLink('   ')).is.undefined;
    expect(parseBotLink('player?id=')).is.undefined;
    expect(parseBotLink('game?id=')).is.undefined;
    expect(parseBotLink('spectator?id=')).is.undefined;
    expect(parseBotLink('player without query')).is.undefined;
    expect(parseBotLink('http://localhost:8080/new-game')).is.undefined;
    expect(parseBotLink('x1234abcd')).is.undefined;
  });
});
