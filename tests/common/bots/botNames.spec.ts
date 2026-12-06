import {expect} from 'chai';
import {botDifficulty, isBotDifficulty, isBotName, nextBotName} from '@/common/bots/botNames';

describe('botNames', () => {
  it('recognizes bot names in any case', () => {
    expect(isBotName('areobot')).is.true;
    expect(isBotName('AreoBot 2')).is.true;
    expect(isBotName('areobot 1 (easy)')).is.true;
    expect(isBotName('areobot 1 (hard)')).is.true;
    expect(isBotName('Alice')).is.false;
    expect(isBotName('not areobot')).is.false;
  });

  it('validates difficulty tier strings', () => {
    expect(isBotDifficulty('easy')).is.true;
    expect(isBotDifficulty('medium')).is.true;
    expect(isBotDifficulty('hard')).is.true;
    expect(isBotDifficulty('impossible')).is.false;
    expect(isBotDifficulty(undefined)).is.false;
  });

  it('parses difficulty from a bot seat name and defaults to hard', () => {
    expect(botDifficulty('areobot')).eq('hard');
    expect(botDifficulty('areobot 1')).eq('hard');
    expect(botDifficulty('areobot 2 (hard)')).eq('hard');
    expect(botDifficulty('areobot 1 (easy)')).eq('easy');
    expect(botDifficulty('AREOBOT 3 (MEDIUM)')).eq('medium');
    expect(botDifficulty('areobot easy')).eq('easy');
    expect(botDifficulty('Easy Rider')).eq('hard');
  });

  it('numbers bots from the first free number with explicit difficulty suffixes', () => {
    expect(nextBotName([])).eq('areobot 1 (hard)');
    expect(nextBotName(['Alice', ''])).eq('areobot 1 (hard)');
    expect(nextBotName(['Alice', 'areobot 1', ''])).eq('areobot 2 (hard)');
    expect(nextBotName(['Alice', 'areobot 1 (hard)', ''])).eq('areobot 2 (hard)');
    expect(nextBotName(['AREOBOT 1', ' areobot 3 (easy) ', 'areobot 2 (hard)', ''])).eq('areobot 4 (hard)');
    expect(nextBotName(['areobot 2 (hard)', ''])).eq('areobot 1 (hard)');
    expect(nextBotName([], 'easy')).eq('areobot 1 (easy)');
    expect(nextBotName(['Alice', 'areobot 1 (easy)'], 'medium')).eq('areobot 2 (medium)');
    expect(nextBotName(['Alice', 'areobot 2 (medium)'], 'hard')).eq('areobot 1 (hard)');
  });
});
