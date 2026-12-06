import {expect} from 'chai';
import {botDifficulty, isBotName, nextBotName} from '@/common/bots/botNames';

describe('botNames', () => {
  it('recognizes bot names in any case', () => {
    expect(isBotName('areobot')).is.true;
    expect(isBotName('AreoBot 2')).is.true;
    expect(isBotName('areobot 1 (easy)')).is.true;
    expect(isBotName('Alice')).is.false;
    expect(isBotName('not areobot')).is.false;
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

  it('numbers bots from the first free number across difficulty labels', () => {
    expect(nextBotName([])).eq('areobot 1');
    expect(nextBotName(['Alice', ''])).eq('areobot 1');
    expect(nextBotName(['Alice', 'areobot 1', ''])).eq('areobot 2');
    expect(nextBotName(['AREOBOT 1', ' areobot 3 ', 'areobot 2', ''])).eq('areobot 4');
    expect(nextBotName(['areobot 2', ''])).eq('areobot 1');
    expect(nextBotName([], 'easy')).eq('areobot 1 (easy)');
    expect(nextBotName(['Alice', 'areobot 1 (easy)'], 'medium')).eq('areobot 2 (medium)');
    expect(nextBotName(['Alice', 'areobot 2 (medium)'], 'hard')).eq('areobot 1');
  });
});
