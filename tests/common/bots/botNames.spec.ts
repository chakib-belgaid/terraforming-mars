import {expect} from 'chai';
import {botDifficulty, isBotName, nextBotName} from '@/common/bots/botNames';

describe('botNames', () => {
  it('recognizes bot names in any case', () => {
    expect(isBotName('tmbot')).is.true;
    expect(isBotName('TMBot 2')).is.true;
    expect(isBotName('tmbot 1 (easy)')).is.true;
    expect(isBotName('Alice')).is.false;
    expect(isBotName('not tmbot')).is.false;
  });

  it('parses difficulty from a bot seat name and defaults to hard', () => {
    expect(botDifficulty('tmbot')).eq('hard');
    expect(botDifficulty('tmbot 1')).eq('hard');
    expect(botDifficulty('tmbot 2 (hard)')).eq('hard');
    expect(botDifficulty('tmbot 1 (easy)')).eq('easy');
    expect(botDifficulty('TMBOT 3 (MEDIUM)')).eq('medium');
    expect(botDifficulty('tmbot easy')).eq('easy');
  });

  it('numbers bots from the first free number across difficulty labels', () => {
    expect(nextBotName([])).eq('tmbot 1');
    expect(nextBotName(['Alice', ''])).eq('tmbot 1');
    expect(nextBotName(['Alice', 'tmbot 1', ''])).eq('tmbot 2');
    expect(nextBotName(['TMBOT 1', ' tmbot 3 ', 'tmbot 2', ''])).eq('tmbot 4');
    expect(nextBotName(['tmbot 2', ''])).eq('tmbot 1');
    expect(nextBotName([], 'easy')).eq('tmbot 1 (easy)');
    expect(nextBotName(['Alice', 'tmbot 1 (easy)'], 'medium')).eq('tmbot 2 (medium)');
    expect(nextBotName(['Alice', 'tmbot 2 (medium)'], 'hard')).eq('tmbot 1');
  });
});
