import {expect} from 'chai';
import {isBotName, nextBotName} from '@/common/bots/botNames';

describe('botNames', () => {
  it('recognizes bot names in any case', () => {
    expect(isBotName('tmbot')).is.true;
    expect(isBotName('TMBot 2')).is.true;
    expect(isBotName('Alice')).is.false;
    expect(isBotName('not tmbot')).is.false;
  });

  it('numbers bots from the first free number', () => {
    expect(nextBotName([])).eq('tmbot 1');
    expect(nextBotName(['Alice', ''])).eq('tmbot 1');
    expect(nextBotName(['Alice', 'tmbot 1', ''])).eq('tmbot 2');
    expect(nextBotName(['TMBOT 1', ' tmbot 3 ', 'tmbot 2', ''])).eq('tmbot 4');
    expect(nextBotName(['tmbot 2', ''])).eq('tmbot 1');
  });
});
