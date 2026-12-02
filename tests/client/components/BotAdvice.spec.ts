import {flushPromises, mount} from '@vue/test-utils';
import {globalConfig} from './getLocalVue';
import {expect} from 'chai';
import {afterEach, beforeEach, vi} from 'vitest';
import BotAdvice, {forgetWhetherAdviceIsOn} from '@/client/components/BotAdvice.vue';
import {AdviceResponseModel} from '@/common/models/AdviceModel';

describe('BotAdvice', () => {
  const body: AdviceResponseModel = {
    advice: {
      requestId: 'r-1',
      response: {type: 'or', index: 3, response: {type: 'option'}},
      labels: ['Pass for this generation'],
    },
  };

  function serve(status: number, answer: unknown) {
    const fetchStub = vi.fn(async () => ({ok: status === 200, status, json: async () => answer}) as Response);
    vi.stubGlobal('fetch', fetchStub);
    return fetchStub;
  }

  function mountAdvice(requestId: string) {
    return mount(BotAdvice, {...globalConfig, props: {playerId: 'p-player-id', requestId, reason: ''}});
  }

  beforeEach(() => {
    forgetWhetherAdviceIsOn();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('shows the suggestion and plays it', async () => {
    serve(200, body);
    const wrapper = mountAdvice('r-1');
    await flushPromises();

    expect(wrapper.find('.bot-advice-choices').text()).eq('Pass for this generation');
    await wrapper.find('button').trigger('click');
    expect(wrapper.emitted('play')).deep.eq([[body.advice?.response]]);
  });

  it('sends the reason typed', async () => {
    serve(200, body);
    const wrapper = mountAdvice('r-1');
    await flushPromises();

    await wrapper.find('textarea').setValue('saving for Birds');
    expect(wrapper.emitted('update:reason')).deep.eq([['saving for Birds']]);
  });

  it('ignores a suggestion for another request', async () => {
    serve(200, body);
    const wrapper = mountAdvice('r-2');
    await flushPromises();

    expect(wrapper.find('.bot-advice-choices').exists()).is.false;
    expect(wrapper.find('button').exists()).is.false;
  });

  it('stays hidden, and stops asking, when the server gives no advice', async () => {
    const fetchStub = serve(404, {});
    const wrapper = mountAdvice('r-1');
    await flushPromises();
    mountAdvice('r-2');
    await flushPromises();

    expect(wrapper.find('.bot-advice').exists()).is.false;
    expect(fetchStub.mock.calls).has.length(1);
  });
});
