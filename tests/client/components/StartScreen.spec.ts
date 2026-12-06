import {flushPromises, shallowMount} from '@vue/test-utils';
import {expect} from 'chai';
import {afterEach, vi} from 'vitest';
import {globalConfig} from './getLocalVue';
import StartScreen from '@/client/components/StartScreen.vue';

describe('StartScreen', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('mounts without errors', () => {
    const wrapper = shallowMount(StartScreen, {
      ...globalConfig,
    });
    expect(wrapper.exists()).to.be.true;
  });

  it('offers Add bot to game whenever bots are enabled and Train AI only when recording is also enabled', async () => {
    const cases: Array<{status: {enabled: boolean, recording?: boolean}, addBot: boolean, trainAi: boolean}> = [
      {status: {enabled: true, recording: true}, addBot: true, trainAi: true},
      {status: {enabled: true}, addBot: true, trainAi: false},
      {status: {enabled: false, recording: true}, addBot: false, trainAi: false},
    ];
    for (const {status, addBot, trainAi} of cases) {
      vi.stubGlobal('fetch', vi.fn(async () => ({ok: true, json: async () => status}) as Response));
      const wrapper = shallowMount(StartScreen, {...globalConfig});
      await flushPromises();

      expect(wrapper.find('.start-screen-link--add-bot').exists()).eq(addBot);
      const trainLink = wrapper.find('.start-screen-link--train-ai');
      expect(trainLink.exists()).eq(trainAi);
      if (trainAi) {
        expect(trainLink.attributes('href')).eq('new-game?mode=train');
      }
    }
  });
});
