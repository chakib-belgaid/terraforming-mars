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

  it('offers Train AI only when the server plays bots', async () => {
    for (const enabled of [true, false]) {
      vi.stubGlobal('fetch', vi.fn(async () => ({ok: true, json: async () => ({enabled})}) as Response));
      const wrapper = shallowMount(StartScreen, {...globalConfig});
      await flushPromises();

      const link = wrapper.find('.start-screen-link--train-ai');
      expect(link.exists()).eq(enabled);
      if (enabled) {
        expect(link.attributes('href')).eq('new-game?mode=train');
      }
    }
  });
});
