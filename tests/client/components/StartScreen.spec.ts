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

  it('offers Train AI only when both bots and move recording are enabled', async () => {
    const cases: Array<{status: {enabled: boolean, recording?: boolean}, expected: boolean}> = [
      {status: {enabled: true, recording: true}, expected: true},
      {status: {enabled: true}, expected: false},
      {status: {enabled: false, recording: true}, expected: false},
    ];
    for (const {status, expected} of cases) {
      vi.stubGlobal('fetch', vi.fn(async () => ({ok: true, json: async () => status}) as Response));
      const wrapper = shallowMount(StartScreen, {...globalConfig});
      await flushPromises();

      const link = wrapper.find('.start-screen-link--train-ai');
      expect(link.exists()).eq(expected);
      if (expected) {
        expect(link.attributes('href')).eq('new-game?mode=train');
      }
    }
  });
});
