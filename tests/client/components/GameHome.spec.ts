import {flushPromises, shallowMount} from '@vue/test-utils';
import {expect} from 'chai';
import {afterEach, vi} from 'vitest';
import {globalConfig} from './getLocalVue';
import GameHome from '@/client/components/GameHome.vue';
import {fakeGameOptionsModel} from './testHelpers';
import {Phase} from '@/common/Phase';
import {SimpleGameModel} from '@/common/models/SimpleGameModel';
import {asComplete} from './utils/models';

describe('GameHome', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('mounts without errors', () => {
    const wrapper = shallowMount(GameHome, {
      ...globalConfig,
      props: {
        game: asComplete<SimpleGameModel>({
          activePlayer: 'blue',
          id: 'g-123',
          phase: Phase.ACTION,
          players: [{color: 'blue', id: 'p-blue', name: 'Blue'}],
          spectatorId: 's-123',
          gameOptions: fakeGameOptionsModel(),
          lastSoloGeneration: 14,
          expectedPurgeTimeMs: 0,
        }),
      },
    });
    expect(wrapper.exists()).to.be.true;
  });

  it('displays bot difficulty badges and Manage bots when bots are enabled', async () => {
    vi.stubGlobal('fetch', vi.fn(async (input: unknown) => {
      const url = String(input);
      if (url === 'api/tmbot') {
        return {
          ok: true,
          json: async () => ({enabled: true, difficulties: ['easy', 'medium', 'hard']}),
        } as Response;
      }
      return {
        ok: true,
        json: async () => ({
          game: 'g-123',
          name: 'Test Game',
          phase: Phase.ACTION,
          seats: [
            {
              game: 'g-123',
              phase: Phase.ACTION,
              id: 'p-blue',
              player: 'Blue',
              color: 'blue',
              bot: true,
              difficulty: 'medium',
              releasable: true,
            },
          ],
        }),
      } as Response;
    }));

    const wrapper = shallowMount(GameHome, {
      ...globalConfig,
      props: {
        game: asComplete<SimpleGameModel>({
          activePlayer: 'blue',
          id: 'g-123',
          phase: Phase.ACTION,
          players: [{color: 'blue', id: 'p-blue', name: 'Blue'}],
          spectatorId: 's-123',
          gameOptions: fakeGameOptionsModel(),
          lastSoloGeneration: 14,
          expectedPurgeTimeMs: 0,
        }),
      },
    });
    await flushPromises();

    expect(wrapper.find('.game-home-bot-badge').text()).eq('areobot (medium)');
    expect(wrapper.find('.game-home-bot-actions').exists()).is.true;
  });
});
