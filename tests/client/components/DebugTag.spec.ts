import {flushPromises, shallowMount} from '@vue/test-utils';
import {expect} from 'chai';
import {globalConfig} from './getLocalVue';
import DebugTag from '@/client/components/DebugTag.vue';
import {BotStatusModel} from '@/common/models/BotStatusModel';

describe('DebugTag', () => {
  let originalFetch: typeof global.fetch;

  afterEach(() => {
    global.fetch = originalFetch;
  });

  async function mountWith(response: Partial<Response>) {
    originalFetch = global.fetch;
    global.fetch = () => Promise.resolve(response as Response);
    const wrapper = shallowMount(DebugTag, {...globalConfig});
    await flushPromises();
    return wrapper;
  }

  it('shows the model the server plays', async () => {
    const status: BotStatusModel = {enabled: true, model: 'v2-ppo-val@3f2a1b9'};
    const wrapper = await mountWith({ok: true, json: () => Promise.resolve(status)});
    expect(wrapper.text()).to.contain('model v2-ppo-val@3f2a1b9');
  });

  it('shows off when the server plays no bots', async () => {
    const status: BotStatusModel = {enabled: false};
    const wrapper = await mountWith({ok: true, json: () => Promise.resolve(status)});
    expect(wrapper.text()).to.contain('model off');
  });
});
