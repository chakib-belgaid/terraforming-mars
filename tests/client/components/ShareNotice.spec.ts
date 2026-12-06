import {flushPromises, mount} from '@vue/test-utils';
import {globalConfig} from './getLocalVue';
import {expect} from 'chai';
import {afterEach, vi} from 'vitest';
import ShareNotice from '@/client/components/ShareNotice.vue';
import {ConsentModel, ConsentRequest, isContributorId} from '@/common/models/ConsentModel';
import {useFakeLocalStorage} from './FakeLocalStorage';

describe('ShareNotice', () => {
  useFakeLocalStorage();

  /* Answers the consent route with `model`, and records what each POST sent. */
  function serve(model: ConsentModel) {
    const sent: Array<ConsentRequest> = [];
    vi.stubGlobal('fetch', vi.fn(async (_url: string, init?: {body?: string}) => {
      if (init?.body !== undefined) {
        const request = JSON.parse(init.body) as ConsentRequest;
        sent.push(request);
        model = {...model, decided: request.share !== undefined || model.decided, share: request.share ?? model.defaultShare};
      }
      return {ok: true, json: async () => model} as Response;
    }));
    return sent;
  }

  function mountNotice() {
    return mount(ShareNotice, {...globalConfig, props: {playerId: 'p-player-id'}});
  }

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('asks before recording, and makes no id until the player shares', async () => {
    const sent = serve({enabled: true, share: false, decided: false, defaultShare: false});
    const wrapper = mountNotice();
    await flushPromises();

    expect(wrapper.text()).contains('Help train areobot');
    expect(wrapper.text()).not.contains('would have picked');
    expect(sent).deep.eq([]);

    await wrapper.findAll('button').find((b) => b.text() === 'Share my moves')?.trigger('click');
    await flushPromises();

    expect(sent).has.length(1);
    expect(sent[0].share).is.true;
    expect(isContributorId(sent[0].contributor)).is.true;
    expect(wrapper.text()).contains(sent[0].contributor);
  });

  it('carries this browser\'s refusal over to a new game', async () => {
    localStorage.setItem('areobot-share', 'off');
    const sent = serve({enabled: true, share: true, decided: false, defaultShare: true});
    const wrapper = mountNotice();
    await flushPromises();

    expect(sent).deep.eq([{share: false}]);
    expect(wrapper.text()).not.contains('Help train areobot');
  });

  it('stays hidden on a server without the bot', async () => {
    serve({enabled: false, share: false, decided: false, defaultShare: false});
    const wrapper = mountNotice();
    await flushPromises();

    expect(wrapper.find('.share-notice').exists()).is.false;
  });
});
