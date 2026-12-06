import {flushPromises, mount} from '@vue/test-utils';
import {expect} from 'chai';
import {afterEach, vi} from 'vitest';
import {globalConfig} from './getLocalVue';
import BotSeatDialog from '@/client/components/BotSeatDialog.vue';
import {Phase} from '@/common/Phase';

describe('BotSeatDialog', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('assigns and releases a player seat directly from a pasted player link at the chosen difficulty', async () => {
    const requests: Array<{url: string, init?: {method?: string, body?: unknown}}> = [];
    vi.stubGlobal('fetch', vi.fn(async (input: unknown, init?: {method?: string, body?: unknown}) => {
      const url = String(input);
      requests.push({url, init});
      const body = init?.body !== undefined ? JSON.parse(String(init.body)) : {};
      const released = body.release === true;
      return {
        ok: true,
        json: async () => ({
          game: 'g-run-1',
          phase: Phase.ACTION,
          id: 'p-bob-1',
          player: 'Bob',
          color: 'blue',
          bot: !released,
          ...(released ? {} : {difficulty: body.difficulty ?? 'hard'}),
          releasable: !released,
        }),
      } as Response;
    }));

    const wrapper = mount(BotSeatDialog, {
      ...globalConfig,
      props: {
        difficulties: ['easy', 'medium', 'hard'],
      },
    });

    await wrapper.vm.open();
    await wrapper.find('#bot-seat-tier-easy').setValue();
    await wrapper.find('#bot-seat-link-input').setValue('http://localhost:8080/player?id=p-bob-1');
    await wrapper.find('form.bot-seat-form').trigger('submit');
    await flushPromises();

    expect(requests).to.have.lengthOf(1);
    expect(JSON.parse(String(requests[0].init?.body))).deep.eq({
      id: 'p-bob-1',
      release: false,
      difficulty: 'easy',
    });
    expect(wrapper.find('.bot-seat-status').text()).to.contain('areobot (easy)');

    await wrapper.find('.bot-seat-btn--release').trigger('click');
    await flushPromises();

    expect(requests).to.have.lengthOf(2);
    expect(JSON.parse(String(requests[1].init?.body))).deep.eq({
      id: 'p-bob-1',
      release: true,
    });
    expect(wrapper.find('.bot-seat-status').text()).to.contain('returned to human control');
  });

  it('loads seats from a pasted game link and assigns a chosen seat', async () => {
    const calls: Array<string> = [];
    vi.stubGlobal('fetch', vi.fn(async (input: unknown, init?: {method?: string, body?: unknown}) => {
      const url = String(input);
      calls.push(`${init?.method ?? 'GET'} ${url}`);
      if (init?.method === 'POST') {
        const body = JSON.parse(String(init.body));
        return {
          ok: true,
          json: async () => ({
            game: 'g-run-2',
            phase: Phase.ACTION,
            id: body.id,
            player: 'Alice',
            color: 'red',
            bot: true,
            difficulty: body.difficulty,
            releasable: true,
          }),
        } as Response;
      }
      return {
        ok: true,
        json: async () => ({
          game: 'g-run-2',
          name: 'Mars Table',
          phase: Phase.ACTION,
          seats: [
            {
              game: 'g-run-2',
              phase: Phase.ACTION,
              id: 'p-alice-2',
              player: 'Alice',
              color: 'red',
              bot: false,
              releasable: false,
            },
            {
              game: 'g-run-2',
              phase: Phase.ACTION,
              id: 'p-bot-2',
              player: 'areobot 1 (hard)',
              color: 'green',
              bot: true,
              difficulty: 'hard',
              releasable: false,
            },
          ],
        }),
      } as Response;
    }));

    const wrapper = mount(BotSeatDialog, {
      ...globalConfig,
      props: {
        difficulties: ['easy', 'medium', 'hard'],
      },
    });

    await wrapper.vm.open();
    await wrapper.find('#bot-seat-tier-medium').setValue();
    await wrapper.find('#bot-seat-link-input').setValue('http://localhost:8080/game?id=g-run-2');
    await wrapper.find('form.bot-seat-form').trigger('submit');
    await flushPromises();

    expect(calls[0]).eq('GET api/tmbot?gameId=g-run-2');
    expect(wrapper.findAll('.bot-seat-row')).to.have.lengthOf(2);

    await wrapper.find('.bot-seat-btn--assign').trigger('click');
    await flushPromises();

    expect(calls[1]).eq('POST api/tmbot');
    expect(wrapper.findAll('.bot-seat-badge')[0].text()).eq('areobot (medium)');
  });

  it('rejects spectator links and invalid input locally with an alert message', async () => {
    const fetchSpy = vi.fn();
    vi.stubGlobal('fetch', fetchSpy);

    const wrapper = mount(BotSeatDialog, {
      ...globalConfig,
      props: {
        difficulties: ['easy', 'hard'],
      },
    });

    await wrapper.vm.open();
    await wrapper.find('#bot-seat-link-input').setValue('http://localhost:8080/spectator?id=s-spec-1');
    await wrapper.find('form.bot-seat-form').trigger('submit');
    await flushPromises();

    expect(fetchSpy.mock.calls).to.be.empty;
    expect(wrapper.find('[role="alert"]').text()).to.contain('Spectator links cannot control a seat');

    await wrapper.find('#bot-seat-link-input').setValue('not-a-valid-link');
    await wrapper.find('form.bot-seat-form').trigger('submit');
    await flushPromises();

    expect(fetchSpy.mock.calls).to.be.empty;
    expect(wrapper.find('[role="alert"]').text()).to.contain('Enter a valid game link');
  });
});
