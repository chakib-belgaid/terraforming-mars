import {flushPromises, mount, shallowMount} from '@vue/test-utils';
import {globalConfig} from '../getLocalVue';
import {expect} from 'chai';
import CreateGameForm from '@/client/components/create/CreateGameForm.vue';
import {createGameSettingsStorage} from '@/client/components/create/createGameSettingsStorage';
import {useFakeLocalStorage} from '../FakeLocalStorage';
import {BoardName} from '@/common/boards/BoardName';
import {DEFAULT_EXPANSIONS} from '@/common/cards/GameModule';
import {JSONObject} from '@/common/Types';
import {defineComponent} from 'vue';
import {NewGameConfig} from '@/common/game/NewGameConfig';
import {CardName} from '@/common/cards/CardName';
import {CreateGameModel} from '@/client/components/create/CreateGameModel';
import {ValidationErrors} from '@/common/game/validateNewGameConfig';
import {ColonyName} from '@/common/colonies/ColonyName';
import {RandomMAOptionType} from '@/common/ma/RandomMAOptionType';
import {PreferencesManager} from '@/client/utils/PreferencesManager';

// Minimal serialized Create Game payload used by settings restore tests.
function createNewGameConfig(overrides: JSONObject = {}): NewGameConfig & JSONObject {
  // Not ideal but is fine for the tests.
  const config: Partial<NewGameConfig> = {
    players: [
      {name: 'Alice', color: 'red', beginner: false, handicap: 0, first: false},
      {name: 'Bob', color: 'blue', beginner: false, handicap: 0, first: true},
    ],
    expansions: DEFAULT_EXPANSIONS,
    boards: [BoardName.HELLAS],
    draftVariant: false,
    solarPhaseOption: true,
    ...overrides,
  };
  return config as NewGameConfig & JSONObject;
}

/*
 * Returns `count` distinct card names of any type.
 *
 * Suitable only for checks that count a list's cards.
 */
function cardNames(count: number): Array<CardName> {
  return Object.values(CardName).slice(0, count);
}

/*
 * Returns the validation errors for a two-player game after `setup` adjusts the form.
 */
function validateTwoPlayerGame(setup: (model: CreateGameModel) => void): ValidationErrors {
  const wrapper = shallowMount(CreateGameForm, {
    ...globalConfig,
  });
  const model = wrapper.vm as unknown as CreateGameModel;
  model.playersCount = 2;
  setup(model);
  return wrapper.vm.validationErrors;
}

describe('CreateGameForm', () => {
  useFakeLocalStorage();
  beforeEach(() => {
    PreferencesManager.resetForTest();
  });

  it('mounts without errors', () => {
    const wrapper = shallowMount(CreateGameForm, {
      ...globalConfig,
    });
    expect(wrapper.exists()).to.be.true;
  });

  it('sends the selected player as first player', async () => {
    const wrapper = shallowMount(CreateGameForm, {
      ...globalConfig,
    });

    wrapper.vm.playersCount = 3;
    wrapper.vm.randomFirstPlayer = false;
    wrapper.vm.firstIndex = 2;

    const config = await wrapper.vm.serializeSettings();

    expect(config?.players.map((player) => player.first)).deep.eq([false, true, false]);
  });

  it('restores the last saved game settings on load', async () => {
    PreferencesManager.INSTANCE.set('remember_create_game_settings', true);
    createGameSettingsStorage.save(createNewGameConfig({
      expansions: {...DEFAULT_EXPANSIONS, venus: true},
    }));

    const wrapper = shallowMount(CreateGameForm, {
      ...globalConfig,
    });
    await wrapper.vm.$nextTick();

    expect(wrapper.vm.playersCount).eq(2);
    expect(wrapper.vm.players[0].name).eq('Alice');
    expect(wrapper.vm.players[1].name).eq('Bob');
    expect(wrapper.vm.boards).deep.eq([BoardName.HELLAS]);
    expect(wrapper.vm.draftVariant).eq(false);
    expect(wrapper.vm.expansions.venus).eq(true);
    expect(wrapper.vm.solarPhaseOption).eq(true);
  });

  it('shows warnings when restoring saved settings', async () => {
    PreferencesManager.INSTANCE.set('remember_create_game_settings', true);
    const alerts: Array<{title: string, message: string}> = [];
    const Root = defineComponent({
      components: {
        CreateGameForm,
      },
      template: '<CreateGameForm ref="form" />',
    });
    const wrapper = mount(Root, {
      ...globalConfig,
      global: {
        ...globalConfig.global,
        mocks: {
          showAlert(title: string, message: string) {
            alerts.push({title, message});
          },
        },
      },
    });
    const form = wrapper.findComponent(CreateGameForm);

    createGameSettingsStorage.save(createNewGameConfig({
      customPreludes: ['Bad Prelude Name'],
    }));

    form.vm.restoreLastSettings();
    await form.vm.$nextTick();

    expect(alerts).deep.eq([{
      title: 'Restore settings',
      message: "Settings loaded with these warnings: \nUnknown card name 'Bad Prelude Name' in customPreludes",
    }]);
  });

  it('resets the form and clears saved settings', async () => {
    PreferencesManager.INSTANCE.set('remember_create_game_settings', true);
    createGameSettingsStorage.save(createNewGameConfig());

    const wrapper = shallowMount(CreateGameForm, {
      ...globalConfig,
    });
    await wrapper.vm.$nextTick();

    expect(wrapper.vm.boards).deep.eq([BoardName.HELLAS]);

    wrapper.vm.resetSettings();
    await wrapper.vm.$nextTick();

    expect(wrapper.vm.boards).deep.eq([BoardName.THARSIS]);
    expect(wrapper.vm.draftVariant).eq(true);
    expect(createGameSettingsStorage.load()).eq(undefined);
    expect(wrapper.findAllComponents({name: 'AppButton'}).map((button) => button.props('title'))).includes('Reset');
  });

  it('clears uploading when applying settings throws', () => {
    const wrapper = shallowMount(CreateGameForm, {
      ...globalConfig,
    });

    expect(() => wrapper.vm.applySettings(createNewGameConfig({
      players: [
        {name: 'Alice', color: 'red', beginner: false, handicap: 0},
        {name: 'Bob', color: 'red', beginner: false, handicap: 0},
      ],
    }))).throws('Colors are duplicated');
    expect(wrapper.vm.uploading).eq(false);
  });

  it('saves current settings before creating a game', async () => {
    PreferencesManager.INSTANCE.set('remember_create_game_settings', true);
    const originalFetch = global.fetch;
    const originalAlert = global.alert;
    global.fetch = (() => Promise.reject(new Error('stop after saving'))) as typeof fetch;
    global.alert = (() => {}) as typeof alert;

    try {
      const wrapper = shallowMount(CreateGameForm, {
        ...globalConfig,
      });
      wrapper.vm.playersCount = 2;
      wrapper.vm.randomFirstPlayer = false;
      wrapper.vm.players[0].name = 'Alice';
      wrapper.vm.players[1].name = 'Bob';
      wrapper.vm.boards = [BoardName.ELYSIUM];

      await wrapper.vm.createGame();

      const savedSettings = createGameSettingsStorage.load();
      expect(savedSettings?.boards).deep.eq([BoardName.ELYSIUM]);
      expect((savedSettings?.players as Array<{name: string}>).map((player) => player.name)).deep.eq(['Alice', 'Bob']);
    } finally {
      global.fetch = originalFetch;
      global.alert = originalAlert;
    }
  });
  it('does not restore saved settings when remember is off', async () => {
    createGameSettingsStorage.save(createNewGameConfig());

    const wrapper = shallowMount(CreateGameForm, {
      ...globalConfig,
    });
    await wrapper.vm.$nextTick();

    expect(wrapper.vm.boards).deep.eq([BoardName.THARSIS]);
  });

  it('solo games ignore the milestone and award settings', async () => {
    const wrapper = shallowMount(CreateGameForm, {
      ...globalConfig,
    });
    const model = wrapper.vm as unknown as CreateGameModel;
    model.playersCount = 1;
    model.goals = {...model.goals, type: 'manual', selected: {milestones: ['Terraformer'], awards: []}};
    expect(wrapper.vm.hasBlockingValidationErrors).is.false;
    const config: NewGameConfig | undefined = await wrapper.vm.serializeSettings();
    expect(config?.randomMA).eq(RandomMAOptionType.NONE);
    expect(config?.customMA).is.undefined;
  });

  it('validates the form settings', () => {
    expect(validateTwoPlayerGame((model) => model.customCorporations = cardNames(3)).notEnoughCorporations).eq(4);
    expect(validateTwoPlayerGame((model) => model.customCorporations = cardNames(4)).notEnoughCorporations).eq(0);
  });

  it('ignores unknown colony names when validating', () => {
    const errors = validateTwoPlayerGame((model) => model.customColonies = ['Unknown Colony' as ColonyName]);
    expect(errors.coloniesMissingExpansions).deep.eq([]);
  });

  it('validates hand-picked milestones and awards against the expansions', () => {
    const errors = validateTwoPlayerGame((model) => {
      model.expansions.turmoil = false;
      model.goals = {...model.goals, type: 'manual', selected: {milestones: ['Terraformer'], awards: ['Banker', 'Politician']}};
    });
    expect(errors.milestonesMissingExpansions).is.false;
    expect(errors.awardsMissingExpansions).is.true;
  });

  it('disables Create game when there is a blocking error', async () => {
    const wrapper = shallowMount(CreateGameForm, {
      ...globalConfig,
    });
    const createGameButton = () => wrapper.findAllComponents({name: 'AppButton'}).find((button) => button.props('title') === 'Create game');
    expect(createGameButton()?.props('disabled')).is.false;
    expect(wrapper.find('.create-game-custom-preludes-warning').exists()).is.false;

    wrapper.vm.playersCount = 2;
    wrapper.vm.customCorporations = cardNames(3);
    await wrapper.vm.$nextTick();

    expect(createGameButton()?.props('disabled')).is.true;
    expect(wrapper.find('.create-game-custom-preludes-warning').exists()).is.true;
  });

  for (const run of [
    {expansion: 'deltaProject', expected: false},
    {expansion: 'prelude2', expected: true},
  ]) {
    it('updates the Prelude checkbox when enabling an expansion ' + JSON.stringify(run), async () => {
      const wrapper = shallowMount(CreateGameForm, {
        ...globalConfig,
      });
      const prelude = wrapper.get<HTMLInputElement>('#prelude-checkbox');
      expect(prelude.element.checked).eq(false);

      const expansion = wrapper.get<HTMLInputElement>(`#${run.expansion}-checkbox`);
      await expansion.setValue(true);

      expect(expansion.element.checked).eq(true);
      expect(prelude.element.checked).eq(run.expected);
    });
  }

  it('replaces a cleared escape velocity field with its default', async () => {
    const wrapper = shallowMount(CreateGameForm, {
      ...globalConfig,
    });
    const model = wrapper.vm as unknown as CreateGameModel;
    model.playersCount = 2;
    model.escapeVelocityMode = true;
    model.escapeVelocityThreshold = 35;
    // A cleared number input binds as an empty string.
    model.escapeVelocityPeriod = '' as unknown as number;
    const config: NewGameConfig | undefined = await wrapper.vm.serializeSettings();
    expect(config?.escapeVelocity).deep.eq({
      thresholdMinutes: 35,
      bonusSectionsPerAction: 2,
      penaltyPeriodMinutes: 2,
      penaltyVPPerPeriod: 1,
    });
  });

  it('offers the bot buttons, under the player count, only when the server plays bots', async () => {
    const originalFetch = global.fetch;
    try {
      for (const enabled of [true, false]) {
        global.fetch = (() => Promise.resolve({
          ok: true,
          json: () => Promise.resolve({enabled}),
        } as Response)) as typeof fetch;
        const wrapper = shallowMount(CreateGameForm, {
          ...globalConfig,
        });
        await flushPromises();
        const playerCount = wrapper.find('.create-game-page-column');
        expect(playerCount.find('.create-game-add-bot').exists()).eq(enabled);
        expect(playerCount.find('.create-game-remove-bot').exists()).eq(enabled);
      }
    } finally {
      global.fetch = originalFetch;
    }
  });

  it('opens in Train AI mode from the start screen, with a bot seated, when recording is enabled', async () => {
    const originalFetch = global.fetch;
    const originalUrl = window.location.href;
    try {
      global.fetch = (() => Promise.resolve({
        ok: true,
        json: () => Promise.resolve({enabled: true, recording: true}),
      } as Response)) as typeof fetch;
      window.history.replaceState({}, '', '/new-game?mode=train');
      const wrapper = shallowMount(CreateGameForm, {...globalConfig});
      await flushPromises();

      const model = wrapper.vm as unknown as CreateGameModel;
      expect((wrapper.find('#trainAi-checkbox').element as HTMLInputElement).checked).is.true;
      expect(model.players[1].name).eq('areobot 1 (hard)');
      expect(wrapper.vm.newGameConfig.trainAi).is.true;
    } finally {
      global.fetch = originalFetch;
      window.history.replaceState({}, '', originalUrl);
    }
  });

  it('hides Train AI when bots are enabled without move recording', async () => {
    const originalFetch = global.fetch;
    const originalUrl = window.location.href;
    try {
      global.fetch = (() => Promise.resolve({
        ok: true,
        json: () => Promise.resolve({enabled: true}),
      } as Response)) as typeof fetch;
      window.history.replaceState({}, '', '/new-game?mode=train');
      const wrapper = shallowMount(CreateGameForm, {...globalConfig});
      await flushPromises();

      expect(wrapper.find('#trainAi-checkbox').exists()).is.false;
      expect(wrapper.vm.newGameConfig.trainAi).is.false;
    } finally {
      global.fetch = originalFetch;
      window.history.replaceState({}, '', originalUrl);
    }
  });

  it('seats each bot in a new seat with its own name', () => {
    const wrapper = shallowMount(CreateGameForm, {
      ...globalConfig,
    });

    wrapper.vm.addBot();
    wrapper.vm.addBot();

    expect(wrapper.vm.playersCount).eq(3);
    expect(wrapper.vm.getPlayers.map((player) => player.name)).deep.eq(['', 'areobot 1 (hard)', 'areobot 2 (hard)']);
  });

  it('seats a bot in an unnamed seat before adding one', () => {
    const wrapper = shallowMount(CreateGameForm, {
      ...globalConfig,
    });
    wrapper.vm.playersCount = 3;
    wrapper.vm.players[1].name = 'Bob';

    wrapper.vm.addBot();

    expect(wrapper.vm.playersCount).eq(3);
    expect(wrapper.vm.getPlayers.map((player) => player.name)).deep.eq(['', 'Bob', 'areobot 1 (hard)']);
  });

  it('adds no bot when all six seats are named', () => {
    const wrapper = shallowMount(CreateGameForm, {
      ...globalConfig,
    });
    wrapper.vm.playersCount = 6;
    wrapper.vm.players.forEach((player, index) => {
      player.name = 'Player ' + index;
    });

    wrapper.vm.addBot();

    expect(wrapper.vm.canAddBot).is.false;
    expect(wrapper.vm.playersCount).eq(6);
    expect(wrapper.vm.getPlayers.some((player) => player.name.startsWith('areobot'))).is.false;
  });

  it('removes the last bot with its seat', () => {
    const wrapper = shallowMount(CreateGameForm, {
      ...globalConfig,
    });
    wrapper.vm.addBot();
    wrapper.vm.addBot();

    wrapper.vm.removeBot();

    expect(wrapper.vm.playersCount).eq(2);
    expect(wrapper.vm.getPlayers.map((player) => player.name)).deep.eq(['', 'areobot 1 (hard)']);

    wrapper.vm.removeBot();
    wrapper.vm.removeBot();

    expect(wrapper.vm.playersCount).eq(1);
    expect(wrapper.vm.lastBotSeat).is.undefined;
  });

  it('moves later seats up when a bot leaves', () => {
    const wrapper = shallowMount(CreateGameForm, {
      ...globalConfig,
    });
    wrapper.vm.playersCount = 3;
    wrapper.vm.players[1].name = 'areobot 1';
    wrapper.vm.players[2].name = 'Bob';
    wrapper.vm.firstIndex = 3;

    wrapper.vm.removeBot();

    expect(wrapper.vm.getPlayers.map((player) => [player.name, player.color])).deep.eq([['', 'red'], ['Bob', 'yellow']]);
    expect(wrapper.vm.firstIndex).eq(2);

    wrapper.vm.addBot();

    expect(wrapper.vm.getPlayers.map((player) => [player.name, player.color])).deep.eq([['', 'red'], ['Bob', 'yellow'], ['areobot 1 (hard)', 'green']]);
  });

  it('seats bots with the selected difficulty tier from api/tmbot', async () => {
    const originalFetch = global.fetch;
    try {
      global.fetch = (() => Promise.resolve({
        ok: true,
        json: () => Promise.resolve({enabled: true, difficulties: ['easy', 'medium', 'hard']}),
      } as Response)) as typeof fetch;
      const wrapper = shallowMount(CreateGameForm, {...globalConfig});
      await flushPromises();

      expect(wrapper.vm.botDifficulties).deep.eq(['easy', 'medium', 'hard']);
      wrapper.vm.botDifficulty = 'easy';
      wrapper.vm.addBot();
      wrapper.vm.botDifficulty = 'medium';
      wrapper.vm.addBot();
      wrapper.vm.botDifficulty = 'hard';
      wrapper.vm.addBot();

      expect(wrapper.vm.getPlayers.map((player) => player.name)).deep.eq([
        '',
        'areobot 1 (easy)',
        'areobot 2 (medium)',
        'areobot 3 (hard)',
      ]);
    } finally {
      global.fetch = originalFetch;
    }
  });
});
