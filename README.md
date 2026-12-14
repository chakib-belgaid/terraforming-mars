# <a name="README"> Terraforming Mars Open-source

<div align="center">
  <img src="https://raw.githubusercontent.com/bafolts/terraforming-mars/main/assets/expansion_icons/expansion_icon_corporateEra.png">
  <img src="https://raw.githubusercontent.com/bafolts/terraforming-mars/main/assets/expansion_icons/expansion_icon_venus.png">
  <img src="https://raw.githubusercontent.com/bafolts/terraforming-mars/main/assets/expansion_icons/expansion_icon_colonies.png">
  <img src="https://raw.githubusercontent.com/bafolts/terraforming-mars/main/assets/expansion_icons/expansion_icon_turmoil.png">
  <img src="https://raw.githubusercontent.com/bafolts/terraforming-mars/main/assets/expansion_icons/expansion_icon_prelude.png">
</div>
<div align="center">
  <img src="https://raw.githubusercontent.com/bafolts/terraforming-mars/main/assets/expansion_icons/expansion_icon_ares.png">
  <img src="https://raw.githubusercontent.com/bafolts/terraforming-mars/main/assets/expansion_icons/expansion_icon_community.png">
  <img src="https://raw.githubusercontent.com/bafolts/terraforming-mars/main/assets/expansion_icons/expansion_icon_promo.png">
  <img src="https://raw.githubusercontent.com/bafolts/terraforming-mars/main/assets/expansion_icons/expansion_icon_agendas.png">
  <img src="https://raw.githubusercontent.com/bafolts/terraforming-mars/main/assets/expansion_icons/expansion_icon_themoon.png">
  <img src="https://raw.githubusercontent.com/bafolts/terraforming-mars/main/assets/expansion_icons/expansion_icon_pathfinders.png">
  <img src="https://raw.githubusercontent.com/bafolts/terraforming-mars/main/assets/expansion_icons/expansion_icon_escapeVelocity.png">
</div>

## This fork: areobot, a local RL opponent

This fork adds **areobot**, a self-contained reinforcement-learning bot that plays any seat named
`areobot...` directly inside the Node.js game server (zero Python, zero GPU, zero external APIs).

**Try it live:** [https://areobot.onrender.com/](https://areobot.onrender.com/) *(runs on Render's
free tier — the first load after idle may take ~30–60 s while the server wakes up; for instant local
play, use Docker below).*

*Note: **areobot** is an independent open-source fork — not affiliated with `tfmbot.com`,
FryxGames' official `MarsBot` Automa, FryxGames, Asmodee Digital, or Steam.*

### What's included
- **3 selectable bot difficulties** on `/new-game` under **Bots**:
  - **Easy** — built-in rule-based heuristic (`areobot N (easy)`)
  - **Medium** — per-card cross-attention PPO model (`v3-ppo-pilot-i6`, `5.9 MiB` ONNX, `areobot N (medium)`)
  - **Hard** — per-card & per-tile cross-attention PPO model (`v4-ppo-i8`, `6.0 MiB` ONNX, `areobot N (hard)`),
    adding open-map & 2-hop tile geometry, award-race & endgame features, and TR-rusher league sparring across
    all 12 boards, 2p–5p, draft & no-draft, and official expansions (`Corporate Era`, `Prelude`, `Prelude 2`,
    `Venus Next`, `Colonies`, `Turmoil`, `Promos`).
- **Two Docker image variants from one Dockerfile ([ml/Dockerfile](ml/Dockerfile)):**
  - **Play image (default, zero recording) — `chakibmed/areobot:v4-ppo-i8` / `:latest`:** Games stay in your
    local Docker volume; `TMBOT_RECORD` is unset, so the server makes zero outbound calls, disables consent/recording
    endpoints, hides `Train AI`, and never records human moves.
  - **Training image (opt-in recording, no move suggestions) — `chakibmed/areobot:v4-ppo-i8-train` / `:train`:**
    Sets `TMBOT_RECORD=/usr/src/app/db/human-decisions.jsonl`, showing a **Train AI** start-screen entry and an
    explicit opt-in consent banner (`Share my moves` / `Don't share`). Nothing is recorded until a player clicks
    **Share my moves** (unless the host sets `TMBOT_SHARE=on`), contributor IDs can be withdrawn permanently at any
    time, and **no bot move suggestions / advisor panel** are shown during play.
  *(In both variants, the inherited web client loads the `Ubuntu` font from Google Fonts in `index.html`.)*
- **Verified self-play baseline (human strength unmeasured):** On `1,536` finished of `1,536`
  scheduled (`0` abandoned) untouched 12-board ONNX-vs-ONNX games (`seeds 13,000,000+`),
  `v4-ppo-i8` outperformed `v3-ppo-pilot-i6` (Medium) across all 8 cells (`2p–5p`, draft & no-draft)
  by `+6.50 ± 1.00 pp` (SE) unweighted 8-cell mean win rate above `1/N` seat parity (`z = +6.48`,
  95% CI `[+4.53, +8.46]` pp; draft `+6.37 ± 1.46 pp`, no-draft `+6.62 ± 1.37 pp`). Standalone
  Node.js `onnxruntime-web` WASM averaged `3.38 ms/decision` on Apple Silicon M5 (containerized
  Intel/Windows latency is not yet measured). Fan expansions (`Moon`, `Pathfinders`, `Underworld`,
  `Ares`, `CEOs`, `Star Wars`, `Community`) were excluded from training — bots play them legally,
  but out-of-distribution.
- **Weights and data on Hugging Face:** [chakibmed/areobot](https://huggingface.co/chakibmed/areobot)
  (the Hard and Medium checkpoints) and
  [chakibmed/areobot-selfplay-games](https://huggingface.co/datasets/chakibmed/areobot-selfplay-games)
  (4,000 heuristic self-play games with every decision).

### Play against areobot with Docker

Zero-recording play image (default):

```bash
docker run -d --name areobot -p 127.0.0.1:8080:8080 \
  -v areobot-db:/usr/src/app/db \
  chakibmed/areobot:v4-ppo-i8
```

Optional training image (explicit opt-in human move recording, no bot move suggestions):

```bash
docker run -d --name areobot-train -p 127.0.0.1:8080:8080 \
  -v areobot-train-db:/usr/src/app/db \
  chakibmed/areobot:v4-ppo-i8-train
```

*(If port `8080` is already in use, map another local port such as `-p 127.0.0.1:8081:8080` and open that
matching port in your browser.)*

Open `http://localhost:8080/new-game` (or click **Train AI** on the `:v4-ppo-i8-train` image), pick
**Easy / Medium / Hard**, click **+ Add bot** once for each bot seat (`areobot 1 (hard)`, `areobot 2 (hard)`, ...;
**Remove bot** removes the last one), and start the game. On the training image, each human seat sees an
opt-in consent banner (**Share my moves** / **Don't share**) with zero bot move suggestions. Each bot plays
strictly from its own hand and public board state (verified by hidden-information invariance tests). To hand
a seat in an already-running game to the bot, click **Add bot to game** on the start screen (or **Manage bots**
on the `/game?id=g...` page), choose a difficulty, and paste either a `player?id=p...` seat link or a
`game?id=g...` game link (you can also call `http://localhost:8080/api/tmbot?id=PLAYER_ID&difficulty=hard` or
`&release=true` directly — intended for local/solo convenience, not competitive multiplayer games).

### Build from source (clean checkout)

Model weights and derived `cards.json` tables are distributed via GitHub Releases under GPL-3.0
([ml/LICENSE-MODELS](ml/LICENSE-MODELS), hashes in [ml/MODEL_CHECKSUMS.sha256](ml/MODEL_CHECKSUMS.sha256)):

```bash
./ml/scripts/fetch_models.sh
# Default zero-recording play image (--target play)
docker build -f ml/Dockerfile --build-arg SOURCE_VERSION=$(git rev-parse HEAD) -t chakibmed/areobot:v4-ppo-i8 .
# Training image with opt-in move recording (--target train)
docker build -f ml/Dockerfile --target train --build-arg SOURCE_VERSION=$(git rev-parse HEAD) -t chakibmed/areobot:v4-ppo-i8-train .
```

To run without Docker or explore the training pipeline, see [ml/README.md](ml/README.md) and
[ml/NOTEBOOK.md](ml/NOTEBOOK.md).

### Report areobot bugs & playtest results
Please file **areobot** bugs, blunder reports, and playtest results on **this fork's Issues tab**
([chakib-belgaid/terraforming-mars/issues](https://github.com/chakib-belgaid/terraforming-mars/issues)),
not on the upstream `terraforming-mars/terraforming-mars` repository.

## Terraforming Mars Open-source

This is an open-source online implementation of the great board game Terraforming mars. **It is not affiliated
with FryxGames, Asmodee Digital or Steam in any way.**

**Note**: This project has no affiliation with "Rebalanced Mars", whose authors have refused to open-source their code.
We believe this is both a violation of our GPL3 license, and also of the spirit of collaboration that this project tries
to foster. Note that any new features you see on this repo made available on that server are without our permission.

**Buy The Board Game**

The board game is great and this repository highly recommends [purchasing it](https://www.amazon.com/Stronghold-Games-6005SG-Terraforming-Board/dp/B01GSYA4K2) for personal use.

## ⬤ I want to join the community!
[Join us over on Discord!](https://discord.gg/afeyggbN6Y).

## ⬤ I want to play!
Try **areobot** live at [https://areobot.onrender.com/](https://areobot.onrender.com/) (Render free
tier — may take ~30–60 s to wake from idle), or run the local Docker container above (or host your
own server).

There's also this excellent
[YouTube playlist](https://youtube.com/playlist?list=PLCGE78n9vCqhhmRe9YCrRh2GLNMPB_3j1) focused on tutorials custom for this app.

## ⬤ I want to learn how to play
There are far too many good tutorials online. [Here are the rulebooks, though.](https://github.com/terraforming-mars/terraforming-mars/wiki/Rulebooks)

## ⬤ I want to run a copy of the server locally
Check out our [Local setup wiki page](https://github.com/bafolts/terraforming-mars/wiki/Local-Setup)

Honestly, it's really simple.

## ⬤ I want to run a copy of the server on Heroku
Check out our [Heroku setup wiki page](https://github.com/bafolts/terraforming-mars/wiki/Heroku-Setup)

(As of 2022-11-28, Heroku no longer has a free tier. However, it is still our recommended way to deploy,
as they're the clearest instructions.)

## ⬤ I want to run a copy of the server on Docker
Check out our [Docker setup wiki page](https://github.com/bafolts/terraforming-mars/wiki/Docker-Setup)

(Warning, this is not aggressively supported, though some people are on the Discord.)

## ⬤ I want to run a copy on a YunoHost server
[![Install Terraforming Mars with YunoHost](https://install-app.yunohost.org/install-with-yunohost.svg)](https://install-app.yunohost.org/?app=terraforming-mars)

The code for the Yunohost Terraforming-Mars package is in this [GitHub repo](https://github.com/YunoHost-Apps/terraforming-mars_ynh)

(Warning, this is not specifically supported.)

## ⬤ I want to report a bug or feature request
- For **areobot** bugs or playtest reports, open an issue on this fork: [chakib-belgaid/terraforming-mars/issues](https://github.com/chakib-belgaid/terraforming-mars/issues).
- For base game rules bugs reproducible without bots, see upstream's [issues tab](https://github.com/terraforming-mars/terraforming-mars/issues/new).

## ⬤ I want to contribute to development
See [contribution guide](https://github.com/terraforming-mars/terraforming-mars/blob/main/CONTRIBUTING.md) and [local development setup](https://github.com/terraforming-mars/terraforming-mars/wiki/Local-Setup).

## ⬤ I want to win!
Me too, pal. Me too.

## ✨ Contributors ✨

Thanks goes to these wonderful people:

<table border="0">
  <tdata>
    <tr>
      <td><img src="https://avatars1.githubusercontent.com/u/2707843?v=3" width="50px;" alt=""/></td>
      <td><a href="https://github.com/bafolts"><b>Brian Folts</b></a>: All the things</td>
    </tr>
    <tr>
       <td><img src="https://avatars1.githubusercontent.com/u/56086992?v=3" width="50px;" alt=""/></td>
       <td><a href="https://github.com/vincentneko"><b>Vincent Moreau</b></a>: Venus, Prelude, Hellas & Elysium, Colonies, Turmoil</td>
    </tr>
    <tr>
      <td><img src="https://avatars2.githubusercontent.com/u/394311?v=3" width="50px;" alt=""/></td>
      <td><a href="https://github.com/alrusdi"><b>alrusdi</b></a>: Front End, internationalization</td>
    </tr>
    <tr>
      <td><img src="https://avatars3.githubusercontent.com/u/6917565?s=460&v=4" width="50px;" alt=""/></td>
      <td><a href="https://github.com/ssimeonoff"><b>Simeon Simeonov</b></a>: UX, cards and Colonies design</td>
    </tr>
    <tr>
      <td><img src="https://avatars0.githubusercontent.com/u/806950?v=3" width="50px;" alt=""/></td>
      <td><b><a href="https://github.com/pierrehilbert">Pierre Hilbert</b></a>: Turmoil and helps with the things</td>
    </tr>
    <tr>
      <td><img src="https://avatars1.githubusercontent.com/u/2408094?s=460&v=4" width="50px;" alt=""/></td>
      <td><b><a href="https://github.com/nwai90">nwai90</b></a>: Community and Political Agendas fan-made expansions, and helps with the things</td>
    </tr>
    <tr>
      <td><img src="https://avatars1.githubusercontent.com/u/10995145?s=460&v=4" width="50px;" alt=""/></td>
      <td><b><a href="https://github.com/pocc">Pocc</b></a>: He did that one thing one time</td>
    </tr>
    <tr>
      <td><img src="https://avatars1.githubusercontent.com/u/413481?s=460&v=4" width="50px;" alt=""/></td>
      <td><b><a href="https://github.com/kberg">Robert Konigsberg</b></a>: Fan expansions: Ares, The Moon, Pathfinders, Underworld. Prelude 2. Infrastructure cleanup, code reviews, two opinions too many.</a> </td>
    </tr>
    <tr>
      <td><img src="https://avatars.githubusercontent.com/u/836179?s=460&v=4" width="50px;" alt=""/></td>
      <td><a href="https://github.com/chosta"><b>chosta</b></a>: Front end and back end</a> </td>
    </tr>
    <tr>
      <td><img src="https://avatars.githubusercontent.com/u/5318258?s=460&v=4" width="50px;" alt=""/><br />
      <td><a href="https://github.com/Lynesth"><b>Lynesth</b></a>: Help with the things</a> </td>
    </tr>
    <tr>
      <td><img src="https://avatars.githubusercontent.com/u/15874357?s=460&v=4" width="50px;" alt=""/><br />
      <td><a href="https://github.com/derornos"><b>푸른이(derornos)</b></a>: 한국어화 옮긴이(Korean translator)<br>&emsp;<a href="mailto:derornos@gmail.com">메일(email): derornos@gmail.com</a> / <a href="https://open.kakao.com/me/derornos">카카오톡(KakaoTalk, Messenger): link</a></td>
    </tr>
    <tr>
      <td><img src="https://avatars.githubusercontent.com/u/105346182?s=460&v=4" width="50px;" alt=""/><br />
      <td><a href="https://github.com/Borbarad2"><b>Borbarad</b></a>: Translation</a> </td>
    </tr>
    <tr>
      <td><img src="https://avatars.githubusercontent.com/u/2050250?s=460&v=4" width="50px;" alt=""/><br />
      <td><a href="https://github.com/d-little"><b>d-little</b></a>: CEOs</a> </td>
    </tr>
    <tr>
      <td><img src="https://avatars.githubusercontent.com/u/287060?s=460&v=4" width="50px;" alt=""/><br />
      <td><a href="https://github.com/"><nicolasgramlichb>nicolasgramlich</b></a>: Amazonis Planitia</a> </td>
    </tr>
  </tdata>
</table>


## LICENSE

GPLv3

Russian Prototype font: https://fonts-online.ru/fonts/prototype-rus-daymarius (copyright 2001, free for personal use)
Polish Prototype font: https://www.gry-planszowe.pl/viewtopic.php?p=1489006#p1489006 (copyright 2001, free for personal use)
Baord Game Icons: http://www.kenney.nl/  (Creative Commons Zero, CC0)
