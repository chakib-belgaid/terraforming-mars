# The game server with areobot playing the seats named "areobot...", in one image, without Python.
#
# Dual-target Dockerfile:
#   - `play` (default): zero-recording local server (`chakibmed/areobot:v3-pilot-i6` / `:latest`)
#   - `train`: adds opt-in human move recording via TMBOT_RECORD, with zero bot move suggestions
#     (`chakibmed/areobot:v3-pilot-i6-train` / `:train`)
#
# Build from the repository root (copies Hard from ml/models/v3-ppo-pilot-i6 and Medium from
# ml/models/v2-ppo-val; Easy uses the built-in heuristic):
#   ./ml/scripts/fetch_models.sh
#   docker build -f ml/Dockerfile --build-arg SOURCE_VERSION=$(git rev-parse HEAD) -t chakibmed/areobot:v3-pilot-i6 .
#   docker build -f ml/Dockerfile --target train --build-arg SOURCE_VERSION=$(git rev-parse HEAD) -t chakibmed/areobot:v3-pilot-i6-train .
# SOURCE_VERSION is the version the interface shows: the build context has no .git to read it from.
# To ship another model, set MODEL / MEDIUM_MODEL and let ml/Dockerfile.dockerignore through its files.
ARG NODE_VERSION=26-trixie-slim
ARG MODEL=v3-ppo-pilot-i6
ARG MEDIUM_MODEL=v2-ppo-val
ARG SOURCE_VERSION=unknown

# The server and web client compile to JavaScript, the same on every platform.
FROM --platform=$BUILDPLATFORM node:${NODE_VERSION} AS builder
RUN apt-get update && apt-get install -y --no-install-recommends python3 make g++ \
  && rm -rf /var/lib/apt/lists/*
WORKDIR /usr/src/app
COPY ["package.json", "package-lock.json", "./"]
RUN npm ci
COPY . .
ARG SOURCE_VERSION
RUN npm run build && rm -f assets/Prototype-ru.ttf assets/Prototype-pl.ttf

# Production dependencies are installed for the target platform.
FROM node:${NODE_VERSION} AS installprod
RUN apt-get update && apt-get install -y --no-install-recommends python3 make g++ \
  && rm -rf /var/lib/apt/lists/*
WORKDIR /usr/src/app
COPY ["package.json", "package-lock.json", "./"]
RUN npm ci --omit=dev
# Node runs one WebAssembly build of ONNX Runtime; the browser builds are most of its 140 MB.
RUN find node_modules/onnxruntime-web/dist -type f ! -name 'ort.node.min.js' ! -name 'ort.node.min.mjs' \
  ! -name 'ort-wasm-simd-threaded.mjs' ! -name 'ort-wasm-simd-threaded.wasm' -delete

FROM node:${NODE_VERSION} AS base
# Apply Debian security updates (e.g. openssl) and strip build-time package managers unused at runtime.
RUN apt-get update && apt-get upgrade -y --no-install-recommends \
  && rm -rf /var/lib/apt/lists/* \
    /usr/local/lib/node_modules/npm /usr/local/bin/npm /usr/local/bin/npx \
    /usr/local/lib/node_modules/corepack /usr/local/bin/corepack \
    /opt/yarn* /usr/local/bin/yarn /usr/local/bin/yarnpkg
WORKDIR /usr/src/app
COPY ["LICENSE", "package.json", "package-lock.json", "./"]
COPY --from=installprod /usr/src/app/node_modules ./node_modules
COPY --from=builder /usr/src/app/build ./build
COPY --from=builder /usr/src/app/assets ./assets
ARG MODEL
ARG MEDIUM_MODEL
COPY ["ml/models/${MODEL}/model.onnx", "ml/models/${MODEL}/cards.json", "ml/model/"]
COPY ["ml/models/${MEDIUM_MODEL}/model.onnx", "ml/models/${MEDIUM_MODEL}/cards.json", "ml/model-medium/"]
COPY ["ml/MODEL_CHECKSUMS.sha256", "ml/LICENSE-MODELS", "ml/"]
# The models' names, for the interface's debug tag: their source directories are not in the image.
RUN echo "${MODEL}" > ml/model/name && echo "${MEDIUM_MODEL}" > ml/model-medium/name
# Fails the build on SHA-256 mismatch (for checksummed models), invalid cards.json, or if ONNX Runtime cannot load both bundled models.
RUN node -e "(async () => {\
  const ort = require('onnxruntime-web'), fs = require('fs'), crypto = require('crypto');\
  ort.env.wasm.numThreads = 1;\
  const expected = Object.fromEntries(fs.readFileSync('ml/MODEL_CHECKSUMS.sha256', 'utf8').trim().split(String.fromCharCode(10)).map((l) => { const parts = l.trim().split(' ').filter(Boolean); return [parts[1], parts[0]]; }));\
  for (const [key, file] of [['ml/models/${MODEL}/model.onnx', 'ml/model/model.onnx'], ['ml/models/${MODEL}/cards.json', 'ml/model/cards.json'], ['ml/models/${MEDIUM_MODEL}/model.onnx', 'ml/model-medium/model.onnx'], ['ml/models/${MEDIUM_MODEL}/cards.json', 'ml/model-medium/cards.json']]) {\
    const buf = fs.readFileSync(file);\
    if (file.endsWith('.json')) { JSON.parse(buf.toString('utf8')); }\
    if (expected[key]) { const got = crypto.createHash('sha256').update(buf).digest('hex'); if (got !== expected[key]) { throw new Error('SHA-256 mismatch for ' + key + ': ' + got + ' != ' + expected[key]); } console.log(file, 'sha256 OK'); }\
  }\
  for (const p of ['ml/model/model.onnx', 'ml/model-medium/model.onnx']) {\
    const s = await ort.InferenceSession.create(fs.readFileSync(p));\
    console.log(p, 'loads:', s.inputNames.length, 'inputs');\
  }\
})().catch((err) => { console.error(err); process.exit(1); })"

RUN useradd --system --home-dir /usr/src/app tfm && mkdir db && chown tfm db
USER tfm

ENV TMBOT_MODEL=/usr/src/app/ml/model
ENV TMBOT_MODEL_MEDIUM=/usr/src/app/ml/model-medium
VOLUME /usr/src/app/db
EXPOSE 8080
CMD ["node", "build/src/server/server.js"]

# Opt-in human move recording image (no bot move suggestions; TMBOT_SHARE stays off by default).
FROM base AS train
ARG SOURCE_VERSION=unknown
LABEL org.opencontainers.image.title="areobot-train" \
      org.opencontainers.image.description="Local RL bot opponents (Easy / Medium / Hard) with opt-in human move recording (no move suggestions) for open-source Terraforming Mars" \
      org.opencontainers.image.source="https://github.com/chakib-belgaid/terraforming-mars/tree/areobot" \
      org.opencontainers.image.revision="${SOURCE_VERSION}" \
      org.opencontainers.image.documentation="https://github.com/chakib-belgaid/terraforming-mars/blob/areobot/LICENSE"
ENV TMBOT_RECORD=/usr/src/app/db/human-decisions.jsonl

# Default zero-recording play image (`TMBOT_RECORD` unset: recording, consent UI, and Train AI stay off).
FROM base AS play
ARG SOURCE_VERSION=unknown
LABEL org.opencontainers.image.title="areobot" \
      org.opencontainers.image.description="Local RL bot opponents (Easy / Medium / Hard) for open-source Terraforming Mars" \
      org.opencontainers.image.source="https://github.com/chakib-belgaid/terraforming-mars/tree/areobot" \
      org.opencontainers.image.revision="${SOURCE_VERSION}" \
      org.opencontainers.image.documentation="https://github.com/chakib-belgaid/terraforming-mars/blob/areobot/LICENSE"
