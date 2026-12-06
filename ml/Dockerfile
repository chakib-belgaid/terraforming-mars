# The game server with tmbot playing the seats named "tmbot...", in one image, without Python.
#
# Build from the repository root (copies Hard from ml/models/v3-ppo-pilot-i6 and Medium from
# ml/models/v2-ppo-val; Easy uses the built-in heuristic):
#   docker build -f ml/Dockerfile --build-arg SOURCE_VERSION=$(git rev-parse HEAD) -t tmbot .
# SOURCE_VERSION is the version the interface shows: the build context has no .git to read it from.
# To ship another model, set MODEL / MEDIUM_MODEL and let ml/Dockerfile.dockerignore through its files.
ARG NODE_VERSION=26-trixie-slim
ARG MODEL=v3-ppo-pilot-i6
ARG MEDIUM_MODEL=v2-ppo-val

# The server and web client compile to JavaScript, the same on every platform.
FROM --platform=$BUILDPLATFORM node:${NODE_VERSION} AS builder
RUN apt-get update && apt-get install -y --no-install-recommends python3 make g++ \
  && rm -rf /var/lib/apt/lists/*
WORKDIR /usr/src/app
COPY ["package.json", "package-lock.json", "./"]
RUN npm ci
COPY . .
ARG SOURCE_VERSION
RUN npm run build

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

FROM node:${NODE_VERSION}
WORKDIR /usr/src/app
COPY ["package.json", "package-lock.json", "./"]
COPY --from=installprod /usr/src/app/node_modules ./node_modules
COPY --from=builder /usr/src/app/build ./build
COPY --from=builder /usr/src/app/assets ./assets
ARG MODEL
ARG MEDIUM_MODEL
COPY ["ml/models/${MODEL}/model.onnx", "ml/models/${MODEL}/cards.json", "ml/model/"]
COPY ["ml/models/${MEDIUM_MODEL}/model.onnx", "ml/models/${MEDIUM_MODEL}/cards.json", "ml/model-medium/"]
COPY ["ml/MODEL_CHECKSUMS.sha256", "ml/"]
# The models' names, for the interface's debug tag: their source directories are not in the image.
RUN echo "${MODEL}" > ml/model/name && echo "${MEDIUM_MODEL}" > ml/model-medium/name
# Fails the build if ONNX Runtime cannot load both bundled models with the files kept above.
RUN node -e "const ort = require('onnxruntime-web'), fs = require('fs');\
  Promise.all(['ml/model/model.onnx', 'ml/model-medium/model.onnx'].map((p) =>\
    ort.InferenceSession.create(fs.readFileSync(p)).then((s) => console.log(p, 'loads:', s.inputNames.length, 'inputs'))))"

RUN useradd --system --home-dir /usr/src/app tfm && mkdir db && chown tfm db
USER tfm

ENV TMBOT_MODEL=/usr/src/app/ml/model
ENV TMBOT_MODEL_MEDIUM=/usr/src/app/ml/model-medium
# People's decisions, for fine-tuning the model: see "Record people's games" in ml/README.md.
ENV TMBOT_RECORD=/usr/src/app/db/human-decisions.jsonl
VOLUME /usr/src/app/db
EXPOSE 8080
CMD ["node", "build/src/server/server.js"]
