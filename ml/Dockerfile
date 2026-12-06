# The game server with tmbot playing the seats named "tmbot...", in one image, without Python.
#
# Build from the repository root (the model is copied from ml/models/v3-ppo-pilot-i6):
#   docker build -f ml/Dockerfile --build-arg SOURCE_VERSION=$(git rev-parse HEAD) -t tmbot .
# SOURCE_VERSION is the version the interface shows: the build context has no .git to read it from.
# To ship another model, set MODEL and let ml/Dockerfile.dockerignore through its files.
ARG NODE_VERSION=26-trixie-slim
ARG MODEL=v3-ppo-pilot-i6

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
COPY ["ml/models/${MODEL}/model.onnx", "ml/models/${MODEL}/cards.json", "ml/model/"]
# The model's name, for the interface's debug tag: the directory it came from is not in the image.
RUN echo "${MODEL}" > ml/model/name
# Fails the build if ONNX Runtime cannot load the model with the files kept above.
RUN node -e "require('onnxruntime-web').InferenceSession.create(require('fs').readFileSync('ml/model/model.onnx'))\
  .then((s) => console.log('model loads:', s.inputNames.length, 'inputs'))"

RUN useradd --system --home-dir /usr/src/app tfm && mkdir db && chown tfm db
USER tfm

ENV TMBOT_MODEL=/usr/src/app/ml/model
# People's decisions, for fine-tuning the model: see "Record people's games" in ml/README.md.
ENV TMBOT_RECORD=/usr/src/app/db/human-decisions.jsonl
VOLUME /usr/src/app/db
EXPOSE 8080
CMD ["node", "build/src/server/server.js"]
