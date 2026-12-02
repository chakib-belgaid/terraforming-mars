# The game server with tmbot playing the seats named "tmbot...", in one image, without Python.
#
# Build from the repository root (the model is copied from ml/models/mix-1):
#   docker build -f ml/Dockerfile -t tmbot .
ARG NODE_VERSION=26-trixie-slim

# The server and web client compile to JavaScript, the same on every platform.
FROM --platform=$BUILDPLATFORM node:${NODE_VERSION} AS builder
RUN apt-get update && apt-get install -y --no-install-recommends python3 make g++ \
  && rm -rf /var/lib/apt/lists/*
WORKDIR /usr/src/app
COPY ["package.json", "package-lock.json", "./"]
RUN npm ci
COPY . .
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
COPY ["ml/models/mix-1/model.onnx", "ml/models/mix-1/cards.json", "ml/model/"]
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
