# The game server with tmbot playing the seats named "tmbot...", in one image.
#
# Build from the repository root (the model is copied from ml/models/all-3):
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

FROM node:${NODE_VERSION}
RUN apt-get update && apt-get install -y --no-install-recommends python3 \
  && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

WORKDIR /usr/src/app
COPY ["ml/pyproject.toml", "ml/uv.lock", "ml/"]
RUN cd ml && UV_PROJECT_ENVIRONMENT=/opt/tmbot UV_PYTHON_DOWNLOADS=never UV_NO_CACHE=1 \
  uv sync --frozen --no-dev --no-install-project --python /usr/bin/python3

COPY ["package.json", "package-lock.json", "./"]
COPY --from=installprod /usr/src/app/node_modules ./node_modules
COPY --from=builder /usr/src/app/build ./build
COPY --from=builder /usr/src/app/assets ./assets
COPY ml/tmbot ml/tmbot
COPY ml/models/all-3 ml/model
COPY ml/docker-entrypoint.sh /usr/local/bin/tmbot-entrypoint

RUN useradd --system --home-dir /usr/src/app tfm && mkdir db && chown tfm db
USER tfm

ENV TMBOT_MODEL=/usr/src/app/ml/model
VOLUME /usr/src/app/db
EXPOSE 8080
ENTRYPOINT ["tmbot-entrypoint"]
