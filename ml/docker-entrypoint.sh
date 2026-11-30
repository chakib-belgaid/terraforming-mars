#!/bin/sh
# Starts the model service in the background, then the game server, which asks it to play every
# seat named "tmbot...". While the service is down, those seats play with the built-in heuristic.
set -e
cd /usr/src/app/ml
/opt/tmbot/bin/python -m tmbot.serve "$TMBOT_MODEL" --port 8765 &
cd /usr/src/app
export TMBOT_URL="${TMBOT_URL:-http://127.0.0.1:8765}"
exec node build/src/server/server.js
