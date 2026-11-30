#!/bin/sh
# Starts the model service in the background, then the game server, which asks it to play every
# seat named "tmbot...". While the service is down, those seats play with the built-in heuristic.
set -e
cd /usr/src/app/ml
/opt/tmbot/bin/python -m tmbot.serve "$TMBOT_MODEL" --port 8765 &

# Waits for the model so its startup line comes before the game server's, and stops waiting if the
# service exits (it is not reaped here, so an exited service is a zombie).
/opt/tmbot/bin/python - "$!" <<'EOF' || echo "tmbot: the model service is not up; tmbot seats use the built-in heuristic"
import sys, time, urllib.request

def running(pid):
    try:
        with open(f"/proc/{pid}/stat") as stat:
            return stat.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False

for _ in range(240):
    try:
        urllib.request.urlopen("http://127.0.0.1:8765/health", timeout=1)
        break
    except OSError:
        if not running(sys.argv[1]):
            raise SystemExit(1)
        time.sleep(0.5)
else:
    raise SystemExit(1)
EOF
echo "tmbot: port 8765 is internal to the container. Open the game on the host port published for 8080, e.g. http://localhost:8080/new-game"

cd /usr/src/app
export TMBOT_URL="${TMBOT_URL:-http://127.0.0.1:8765}"
exec node build/src/server/server.js
