#!/bin/sh
# Start the route watchdog in its own screen session, idempotently — safe for autostart.
# tools/route-watchdog.sh is the loop; this wrapper only guards against a second copy
# (screen -ls lists the session as "PID.mad-watchdog").
if screen -ls 2>/dev/null | grep -q 'mad-watchdog'; then
    exit 0
fi
cd "$(dirname "$0")/.." && exec screen -dmS mad-watchdog tools/route-watchdog.sh