#!/bin/sh
# attach-mad-server.sh — attach to the mad-engine serving route's TUI.
#
# tools/card-cycle.sh restores the route inside a screen (or tmux) session named
# `mad-engine` so its TUI stays alive and attachable; this script is the reconnect:
#   screen -x  → several terminals can watch the same TUI at once
#   tmux       → falls back to tmux attach
# If no session exists, it prints the newest restore log instead.
set -u
if command -v screen >/dev/null 2>&1 && screen -list 2>/dev/null | grep -q "mad-engine"; then
    exec screen -x mad-engine
elif command -v tmux >/dev/null 2>&1 && tmux has-session -t mad-engine 2>/dev/null; then
    exec tmux attach -t mad-engine
fi
echo "no mad-engine session running."
echo "newest restore log: $(ls -t /home/sn/ai-models/MAD-Engine/bench/results/card-cycle-*/restore.log 2>/dev/null | head -1)"
exit 1