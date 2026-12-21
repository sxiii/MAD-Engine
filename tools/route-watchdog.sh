#!/bin/sh
# route-watchdog.sh — keeps the serving route up, independent of any agent session.
#
# Runs the captured route (from /tmp/mad-card-cycle/restore-cmdline + restore-env) in a
# foreground restart loop: while the port is down AND no card cycle is pending, it starts
# the server again. A sanctioned tools/card-cycle.sh run owns the card during its pending
# window (the marker /tmp/mad-card-cycle/pending), so the watchdog stays quiet then and
# never fights the cycle for the GPU; when the cycle's own restore fails, the watchdog is
# the net under it (2026-12-21: two outages where the route stayed down after a bad
# restore — this loop makes that state self-healing).
#
# Guards:
#   - never starts while a mad-engine-server process exists (it may still be loading;
#     the port only serves once the model is up)
#   - waits for VRAM to free (bar: same as card-cycle's kill bar) before launching
#   - a route that dies within 30 s of a launch (bad args, OOM) gets a 60 s cooldown
#     instead of a tight restart loop
#   - --hud is appended only when the captured cmdline lacks it — args.rs rejects
#     duplicate options (the 2026-12-21 restore outage)
#
# Start once per login (idles harmlessly while the route is up):
#   screen -dmS mad-watchdog tools/route-watchdog.sh
# Watch it:  screen -r mad-watchdog   (detach: Ctrl-A d)
# Stop it:   screen -S mad-watchdog -X quit
#
# Env overrides: WATCHDOG_PORT (default 18090), WATCHDOG_INTERVAL (default 10 s).

STATE=${WATCHDOG_STATE:-/tmp/mad-card-cycle}
PORT=${WATCHDOG_PORT:-18090}
INTERVAL=${WATCHDOG_INTERVAL:-10}
VRAM_BAR=3221225472
VRAM_NODE=/sys/class/drm/card1/device/mem_info_vram_used

log() { echo "[$(date -Is)] $*"; }

up() { curl -sf --max-time 2 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; }

log "watchdog up: watching :$PORT every ${INTERVAL}s (state $STATE)"
while :; do
    # a sanctioned cycle owns the card while its pending marker exists
    if [ -e "$STATE/pending" ]; then
        sleep "$INTERVAL"
        continue
    fi
    if up; then
        sleep "$INTERVAL"
        continue
    fi
    # a server process may still be loading — the port only serves once the model is up
    if pgrep -f 'target/release/mad-engine-server' >/dev/null 2>&1; then
        sleep "$INTERVAL"
        continue
    fi
    # wait for VRAM to free before launching (a dead server may still hold it briefly)
    used=0
    for _ in $(seq 1 60); do
        used=$(cat "$VRAM_NODE" 2>/dev/null || echo 0)
        [ "$used" -le "$VRAM_BAR" ] && break
        sleep 1
    done
    if [ "$used" -gt "$VRAM_BAR" ]; then
        log "VRAM still $used bytes after 60 s; retrying"
        sleep "$INTERVAL"
        continue
    fi
    if [ ! -s "$STATE/restore-cmdline" ]; then
        log "route down but no captured cmdline in $STATE/restore-cmdline; idling"
        sleep 60
        continue
    fi
    cmd=$(head -1 "$STATE/restore-cmdline")
    case " $cmd " in
        *--hud*) ;;
        *) cmd="$cmd --hud" ;;
    esac
    log "route down; restarting: $cmd"
    start=$(date +%s)
    (
        [ -s "$STATE/restore-env" ] && { set -a; . "$STATE/restore-env"; set +a; }
        eval "$cmd"
    )
    rc=$?
    end=$(date +%s)
    log "route exited rc=$rc after $((end - start)) s"
    # fast-fail guard: bad args or an early OOM would otherwise restart every interval
    if [ $((end - start)) -lt 30 ]; then
        log "fast failure; cooling down 60 s"
        sleep 60
    else
        sleep "$INTERVAL"
    fi
done