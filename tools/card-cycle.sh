#!/bin/sh
# card-cycle.sh — free the card, run a GPU command, restore the serving route, wake goose.
#
# Usage:
#   tools/card-cycle.sh [--detach] [--timeout SECS] [--restore SCRIPT | --no-restore] -- CMD...
#
#   --detach         run the cycle in the background (nohup) and return at once; the shell
#                    tool call ends while the test runs
#   --timeout SECS   `timeout` for CMD (default 1800)
#   --restore SCRIPT script that brings the serving route back (overrides the captured route)
#   --no-restore     leave the card free after the run
#
# Flow:
#   1. capture the running mad-engine-server's cmdline and engine env (MAD_ENGINE_*, PF_*,
#      KV_Q8, HF_*) so the route comes back with its own configuration — the 2026-12-21
#      incident restored a 262144 route over a killed 1048576 one,
#   2. killall mad-engine-server, wait until VRAM is at or below 3 GiB (the tools/bench-b7.sh
#      bar, read from /sys/class/drm/card1/device/mem_info_vram_used), at most 60 s. If VRAM
#      does not free, abort with rc 125 without running anything: a stuck card means the
#      driver is wedged (see the 2026-12-21 GPU-reset incident), not that we should pile on,
#   3. run CMD under `timeout`, everything into bench/results/card-cycle-<stamp>/cycle.log,
#   4. bring the route back (captured cmdline with its env, or --restore SCRIPT, or the
#      default tools/run-qwen4-online-262k.sh) and wait for /v1/models on :18090, at most 300 s,
#   5. write /tmp/mad-card-cycle/{done,summary}, drop `pending`, notify-send.
#
# Wake-up: while /tmp/mad-card-cycle/pending exists, the mad-card-cycle Stop hook (a goose
# plugin, ~/.agents/plugins/mad-card-cycle) blocks the session's turn instead of ending it,
# so the goose session continues by itself when the cycle is over. The hook is passive
# without `pending`.
set -u

REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
STATE=/tmp/mad-card-cycle
TIMEOUT=1800
VRAM_BAR=3221225472 # 3 GiB
DEFAULT_RESTORE="$REPO/tools/run-qwen4-online-262k.sh"

DETACH=0
for arg in "$@"; do
    [ "$arg" = "--detach" ] && DETACH=1
done
if [ "$DETACH" = 1 ] && [ "${CARD_CYCLE_INNER:-0}" != 1 ]; then
    mkdir -p "$STATE"
    CARD_CYCLE_INNER=1 nohup sh "$0" "$@" >>"$STATE/boot.log" 2>&1 &
    echo "card cycle started (pid $!), state in $STATE"
    exit 0
fi

CMD=""
RESTORE_MODE=auto # auto | script | none
RESTORE_SCRIPT=$DEFAULT_RESTORE
while [ $# -gt 0 ]; do
    case "$1" in
    --detach)
        shift
        ;;
    --timeout)
        TIMEOUT=$2
        shift 2
        ;;
    --restore)
        RESTORE_MODE=script
        RESTORE_SCRIPT=$2
        shift 2
        ;;
    --no-restore)
        RESTORE_MODE=none
        shift
        ;;
    --)
        shift
        break
        ;;
    *) break ;;
    esac
done
CMD=$*
[ -n "$CMD" ] || {
    echo "usage: card-cycle.sh [--detach] [--timeout SECS] [--restore SCRIPT|--no-restore] -- CMD..." >&2
    exit 2
}

mkdir -p "$STATE"
exec 9>"$STATE/lock"
if ! flock -n 9 && [ -f "$STATE/pending" ]; then
    echo "another card cycle is running; see $STATE/pending" >&2
    exit 1
fi
# A stale lock is possible: a restore child of an earlier cycle kept the lock fd alive
# (closed from now on with 9>&-). With no `pending` marker, carry on — this cycle kills
# the old route anyway, which releases the fd.

# 1. capture the running route before killing it. pgrep -f, not -x: the kernel truncates
# comm to 15 chars ("mad-engine-serv"), so -x on the full name never matches. Filter by
# the real executable: a screen/sh wrapper whose -c string mentions the binary path also
# matches -f, and capturing the wrapper restores a nested screen instead of the route
# (2026-12-21 incident).
: >"$STATE/restore-cmdline"
: >"$STATE/restore-env"
SERVER_BIN=$REPO/target/release/mad-engine-server
for p in $(pgrep -f 'target/release/mad-engine-server' 2>/dev/null); do
    # A rebuilt binary leaves the running route's exe as "... (deleted)": strip the
    # suffix so the capture still matches — otherwise the route is not captured and
    # the restore falls back to the default script, bringing up the wrong config
    # (the 2026-12-21 wrong-config incident in reverse).
    exe=$(readlink -f "/proc/$p/exe" 2>/dev/null)
    exe=${exe%" (deleted)"}
    [ "$exe" = "$SERVER_BIN" ] || continue
    tr '\0' ' ' <"/proc/$p/cmdline" >>"$STATE/restore-cmdline" 2>/dev/null
    echo >>"$STATE/restore-cmdline"
    tr '\0' '\n' <"/proc/$p/environ" 2>/dev/null |
        grep -E '^(MAD_ENGINE_|PF_|KV_Q8|HF_)' >>"$STATE/restore-env" || true
done
[ -s "$STATE/restore-cmdline" ] &&
    echo "captured route: $(head -1 "$STATE/restore-cmdline")" ||
    echo "no mad-engine-server was running; restore will use the default script"

STAMP=$(date +%Y%m%d-%H%M%S)
LOGDIR=$REPO/bench/results/card-cycle-$STAMP
mkdir -p "$LOGDIR"
echo "$LOGDIR" >"$STATE/logdir"
echo "pending: $(date -Is) | $CMD" >"$STATE/pending"

rc=0
{
    echo "# card cycle $STAMP | timeout ${TIMEOUT}s | cmd: $CMD"
    pkill -f 'target/release/mad-engine-server' 2>/dev/null &&
        echo "killed mad-engine-server" || echo "no mad-engine-server to kill"
    used=0
    for _ in $(seq 1 60); do
        used=$(cat /sys/class/drm/card1/device/mem_info_vram_used 2>/dev/null || echo 0)
        [ "$used" -le "$VRAM_BAR" ] && break
        sleep 1
    done
    echo "VRAM after kill: $used bytes (bar $VRAM_BAR)"
    if [ "$used" -gt "$VRAM_BAR" ]; then
        # 2026-12-21: a wedged card after a GPU reset does not free; running into it faults
        # the shader ring and takes the desktop session down. Abort instead.
        echo "VRAM did not free within 60 s; aborting without running the command (rc 125)."
        echo "If this follows a GPU reset, the card needs a reboot before the next launch."
        rc=125
    else
        echo "# --- command ---"
        timeout "$TIMEOUT" sh -c "$CMD"
        rc=$?
        echo "# --- command rc=$rc ---"
        if [ "$RESTORE_MODE" != none ]; then
            echo "# --- restore ---"
            RESTORE_CMD=""
            if [ "$RESTORE_MODE" = script ]; then
                RESTORE_CMD="sh '$RESTORE_SCRIPT'"
            elif [ -s "$STATE/restore-cmdline" ]; then
                # bring the killed route back with its own arguments and engine env; --hud so the
                # control center draws inside the screen session (auto-detection needs a TTY, and
                # `screen -dmS` is detached) — user request 2026-12-21. Append --hud only when the
                # captured cmdline lacks it: args.rs rejects duplicate options ('duplicate --hud'),
                # and every captured cmdline ends with --hud after the first restored cycle, so
                # appending blindly killed the restore (2026-12-21 03:46 outage: route stayed
                # down until a manual restart).
                CAPTURED_CMD=$(head -1 "$STATE/restore-cmdline")
                case " $CAPTURED_CMD " in
                    *--hud*) ;;
                    *) CAPTURED_CMD="$CAPTURED_CMD --hud" ;;
                esac
                # the stats dashboard (--web, a second port at the API port + 1) so the web UI is
                # up after an auto-restore too (user request 2026-12-21); append only when the
                # captured cmdline lacks it — args.rs rejects duplicate options, and `--web-port`
                # must not count as `--web` (the token match needs the trailing space).
                case " $CAPTURED_CMD " in
                    *" --web "*) ;;
                    *) CAPTURED_CMD="$CAPTURED_CMD --web" ;;
                esac
                RESTORE_CMD="set -a; . '$STATE/restore-env'; set +a; $CAPTURED_CMD"
            else
                RESTORE_CMD="sh '$DEFAULT_RESTORE'"
            fi
            # keep the route's TUI attachable (user request 2026-12-21): a screen (or tmux)
            # session named mad-engine runs the restore. NO `| tee` here: the HUD draws only
            # when stdout is a tty (hud.rs checks isatty(0)&&isatty(1)); a tee pipe makes
            # isatty(1)=false and the HUD never starts, and tee block-buffers its ANSI frames
            # anyway (2026-12-21: invisible-HUD incident). Engine logs still land in
            # /tmp/mad-engine-server-hud.log (HUD dup2's stderr there) and screen keeps scrollback.
            # `exec 9>&-` in every child: the restore must not inherit the lock fd, or the
            # running server holds the lock and blocks the next cycle (2026-12-21 incident).
            # Clear a stale session of the same name first, or screen/tmux duplicates it.
            screen -S mad-engine -X quit 2>/dev/null
            tmux kill-session -t mad-engine 2>/dev/null
            # -L -Logfile: keep a file copy of the restore output beside cycle.log (the screen
            # branch used to leave no log, so a failed restore only said "see restore.log" for a
            # file that did not exist — 2026-12-21 incident).
            if command -v screen >/dev/null 2>&1; then
                screen -dmS mad-engine -L -Logfile "$LOGDIR/restore.log" \
                    sh -c "exec 9>&-; $RESTORE_CMD"
            elif command -v tmux >/dev/null 2>&1; then
                tmux new-session -ds mad-engine sh -c "exec 9>&-; $RESTORE_CMD"
            else
                nohup sh -c "exec 9>&-; $RESTORE_CMD" >"$LOGDIR/restore.log" 2>&1 9>&- &
            fi
            for _ in $(seq 1 300); do
                curl -sf --max-time 2 http://127.0.0.1:18090/v1/models >/dev/null 2>&1 && break
                sleep 1
            done
            curl -sf --max-time 2 http://127.0.0.1:18090/v1/models >/dev/null 2>&1 &&
                echo "restore served on :18090" ||
                echo "restore NOT served after 300 s; see $LOGDIR/restore.log"
        fi
    fi
} >"$LOGDIR/cycle.log" 2>&1

tail -n 20 "$LOGDIR/cycle.log" >"$STATE/summary"
echo "$rc" >"$STATE/done"
rm -f "$STATE/pending"
notify-send "mad card cycle" "rc=$rc — $LOGDIR/cycle.log" 2>/dev/null || true
echo "card cycle done: rc=$rc, log $LOGDIR/cycle.log"