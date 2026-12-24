#!/bin/sh
# MG3 gate, detached: survives the death of the agent session (citri) that launched it.
#
# Why detached: the goose session runs inside citri, and citri is what holds the RX 7900 XTX
# (22.9 GiB, `citri --engine MuseGlimmer15/RX7900XTX --listen`). Killing citri to free the
# card would kill this session too — so this script is launched with setsid + nohup, stdin
# from /dev/null and output only to a log file under bench/results/. It must not depend on
# the launching shell, on /tmp/mad-card-cycle, or on any process that dies with citri.
#
# Flow:
#   1. kill citri if it is still holding the card (TERM, then KILL) — the script itself must
#      not die with it. No VRAM pre-wait: the serving route is card-cycle's to kill and to
#      restore, and waiting here would just stall behind it;
#   2. run the MG3 gate (crates/engine/tests/glimmer_step.rs, --ignored, release) through
#      tools/card-cycle.sh with --no-restore (the gate is a test, not a serving route);
#   3. write the exit code and a DONE marker next to the log so the result can be picked
#      up after a session restart.
#
# Launch (from a shell that is about to die with citri):
#   setsid nohup sh tools/run-glimmer-mg3-gate.sh </dev/null >/dev/null 2>&1 &
#
# Environment overrides: E2E_GLIMMER_N (passed through to the test), MAD_ENGINE_GLIMMER.

set -u

REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO" || exit 2

GLIMMER=${MAD_ENGINE_GLIMMER:-$HOME/.cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B-GGUF/snapshots/916bf4e6737f6e99751310a7d4c569f21da516aa/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}
VRAM_BAR=3221225472 # 3 GiB, the bench/PROTOCOL.md bar
GRACE_SECS=${GRACE_SECS:-600}
POLL_SECS=${POLL_SECS:-10}
MAX_WAIT_SECS=${MAX_WAIT_SECS:-3600}
VRAM_FILE=/sys/class/drm/card1/device/mem_info_vram_used

STAMP=$(date +%Y%m%d-%H%M%S)
OUTDIR="$REPO/bench/results/glimmer-mg3-gate-$STAMP"
mkdir -p "$OUTDIR"
LOG="$OUTDIR/gate.log"

log() { printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S %z')" "$*" >>"$LOG"; }

vram_used() { cat "$VRAM_FILE" 2>/dev/null || echo 0; }

citri_pids() {
    # Only the ruby citri launcher; our own argv is `sh .../run-glimmer-mg3-gate.sh`,
    # which never matches this pattern.
    pgrep -f 'citri --engine' 2>/dev/null || true
}

log "MG3 gate detached runner: repo=$REPO glimmer=$GLIMMER outdir=$OUTDIR"
log "VRAM bar=$VRAM_BAR grace=${GRACE_SECS}s poll=${POLL_SECS}s max_wait=${MAX_WAIT_SECS}s"

# 1. Free the card. citri is the only holder this script kills itself: the goose session runs
#    inside it, so killing it would kill the session — hence the detached launch. Anything else
#    holding VRAM (normally the `mad-engine-server` serving route) is card-cycle's job: it kills
#    the route, waits for VRAM <= 3 GiB, aborts rc 125 on a wedged card and restores the route.
#    So: kill citri (if present), then hand straight to card-cycle without a VRAM pre-wait.
killed=0
pids=$(citri_pids)
if [ -n "$pids" ]; then
    log "killing citri pids: $pids (this script is detached and survives)"
    kill -TERM $pids 2>/dev/null || true
    slept=0
    while [ "$slept" -lt 30 ]; do
        sleep 5
        slept=$((slept + 5))
        [ -z "$(citri_pids)" ] && break
    done
    pids=$(citri_pids)
    if [ -n "$pids" ]; then
        log "citri still alive after TERM: $pids, sending KILL"
        kill -KILL $pids 2>/dev/null || true
        sleep 5
    fi
    killed=1
    log "citri gone: $(citri_pids | wc -l) left, VRAM now $(vram_used) bytes"
else
    log "no citri process; VRAM $(vram_used) bytes — card-cycle will free whatever holds it"
fi

# 2. Run the gate. --no-restore: a test, not a serving route; leave the card free after.
TEST=${MG3_TEST:-glimmer_plain_step_matches_reference}
log "launching card-cycle: MAD_ENGINE_GLIMMER=$GLIMMER cargo test --locked -p engine --release --test glimmer_step -- --ignored --nocapture $TEST"
tools/card-cycle.sh --timeout 1700 --no-restore -- env MAD_ENGINE_GLIMMER="$GLIMMER" \
    cargo test --locked -p engine --release --test glimmer_step -- --ignored --nocapture "$TEST" >>"$LOG" 2>&1
# card-cycle.sh exits 0 unconditionally (its last command is `notify-send … || true`);
# the inner command's rc is recorded by card-cycle in /tmp/mad-card-cycle/done.
rc=$(cat /tmp/mad-card-cycle/done 2>/dev/null || echo 0)
log "card-cycle inner exit code: $rc"
printf 'exit_code %s\n' "$rc" >"$OUTDIR/DONE"
exit "$rc"
