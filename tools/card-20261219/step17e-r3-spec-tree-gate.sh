#!/usr/bin/env bash
# Step 17e (R3 P4 gate): the end-to-end tree gate — spec_equals_plain with
# SPEC_TREE=1. It runs tree rounds through the same generate() path serving
# uses and compares the tokens with plain decoding: greedy, sampled and with
# penalties, forced rejections on, reason + copy prompts, 192 tokens. The
# frozen-state gates (tree_attn / tree_gdn / tree_ple / tree_commit) and the
# serving probe (step 17b-1, both seeds identical) already pass; this is the
# last parity gate before the P4 A/B.
#
# The test refuses to start while a Wayland compositor runs (it reset the GPU
# next to the desktop, docs/TODO-history.md 2026-12-05), so step 17b-2 skips
# it on the desktop. This script follows tools/console-repro.sh's rules: from
# a desktop terminal it tells you to switch consoles; from a text console it
# offers to end the background desktop session, then runs. No reset forensics
# (no devcoredump loop, no clock pinning — this is a correctness gate, not a
# repro or a bench).
#
#   From the desktop:  Ctrl+Alt+F3, log in, run this script (it ends the
#                      desktop session for you, after asking).
#   Or log out first, Ctrl+Alt+F3, log in, run it — no prompt then.
#
# Results: $OUT/p4b-host-gate.log (the test's full output).
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

# --- card state (bench/PROTOCOL.md rules 1–2), minus the server build: this
# gate is a cargo test, not a serving bench.
[[ -f "$MAD_ENGINE_MODEL" ]] || die "model not found: $MAD_ENGINE_MODEL (set MAD_ENGINE_MODEL)"
if systemctl --user is-active --quiet llama-swap.service; then
    die "llama-swap is running: run \`llm down\` first"
fi
gpu=/sys/class/drm/card1/device
vram_mib=$(($(<"$gpu/mem_info_vram_used") / 1048576))
((vram_mib <= 3072)) || die "VRAM holds $vram_mib MiB: more than the desktop, free the card first"
mkdir -p "$OUT"

# --- the console: the guard aborts next to a compositor (spec.rs checks the
# same process list; SPEC_ON_DESKTOP=1 would override, but the 2026-12-05
# resets are exactly why the gate wants the card to itself).
compositors='Hyprland|sway|kwin_wayland|gnome-shell|niri|river|labwc|weston'
if pgrep -x "$compositors" >/dev/null; then
    if [[ -n ${WAYLAND_DISPLAY:-}${DISPLAY:-} ]] || [[ ${XDG_SESSION_TYPE:-} != tty ]]; then
        echo "This terminal is inside the desktop; the test guard aborts there." >&2
        echo "Switch to a text console (Ctrl+Alt+F3), log in there, and run:" >&2
        echo "  $REPO_ROOT/tools/card-20261219/step17e-r3-spec-tree-gate.sh" >&2
        exit 1
    fi
    # Switching to a text console does not end the desktop: the compositor keeps
    # running on tty1 (console-repro.sh, same rules).
    echo "The compositor is still running in the background (switching consoles does not log it out)."
    read -r -p "End the desktop session now? All open desktop programs close, unsaved work is lost. [y/N] " a
    [[ $a == [yY] ]] || { echo "not starting; log out of the desktop and run again."; exit 1; }
    for s in $(loginctl list-sessions --no-legend | awk -v u="$(id -un)" '$3 == u {print $1}'); do
        [[ $s == "${XDG_SESSION_ID:-}" ]] && continue
        case "$(loginctl show-session "$s" -p Type --value)" in
            wayland | x11) loginctl terminate-session "$s" ;;
        esac
    done
    for _ in $(seq 10); do pgrep -x "$compositors" >/dev/null || break; sleep 1; done
    if pgrep -x "$compositors" >/dev/null; then pkill -x "$compositors"; sleep 3; fi
    pgrep -x "$compositors" >/dev/null && die "the compositor did not stop, not starting"
    sleep 3 # let the driver release the desktop's buffers before the test loads the model
fi

echo "Building the test binary…"
cargo test --offline --release -p engine --test spec --no-run 2>&1 | tail -2

echo "=== R3 SPEC_TREE gate: spec_equals_plain (greedy, sampled, penalties; reason, copy; 192 tokens) ==="
echo "commit $(git rev-parse --short HEAD)$(git diff --quiet || echo +), VRAM ${vram_mib} MiB, $(date '+%F %T')" \
    | tee "$OUT/p4b-host-gate.log"
rc=0
SPEC_TREE=1 SPEC_MODES=greedy,sampled,penalties SPEC_DEPTHS=2 SPEC_SUFFIX= \
SPEC_PROMPTS=reason,copy SPEC_N=192 \
timeout "${SPEC_TIMEOUT:-1800}" \
    cargo test --offline --release -p engine --test spec spec_equals_plain -- \
    --exact --ignored --nocapture --test-threads=1 2>&1 | tee -a "$OUT/p4b-host-gate.log" || rc=$?

echo
echo "gate exit $rc — send $OUT/p4b-host-gate.log back (then \`llm up\` when done with the card)."
exit "$rc"