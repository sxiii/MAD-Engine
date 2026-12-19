#!/usr/bin/env bash
# Step 16 (R3 P3 gate): the tree window's attention against plain decoding, bit for bit.
#
# P3 (commit after 0741170) gave the attention kernels the tree: prep/score/top-k/sparse read the
# tree marker (step word 13) and the per-column positions (words 14..17, [0, 1, 1, 2]); the alt
# (column 2) keeps its K/V, pooled block and raw key in a scratch slot (AttnScratch::tkv) because
# it shares d1's position; the score kernels override the pooled-block read for column 2 when that
# block closes inside the window (pooled_x — the collision d2's branch must not see); and the
# [0, 2] conversion fix-up (attn_prep workgroup 23) copies the alt's K/V into cell pos0+1 on the
# step after a tree commit. The chain arithmetic is textually untouched, so the flag-off path is
# bit-identical by construction — the chain gates below prove it.
#
#   * tree_attn — the whole attention layer on the tree window vs four plain one-column records
#     from the same cache snapshot: every column's out row (and prep q/iq) bit-identical, the
#     cache byte-identical to the plain chain's, the scratch's K/V equal to the plain alt's cell,
#     and the fix-up restoring the alt's K/V after a [0, 2] commit. All four (cache format, score
#     form) combinations in one process (the weights load once — they have no Drop).
#   * tree_win (three tests, one per process) — the P2 GDN/PLE gates must stay green.
#   * window_vs_steps (F16 + Q8_0) and mv_cols — the chain gates must stay green: the P3 kernels
#     cannot have moved the flag-off path.
#
# Needs the card free (<= 3 GiB of desktop VRAM); free it with `llm down` first. For a faster
# smoke run set WIN_N (e.g. WIN_N=300).
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

# Bit-gate prep: the safety checks only — no server build, no clock pinning (this gate is
# bit-exact, not a timing measurement). Mirrors card_prepare's checks (bench/PROTOCOL.md 1–2).
[[ -f "$MAD_ENGINE_MODEL" ]] || die "model not found: $MAD_ENGINE_MODEL (set MAD_ENGINE_MODEL)"
if systemctl --user is-active --quiet llama-swap.service; then
    die "llama-swap is running: run \`llm down\` first"
fi
gpu=/sys/class/drm/card1/device
vram_mib=$(($(<"$gpu/mem_info_vram_used") / 1048576))
((vram_mib <= 3072)) || die "VRAM holds $vram_mib MiB: more than the desktop, free the card first (llm down)"
mkdir -p "$OUT"
echo "Card free (desktop VRAM $vram_mib MiB); results go to $OUT."

# Run one cargo-test gate, log it, and record pass/fail without aborting the rest (a bit gate's
# verdict is the whole set; one failure still lets the others report).
declare -a FAILED=()
gate() {
    local name=$1
    shift
    echo
    echo "=== $name ==="
    local rc=0
    "$@" 2>&1 | tee "$OUT/$name.log" || rc=$?
    if ((rc == 0)); then
        echo ">>> PASS  $name"
    else
        echo ">>> FAIL  $name  (see $OUT/$name.log)"
        FAILED+=("$name")
    fi
}

# The new P3 bit-gate: the tree window's attention vs plain decoding (one process, four combos).
gate r3p3-tree-attn   cargo test -p engine --release --test tree_attn tree_attn_vs_plain -- --ignored --nocapture
# The P2 gates must stay green (the attention work cannot have moved the GDN/PLE kernels).
gate r3p3-tree-gdn    cargo test -p engine --release --test tree_win tree_gdn_vs_chain         -- --ignored --nocapture
gate r3p3-tree-ple    cargo test -p engine --release --test tree_win tree_ple_vs_chain         -- --ignored --nocapture
gate r3p3-tree-commit cargo test -p engine --release --test tree_win tree_commit_path_vs_chain -- --ignored --nocapture
# The chain-invariance gates: the P3 kernels must not have moved the flag-off path.
gate r3p3-window-f16  cargo test -p engine --release --test window window_vs_steps             -- --ignored --nocapture
gate r3p3-window-q8   env KV_Q8=1 cargo test -p engine --release --test window window_vs_steps -- --ignored --nocapture
gate r3p3-mv-cols     cargo test -p engine --release --test matvec mv_cols                     -- --ignored --nocapture

echo
if ((${#FAILED[@]} == 0)); then
    echo "STEP 16 (R3 P3 gates) PASS — the tree window's attention matches plain decoding bit for bit and the chain is unchanged."
else
    echo "STEP 16 (R3 P3 gates) FAIL: ${FAILED[*]} — do NOT proceed to P4 until this is green."
fi
echo
echo "Send these files back:"
ls -l "$OUT"/r3p3-* 2>/dev/null