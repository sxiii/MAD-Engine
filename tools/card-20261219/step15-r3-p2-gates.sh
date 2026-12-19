#!/usr/bin/env bash
# Step 15 (R3 P2 gate): the tree window's GDN/PLE kernels against plain decoding, bit for bit.
#
# P2 (commit de67a88) gave the verify window a parent map instead of a chain: gdn_delta_win keeps a
# per-column state snapshot and column i continues from s_post[parent[i]] (parents [—, 0, 0, 1] —
# d1 and the alt both behind id, d2 behind d1); gdn_conv_win / ple_mix_win (and the fused
# gdn_conv_ba) remap each column's conv taps to the three inputs before it in its own branch; the
# lazy commit walks the commit path (step words 8..11) when word 3 = 1. The tree path is dead code
# until P3, so the chain (flag off) is bit-identical by construction. This run proves both halves:
#
#   * tree_win — the tree's columns equal the chain runs of each branch, and the [0, 2] conversion
#     commit equals the chain commit of the same columns (isolated kernels, no attention, so it
#     gates P2 without P3).
#   * window_vs_steps (F16 + Q8_0) and mv_cols — the chain gates must stay green: the P2 kernels
#     cannot have moved the flag-off path.
#
# The three tree_win tests each load the whole model (~20 GB) and the weights have no Drop, so they
# run one per process — a shared card cannot hold three loads. Needs the card free (<= 3 GiB of
# desktop VRAM); free it with `llm down` first. For a faster smoke run set WIN_N (e.g. WIN_N=300).
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

# Bit-gate prep: the safety checks only — no server build, no clock pinning (this gate is bit-exact,
# not a timing measurement). Mirrors card_prepare's checks (bench/PROTOCOL.md rules 1–2).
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

# The new P2 bit-gate: one test per process (each loads the whole model).
gate r3p2-tree-gdn    cargo test -p engine --release --test tree_win tree_gdn_vs_chain         -- --ignored --nocapture
gate r3p2-tree-ple    cargo test -p engine --release --test tree_win tree_ple_vs_chain         -- --ignored --nocapture
gate r3p2-tree-commit cargo test -p engine --release --test tree_win tree_commit_path_vs_chain -- --ignored --nocapture
# The chain-invariance gates: the P2 kernels must not have moved the flag-off path.
gate r3p2-window-f16  cargo test -p engine --release --test window window_vs_steps             -- --ignored --nocapture
gate r3p2-window-q8   env KV_Q8=1 cargo test -p engine --release --test window window_vs_steps -- --ignored --nocapture
gate r3p2-mv-cols     cargo test -p engine --release --test matvec mv_cols                     -- --ignored --nocapture

echo
if ((${#FAILED[@]} == 0)); then
    echo "STEP 15 (R3 P2 gates) PASS — the tree matches plain along every branch and the chain is unchanged."
else
    echo "STEP 15 (R3 P2 gates) FAIL: ${FAILED[*]} — do NOT proceed to P3 until this is green."
fi
echo
echo "Send these files back:"
ls -l "$OUT"/r3p2-* 2>/dev/null