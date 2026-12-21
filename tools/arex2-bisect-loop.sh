#!/bin/sh
# AR2 bisection loop: run arex2_bisect for increasing DEC_LAYERS prefixes inside one card
# cycle (the test compares the GPU step against Q35DReference::logits_upto); stop at the
# first diverging prefix — that layer's family is the suspect. One process per prefix:
# DEC_LAYERS is read once per process.
set -u
for L in 1 2 3 4 6 8 12 16 24 32 48 64; do
    echo "== DEC_LAYERS=$L"
    if ! DEC_LAYERS="$L" cargo test -p engine --release --test arex2_bisect \
        -- --ignored --exact prefix_vs_reference --nocapture; then
        echo "diverges at DEC_LAYERS=$L"
        break
    fi
done