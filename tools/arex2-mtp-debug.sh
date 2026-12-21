#!/bin/sh
# AR3 acceptance driver (TODO AR3): Q4_0 fix lifted acceptance 0.000 -> 0.425; the MTP_H_NORM
# experiment (trunk-side h through output_norm, as llama.cpp feeds t_h_nextn) added ~0.05 at N=12.
# This cycle:
#   runs 1-2  mtp_draft_parity at N=32 (~100 drafts) for MTP_H_NORM=0 (raw h) and =1 (norm h),
#             printing the greedy id stream for comparison with llama.cpp's completions
#   run 3     llama.cpp draft-mtp ground truth on the same prompts with the completion texts
set -uo pipefail
cd "$(dirname "$0")/.."

GGUF="${MAD_ENGINE_AREX2:-$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf}"
MTP="${MAD_ENGINE_MTP:-$HOME/ai-models/arex2/mtp-BAAI_AREX-2-teacher-Q4_0.gguf}"
P=(cargo test -p engine --release --test arex2_mtp mtp_draft_parity
   -- --ignored --exact --nocapture --test-threads=1)

for mode in 0 1; do
    echo "== parity N=32 MTP_H_NORM=$mode"
    env "MAD_ENGINE_AREX2=$GGUF" "MAD_ENGINE_MTP=$MTP" "MTP_H_NORM=$mode" \
        "MTP_SPEC_DEBUG=1" "MTP_AREX2_N=32" "${P[@]}" || echo "mode $mode rc=$?"
done
echo "== llama.cpp ground truth (same prompts, greedy, depth 2)"
sh tools/arex2-mtp-groundtruth.sh || echo "groundtruth rc=$?"
echo "== debug driver done"