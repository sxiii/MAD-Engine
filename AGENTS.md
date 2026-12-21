# GPU testing

Use the local Radeon RX 7900 XTX for development GPU tests, benchmarks and
the final check immediately before a master push. Follow the local safety
checks in CLAUDE.md and bench/PROTOCOL.md. Desktop activity does not block
or pause an authorized GPU test. Card access goes through
`tools/card-cycle.sh` (auto-stop of the serving route, VRAM wait with a
wedged-card abort, auto-restore of the route); a manual second launch beside
a loaded route stays forbidden.

Compare against the local XTX baseline. Check output parity and repeat noisy
results before claiming a speedup. Only access a rental if explicitly requested.
This workflow does not itself authorize a push.
