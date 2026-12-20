# H20c draft · derive `merge_target` from the live plan state

Design draft for [H20c](../todo/2026-12-16-h20.md#h20c--automatic-routing-lacks-independent-validation)
and finding [F18](../docs/harness/h00-06/findings.md). Not built, not tested, not gated.
Nothing in this folder is part of the engine.

## The gap

`router::route(line, mode, merge_target)` resolves a push/release sentence
("Push das auch.", "Push it too.") two ways:

- `merge_target = false` → `Clarify` (a question),
- `merge_target = true` → `Append` (a follow-up step after the current work).

The 60 frozen context pairs in `tools/harness/h20_routes.json` assert both
directions, but the product never sets `true`: `Driver::receive`
(`crates/agent/src/live/delivery.rs`) and `live::adds_work`
(`crates/agent/src/live.rs`) hardcode `false`. F18: "The 60 context pairs
test a value the product never sets."

## Why this is a draft and not tree code

1. **It is a routing behaviour change.** With `merge_target` derived from the
   plan, free sentences with "push"/"release" flip from `Clarify` to `Append`
   in live jobs. `live::adds_work` decides whether input adds work at all, so
   the event stream, the plan and the refusals all change. H20c requires
   frozen development, calibration and held-out sets and ≥97% held-out
   accuracy before automatic routing is enabled; that validation does not
   exist yet (`h20_routes.json` is synthetic, "No independent human
   validation").
2. **The follow-up layer refuses the result anyway today.**
   `live/followup.rs::action()` refuses every push/commit/merge request
   ("No step saved"), independent of the router. Wiring `merge_target = true`
   alone would only turn a router `Clarify` into a follow-up refusal — no
   step is ever saved. The `Append` branch becomes meaningful only after
   H20e parts 2–4 (typed outcomes and edges, typed checks, local commit and
   merge behind its own permission).
3. **Dependency order.** H20e "Depends on" already names build state B of the
   H00 work list (step 16 open), and H20e says "Target resolution from free
   text belongs to H20c. Explicit commands are enough here." The two findings
   must land together, after state B.

## Draft derivation

A push/release sentence is additional work only when the current plan gives
exactly one unambiguous live target. Replace the hardcoded `false` in
`Driver::receive` and `live::adds_work` with a plan-derived value:

```rust
// crates/agent/src/live/delivery.rs (draft)
impl Driver {
    /// A push/release sentence is additional work only when the plan names
    /// exactly one live target: the active step is in flight and no other
    /// step competes for the sentence. Ambiguity stays a question.
    fn merge_target(&self) -> bool {
        let p = self.j.plan.borrow();
        if p.stopped {
            return false;
        }
        let active = p.steps.get(self.j.active.get());
        let in_flight = |s: &plan::Step| {
            matches!(s.phase, plan::Phase::Started | plan::Phase::Applied)
        };
        active.is_some_and(in_flight)
            && p.steps.iter().filter(|s| in_flight(s)).count() == 1
            && p.steps
                .iter()
                .filter(|s| s.phase == plan::Phase::Pending)
                .count() <= 1
    }
}
```

Rules that must hold when this lands:

- Questions, quotations, tool output and Side JSON never set the target
  (unchanged: they never reach `route` with `Mode::Rules` at all).
- Explicit commands (`/append`, `/queue`, `/before`) are unaffected; they do
  not pass through the push/release branch.
- Synchronous STOP and the rules fallback keep working; the derivation only
  ever feeds the boolean of the existing branch.
- `Journal::pending()`-style ambiguity (more than one pending or in-flight
  step) keeps `false`, i.e. a clarification question — the H20c "ask for
  clarification when ambiguous" requirement.
- The follow-up refusal layer stays in charge of what an `Append` may contain
  until H20e parts 2–4 give the build typed outcomes and a local-commit
  permission; until then an appended push step is refused before saving,
  exactly as today's 19 regression inputs assert.

## Test plan before this can enter the tree

1. Unit: the 60 frozen context pairs through `route` with the derived value
   for two job states (empty plan vs one in-flight step), mirroring
   `router::tests::frozen_report`.
2. Live: the H20c "Investigate" requirement — the same phrase in two real
   job states through the events client
   (`tools/harness/h00_live_safety.py`), verifying the inserted step, the
   dependency edges (`after success`) and the actual dispatches, with no
   invented numbers.
3. The full H20c gate: frozen dev/calibration/held-out sets, ≥300 reviewed
   German and English cases, ≥97% held-out accuracy, zero unintended
   mutations, routing and status p95 below 50 ms, automatic-question p95
   below 1,000 ms at 128K. Auto stays disabled on any miss.
4. Coordinate with H20e parts 2–4 and H00 build state B; land both after
   state B, each part usable alone.
