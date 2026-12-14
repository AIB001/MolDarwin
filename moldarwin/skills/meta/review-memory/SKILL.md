---
name: review-memory
description: Check a native pillar report against the review skills frozen for this workspace and preserve unresolved concerns at handoff.
---

# Cross-task review

1. Attach the original report with `--review-report REPORT` on directional bridges. Repeat it on `md-bridge run-campaign` for the associated MolOrigin and MolCat reports. Campaigns automatically inspect typed PRISM summaries. Check `reviews` for coverage. Null `needs_review` means no review ran.
2. For separate review, use `md-bridge review OWNER REPORT --json --ledger-dir DIR`. Preserve the exact receipt in the ledger. Required findings block handoff. Address `matched` advice with the owner using the counts in `details`. A pair joined by `&` means both signals were present.
3. A malformed report, an incompatible snapshot or a missing provider leaves the review incomplete. Do not substitute another owner's tool. A clean review does not establish scientific validity. Run the existing verifier and observe every hard gate.
4. The snapshot is fixed for this workspace. Never access offline review records or edit the snapshot during a task.
