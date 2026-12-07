"""Input-only feasibility check for month (or multi-day) inputs (YR-332-cu/cv fix, 2026-12-07).

A yard block planned above its slots gridlocks: stores and blocker moves find no slot, discharged boxes cannot be
placed, the quay crane stops for good. Size segregation (one size per stack) makes the usable room smaller than
1,440 slots: in 12904901 a block stopped taking 40-ft boxes at 1,408-1,418 boxes. The month input generator assigns
quay-crane streams to blocks at random and never looks at block stock, so some inputs are infeasible.

Rule: an input is valid only if every block's planned peak stock (initial stock + planned arrivals - planned
departures, in time order; see block_capacity_audit.planned_curve) is at most SHARE of the block's slots. It reads
the input only, never a result, so it can screen evaluation months before any run.
"""
from __future__ import annotations

import block_capacity_audit as bca

SHARE = 0.90                     # 1,296 of 1,440 slots: passes every month that finished (81-88%), fails every stall (101-111%)


def peaks(doc) -> dict[str, int]:
    return {b: p["stock"] for b, p in bca.planned_curve(doc)["peak"].items()}


def check(doc, share: float = SHARE) -> dict:
    cap = int(share * bca.CAP)
    pk = peaks(doc)
    top = max(pk, key=pk.get)
    over = {b: n for b, n in sorted(pk.items()) if n > cap}
    return dict(ok=not over, share=share, cap=cap, top_block=top, top_stock=pk[top],
                top_share=round(pk[top] / bca.CAP, 3), over=over)
