"""YR-332-ce judgement: the quiet-month model against the classic rule and bx condition 2 (pre-registered rules).

Primary: quiet days of the development test month (YR-332-ca step 1 classes), weighted total truck + 67 x ship minutes.
Secondary: the quiet development test month without its connecting days (0 and 29), same weighting.

  python scripts/v7/quiet_month_summary.py       writes outputs/reports/yr332_quiet_month/summary.json
"""
import gzip
import json
from math import fsum
from pathlib import Path

import month_day_classes as mdc

REPO = Path(__file__).resolve().parents[2]
Q = REPO / "outputs/reports/yr332_quiet_month"
W = 67


def ledger_totals(folder, keep_day):
    with gzip.open(folder / "trucks.jsonl.gz", "rt", encoding="utf8") as stream:
        trucks = [json.loads(x) for x in stream]
    ships = json.loads((folder / "ships.json").read_text(encoding="utf8"))
    t = [r["finish"] - r["gate"] for r in trucks if keep_day(int(r["gate"] // 86400))]
    s = [r["finish"] - r["start"] for r in ships if keep_day(int(r["start"] // 86400))]
    return dict(trucks=len(t), ships=len(s), truck_minutes=fsum(t) / 60 / len(t), ship_hours=fsum(s) / 3600 / len(s),
                weighted_total_minutes=fsum(t) / 60 + W * fsum(s) / 60)


def main():
    plan = mdc.read(mdc.INPUT)
    classes, loads = mdc.day_classes(plan["days"])
    dev = {"rule": mdc.REPORTS / mdc.ARMS["rule"][1], "bx_flat": mdc.REPORTS / mdc.ARMS["bx_flat"][1],
           "quiet_flat": Q / "flat/evaluation/retrained"}
    primary = {}
    for name, folder in dev.items():
        result = mdc.read(folder / "result.json")
        if result["windows"]["all"]["unfinished_trucks"] or result["windows"]["all"]["unfinished_ships"]:
            primary[name] = None
            continue
        trucks, ships = mdc.ledger(folder)
        cells, _ = mdc.summarize_arm(trucks, ships, classes, set())
        primary[name] = {c: cells[c] for c in ("quiet", "after_busy", "busy", "month")}
    test = {}
    for name in ("rule", "bx_flat", "quiet_flat"):
        folder = Q / "quiet-test" / name
        w = mdc.read(folder / "result.json")["windows"]["all"]
        test[name] = None if (w["unfinished_trucks"] or w["unfinished_ships"]) else ledger_totals(folder, lambda d: d not in (0, 29))

    def lower(table, cell=None):
        if any(v is None for v in table.values()):
            return None
        get = (lambda n: table[n][cell]["weighted_total_minutes"]) if cell else (lambda n: table[n]["weighted_total_minutes"])
        new = get("quiet_flat")
        return dict(vs_rule_pct=100 * (new / get("rule") - 1), vs_bx_pct=100 * (new / get("bx_flat") - 1),
                    beats_rule=new < get("rule"), beats_bx=new < get("bx_flat"))

    out = dict(task="YR-332-ce", primary_development_quiet_days=dict(values=primary, verdict=lower(primary, "quiet")),
               secondary_quiet_test_month=dict(values=test, verdict=lower(test)),
               equivalence=mdc.read(Q / "check/equivalence.json")["passed"], run_complete=mdc.read(Q / "run-complete.json"))
    (Q / "summary.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf8", newline="\n")
    print(json.dumps(dict(primary=out["primary_development_quiet_days"]["verdict"],
                          secondary=out["secondary_quiet_test_month"]["verdict"]), indent=1))


if __name__ == "__main__":
    main()
