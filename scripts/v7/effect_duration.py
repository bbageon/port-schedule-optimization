"""How long does one changed decision keep changing the terminal? (2026-11-30 user question, read-only)

YR-332-cb's paired development runs: one decision changed, the classic shortest-job rule (no 24-minute promotion)
everywhere else, ledgers to the end. Per pair: trucks whose start or finish moved, when the last one moved, ships whose
finish moved, and the cost difference counted up to 0.5-48 hours after the decision against the final difference.
Writes outputs/reports/yr332_rule_headroom/effect-duration.json.
"""
import gzip, json, math, statistics as st
from pathlib import Path
RUNS = Path("build/yr332_joint_turnaround/rule-headroom")
OUT = Path("outputs/reports/yr332_rule_headroom")
W = 67.
H = [0.5, 1, 3, 6, 12, 24, 48]

def book(folder):
    trucks = {r["job"]: r for r in map(json.loads, gzip.open(folder / "trucks.jsonl.gz", "rt", encoding="utf8"))}
    ships = {s["ship"]: s for s in json.loads((folder / "ships.json").read_text(encoding="utf8"))}
    return trucks, ships

def cost(trucks, ships, t0, t1):
    tm = math.fsum(max(0., min(r["finish"], t1) - max(r["gate"], t0)) for r in trucks.values()) / 60
    sm = math.fsum(max(0., min(s["finish"], t1) - max(s["start"], t0)) for s in ships.values()) / 60
    return tm + W * sm

rows = []
for load in (3500, 7500, 12500):
    ev = json.load(open(OUT / str(load) / "control-events.json", encoding="utf8"))["events"]
    ct, cs = book(RUNS / str(load) / "control")
    end_of_input = max(r["finish"] for r in ct.values())
    for s, e in ev.items():
        t0 = e["t"]
        for a in range(len(e["alternatives"])):
            bt, bs = book(RUNS / str(load) / f"s{int(s):02d}-a{a}")
            diff = [j for j in ct if abs(ct[j]["finish"] - bt[j]["finish"]) > 1e-6 or abs(ct[j]["start"] - bt[j]["start"]) > 1e-6]
            last = max((max(ct[j]["finish"], bt[j]["finish"]) for j in diff), default=t0)
            ship_diff = [k for k in cs if abs(cs[k]["finish"] - bs[k]["finish"]) > 1e-6]
            last_ship = max((max(cs[k]["finish"], bs[k]["finish"]) for k in ship_diff), default=t0)
            final = cost(bt, bs, t0, math.inf) - cost(ct, cs, t0, math.inf)
            win = {h: cost(bt, bs, t0, t0 + 3600 * h) - cost(ct, cs, t0, t0 + 3600 * h) for h in H}
            rows.append(dict(load=load, slot=int(s), alt=a, t0=t0, trucks_changed=len(diff), trucks_after_t0=sum(1 for r in ct.values() if r["gate"] >= t0 or r["finish"] > t0),
                             last_truck_change_h=(last - t0) / 3600, last_ship_change_h=(last_ship - t0) / 3600 if ship_diff else None,
                             ships_changed=len(ship_diff), hours_to_end=(end_of_input - t0) / 3600, final=final, window=win))
summary = {}
for load in (3500, 7500, 12500, "all"):
    g = [r for r in rows if load == "all" or r["load"] == load]
    last = sorted(r["last_truck_change_h"] for r in g)
    summary[str(load)] = dict(
        pairs=len(g), trucks_changed_median=st.median(r["trucks_changed"] for r in g),
        trucks_after_decision_median=st.median(r["trucks_after_t0"] for r in g),
        last_truck_change_h=dict(p25=last[len(last) // 4], median=st.median(last), p75=last[3 * len(last) // 4]),
        change_until_end_share=sum(r["hours_to_end"] - r["last_truck_change_h"] < 2 for r in g) / len(g),
        ships_changed_share=sum(r["ships_changed"] > 0 for r in g) / len(g),
        settled_within_10pct={str(h): sum(abs(r["final"] - r["window"][h]) <= max(1., .1 * abs(r["final"])) for r in g) / len(g) for h in H},
        window_over_final_median={str(h): st.median(abs(r["window"][h]) / abs(r["final"]) for r in g if abs(r["final"]) > 1) for h in H})
(OUT / "effect-duration.json").write_text(json.dumps(dict(summary=summary, pairs=rows), indent=1) + "\n", encoding="utf8")
for load in (3500, 7500, 12500, "all"):
    g = [r for r in rows if load == "all" or r["load"] == load]
    last = sorted(r["last_truck_change_h"] for r in g)
    tail = sorted(r["hours_to_end"] - r["last_truck_change_h"] for r in g)
    print(f"{load}: pairs {len(g)}, trucks changed median {st.median(r['trucks_changed'] for r in g):.0f} "
          f"(of {st.median(r['trucks_after_t0'] for r in g):.0f} after t0), last truck change after decision: median {st.median(last):.1f} h, "
          f"p25 {last[len(last)//4]:.1f}, p75 {last[3*len(last)//4]:.1f}; changes until near end (<2h before end) {sum(t < 2 for t in tail)/len(g):.0%}; "
          f"ships changed in {sum(r['ships_changed']>0 for r in g)/len(g):.0%}")
    for h in H:
        settled = sum(1 for r in g if abs(r["final"] - r["window"][h]) <= max(1., .1 * abs(r["final"]))) / len(g)
        share = st.median(abs(r["window"][h]) / abs(r["final"]) for r in g if abs(r["final"]) > 1)
        print(f"    by {h:>4} h: final difference already within 10% in {settled:.0%} of pairs; median |window| / |final| {share:.2f}")
