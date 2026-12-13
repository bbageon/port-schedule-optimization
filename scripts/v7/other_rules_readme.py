"""Write outputs/reports/yr332_other_rules_30day/README.md from summary.json (YR-332-dr, 2026-12-13).

Usage: python scripts/v7/other_rules_readme.py   (after `other_rules_month.py summarize`)
"""
import json
import sys
from pathlib import Path

REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
OUT = REPO / "outputs/reports/yr332_other_rules_30day"
s = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
NAMES = {"SPT": "최단 작업 우선(SPT)", "FCFS_ARRIVAL": "도착순", "NEAREST": "최근접", "VESSEL_FCFS": "본선 우선·도착순",
         "VESSEL_NEAREST": "본선 우선·최근접", "UNIDIRECTIONAL": "단방향", "DISTANCE_WAIT": "거리·대기 복합"}
LABEL = {"12204201": "개발 12204201", "12304301": "A 12304301", "12404401": "B 12404401", "12504501": "C 12504501"}


def pct(x):
    return f"{100 * x:+.2f}%"


lines = ["# 고전 규칙 7종의 30일 비교 — 24분 승격 없음 (YR-332-dr 확장)", "",
         "- 2026-12-13 사용자 지시 \"응 dr 확장해서 돌리고 재구성안대로 작성해줘\". [사전등록](../../../.claude/docs/dashboard-task-specs/YR-332-dr-other-rules-30day.md)대로 "
         "SPT를 뺀 고전 규칙 6개를 승격 없이 개발 시나리오와 예약 시나리오 A~C에서 30일(+정리 최대 5일) 재생했다.",
         "- [실행 코드](../../../scripts/v7/other_rules_month.py) · [요약](summary.json) · 실행별 기록 `runs/*.json` · 원장 `build/yr332_joint_turnaround/other-rules/`",
         "- 비용은 트럭 분 + 67 × 본선 분이다. SPT 값은 각 시나리오에 저장된 SPT_UNGUARDED 원장이다.", ""]
dev = s["scenarios"]["12204201"]
ctrl = dev.get("control_reproduces_stored_spt")
lines += [f"- **대조 팔**: 같은 경로(승격 끄기)로 다시 돌린 SPT가 저장된 SPT 원장을 {'정확히 재현했다' if ctrl else '재현하지 못했다 — 결과 무효'}.", ""]
for key in ("12204201", "12304301", "12404401", "12504501"):
    e = s["scenarios"][key]
    lines += [f"## {LABEL[key]}", "",
              f"SPT: 트럭 {e['spt']['truck_min_per_visit']:.2f}분/방문, 본선 {e['spt']['ship_h_per_call']:.2f}시간/척.", "",
              "| 규칙 | 트럭(분/방문) | 본선(시간/척) | SPT 대비 비용 | 완주 | 판정일 중 트럭이 빠른 날 | 일별 최대 비(SPT 대비) |",
              "|---|---:|---:|---:|---|---:|---:|"]
    rows = sorted(((r, v) for r, v in e["rules"].items() if v), key=lambda kv: kv[1]["cost_vs_spt"])
    for r, v in rows:
        label = NAMES[r] + (", 대조 팔" if r == "SPT" else "")
        done = "예" if v["complete"] and not v["unfinished_trucks"] and not v["unfinished_ships"] else \
            f"아니오(트럭 {v['unfinished_trucks']:,}·본선 {v['unfinished_ships']})"
        stop = "" if v["stop_condition_first_key"] is None else f", 3배 초과 첫 날 {v['stop_condition_first_key'] + 1}일째"
        lines.append(f"| {label} | {v['truck_min_per_visit']:.2f} | {v['ship_h_per_call']:.2f} | {pct(v['cost_vs_spt'])} | {done} | "
                     f"{v['days_lower']}/{v['window_days']} | {v['max_daily_ratio']:.2f}{stop} |")
    missing = [NAMES[r] for r, v in e["rules"].items() if v is None]
    if missing:
        lines.append(f"\n아직 없는 실행: {', '.join(missing)}")
    if key == "12204201":
        lines += ["", "판정일(3~30일째) 물량별 SPT 대비 비용 변화:", "", "| 규칙 | " + " | ".join(f"{k}건" for k in
                  next(v for v in e["rules"].values() if v and v.get("by_load"))["by_load"]) + " |",
                  "|---|" + "---:|" * len(next(v for v in e["rules"].values() if v and v.get("by_load"))["by_load"])]
        for r, v in rows:
            if v.get("by_load"):
                lines.append(f"| {NAMES[r]} | " + " | ".join(pct(g["cost_vs_spt"]) for g in v["by_load"].values()) + " |")
    else:
        below = e.get("rules_below_spt") or {}
        best = e.get("best_other_rule")
        lines += ["", f"- 학습 정책(ES 16세대)의 SPT 대비: {pct(e['trained_vs_spt'])}."]
        lines.append(f"- SPT보다 30일 가중 비용이 낮은 완주 규칙: {', '.join(f'{NAMES[r]} {pct(x)}' for r, x in below.items()) or '없음'}.")
        if best:
            lines.append(f"- 다른 규칙 중 최선: {NAMES[best['rule']]}({pct(best['cost_vs_spt'])}). 학습 정책은 그보다 {pct(best['trained_vs_best'])}.")
    lines.append("")
lines += ["## 판정 (사전등록 질문)", "",
          "- 질문: 시험 조건(A~C)에서 SPT보다 30일 가중 비용이 낮은 규칙이 있는가(완주한 규칙만).",
          "- 답: " + ("; ".join(f"{LABEL[k]} — " + (", ".join(f"{NAMES[r]} {pct(x)}" for r, x in (s['scenarios'][k].get('rules_below_spt') or {}).items()) or "없음")
                               for k in ("12304301", "12404401", "12504501"))), ""]
lines += ["## 원고 반영", "",
          "- 개발 시나리오 결과는 국·영문 원고 Ⅱ.4 '고전 규칙의 경향'의 표 2와 경향 문장(다른 6개는 SPT보다 58~110% 비쌈)에 썼다.",
          "- A~C 결과는 Ⅳ.2 끝에 한 문장으로 썼다: 다른 6개는 모두 완주했지만 SPT보다 "
          + f"{min(100 * v['cost_vs_spt'] for k in ('12304301', '12404401', '12504501') for v in s['scenarios'][k]['rules'].values()):.2f}~"
          + f"{max(100 * v['cost_vs_spt'] for k in ('12304301', '12404401', '12504501') for v in s['scenarios'][k]['rules'].values()):.2f}% 비쌌고, "
          "학습 정책의 절감은 시험한 고전 규칙 중 최선(SPT) 대비 절감이다.", ""]
(OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
print("README written", len(lines))
