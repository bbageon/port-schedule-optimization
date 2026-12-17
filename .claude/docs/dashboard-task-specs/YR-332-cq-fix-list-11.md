# YR-332-cq · 원고 수정 목록 11 — 글보다 그림이 나은 곳 197~203 (2026-12-17, 197·198·201~203 승인, 199·200 초안 확인 대기)

- 상위: [[YR-332-cq]] · [수정 목록 10](YR-332-cq-fix-list-10.md)(196, 반영 완료). 상태 표기와 반영 규칙은 [목록 1](YR-332-cq-fix-list.md)과 같다.
- 사용자 질문(12/17) "NATURE 논문이나 aaaI, ieee 논문 참고해서 우리 논문에 다소, 그림으로 표현되는것이 더 효율적인데, 텍스트 표현되어서 가독성이 떨어지는 부분이 있는지 검토하고 알려줘".
- **원고는 고치지 않았다.** 승인된 번호만 국·영문 두 판에 함께 반영한다.
- 사용자 지시(12/17) "199, 200 만 일반적인 기술적 용어로 해서 다시 그려줄래? 나머지는 수정목록에 올려도 될꺼같아"
  - **197·198·201·202·203: 승인.** 수정 목록에 올리고, 원고 반영은 반영 지시를 기다린다. 201은 표 6(a)를 대체하는 조건까지 포함해 승인된 것으로 본다.
  - **199·200: 제안 유지.** 원고 본문의 일반 기술용어로 그림 초안을 다시 그렸다. 내용은 아래 '199·200 그림 초안'에 있고, 사용자 확인을 기다린다.

## 검토 방법

- 대상: `092f0936` 원고(국문 12쪽·영문 11쪽, 그림 5개·표 7개). 영문 `manuscript.tex`를 문단 단위로 읽고 국문은 같은 내용으로 보았다.
- 학술지 관행(일반적인 경향으로 참고)
  - Nature 계열: 핵심 결과를 본문 숫자보다 점과 신뢰구간 그림으로 보이고, 복잡한 시험 설계는 흐름도로 보인다.
  - AAAI 등 기계학습 학회: 방법의 차이를 나란히 그린 비교 그림을 둔다. 인용 문헌 [shao2024](GRPO)도 PPO와 GRPO를 나란히 그린 그림을 둔다. 학습된 행동을 상태별로 보이는 그림과 분석 실험 곡선도 흔하다.
  - IEEE 운송·물류 논문: 측정 구간을 시간축 그림으로 정의하고, 비용 가중치 민감도를 그래프로 보인다.
- 고른 기준
  - 한 문단에서 숫자나 조건 세 개 이상을 서로 비교하게 하는가.
  - 순서나 흐름을 말로 따라가야 하는가.
  - 기여(서론의 세 가지)를 직접 보여 주는 그림이 없는가.
  - 그림에 쓸 값이 수치 파일(`docs/paper/v7/es-manuscript-numbers.json`)에 이미 있는가.

## 제안

### 추천 197~200

| 번호 | 위치 | 지금 글 | 그림 제안 | 자료 | 본문에서 줄일 것 |
|---|---|---|---|---|---|
| 197 | 4.4절 첫 문단 | 가중치 이동 거리 0.47(GSPO)·0.15(GRPO)·9.53(ES†)과 두 가상 실험(ES 방향으로 같은 거리, 집단 방법 방향을 ES†만큼 연장)을 말로 설명 | 새 그림. 가로는 초기 정책에서 움직인 가중치 거리, 세로는 SPT 대비 검증 비용 변화율(%). ES†·GSPO·GRPO 방향의 선 세 개와 16세대 실제 도착점, 0선(SPT)을 그린다 | `diagnosis/gspo·grpo/extension` 8점, `es-at-gspo·grpo`, `validation_vs_spt_pct` 16세대. 새 계산 없음. ES† 방향의 중간 거리(약 2~8)는 기록이 없어 점선으로 잇거나 추가 평가가 필요하다 | 숫자 세 개와 가상 실험 두 문장을 "집단 방법은 거의 움직이지 않았고, 그 방향을 늘려도 ES†에 못 미쳤다(그림 X)" 한두 문장으로 |
| 198 | 4.5절 첫 문단 | 대기 트럭 4대 이하 77.6%, 20대 이상 42.4%, SPT 약 80~86%가 한 문장에 몰림. 셋째 기여(학습한 것)를 보여 주는 그림이 없다 | 그림 5에 (a) 추가. 가로는 블록 대기 트럭 수(0–4, 5–9, 10–19, 20+), 세로는 본선 작업 선택 비율, 학습 정책·SPT 두 선. 기존 (a)(b)는 (b)(c)가 되어 원인(우선순위)→결과(시간 변화)로 읽힌다 | `contested_choice_cj/by_queue` 4구간 × 2(구간별 결정 수 포함). (a)는 개발 시나리오, (b)(c)는 A–C라서 캡션에 대상을 나눠 적어야 한다 | 숫자 세 개 → "트럭 줄이 길수록 본선 작업을 덜 골랐고, SPT의 비율은 거의 일정했다(그림 5(a))" |
| 199 | 3.5절 첫 문단 | GRPO(결정마다 확률비)와 GSPO(롤아웃 전체 확률비 하나)의 차이가 두 문장에 있고, ES와의 차이는 3.2·3.4절에 흩어져 있다 | 새 그림(또는 그림 3 (c)). 12/17 초안은 아래 '199·200 그림 초안'. 위에는 공통 초기 정책·같은 일정·롤아웃 끝 비용 하나를 둔다. 아래 세 칸: ES(후보 32개 대칭 쌍 → 비용 순위 → 정책 전체), GRPO(한 정책 32회 확률적 선택 → 비용 표준화 → 결정마다 확률비), GSPO(같은 흐름 → 롤아웃 전체 확률비 1개) | [작성 하네스](../../rules/thesis-writing-harness.md) '방법 그림'에 적힌 세 방법 비교 그림 구성 그대로. 값은 표 3 | 3.5절 첫 문단의 방법 설명을 줄이고 그림을 참조 |
| 200 | 3.6절 둘째~넷째 문단 | 시나리오별 쓰임(개발, A–C 사전 등록, 재현 연구의 시나리오 3개 중 2개 용량 초과 → D, 사전 선별 90%, E–G 학습법 비교)이 세 문단에 흩어져 있다 | 새 흐름도(12/17 초안은 아래 '199·200 그림 초안'). 다섯 칸을 세로로 잇는다: 개발 → A–C → 재현 연구·D → 사전 선별 → E–G. 각 칸에 비교한 정책과 판정을 적는다 | 원고 문장 그대로(새 숫자 없음) | 경위(재현 연구 판정, C의 사후 점검)는 그림 칸으로 옮기고, 본문에는 판정 기준과 정지 조건만 |

### 선택 201~203

| 번호 | 위치 | 지금 글 | 그림 제안 | 자료 | 주의 |
|---|---|---|---|---|---|
| 201 | 4.2절 표 5·6, 넷째 문단 | 일곱 시나리오 값이 표 5(A–C)·본문(D 6.20%)·표 6(E–G)에 나뉘고, 초록의 핵심인 평균 −6.07%·신뢰구간은 본문에만 있다 | 점 그림. 시나리오 A–G별 SPT 대비 비용 변화(ES)를 찍고, E–G에는 ES†·GSPO†·GRPO†를 함께 둔다. 평균선, 95% 신뢰구간 음영, 사전 등록 A–C 표시 | `scenario_statistics/seven_capped_efg`, `months_efg` | 12/10에 A–C 막대 그림(옛 그림 8)을 표와 같은 값이라 뺀 이력이 있다([목록 1](YR-332-cq-fix-list.md)). 넣는다면 표 6(a)를 이 그림으로 바꾸고 표 5의 'ES 비용 변화' 행을 빼서 겹치지 않게 한다 |
| 202 | 2.3절 식 (1)(2) 주변 | 트럭 시간은 마지막 야드 작업에서 끝나 출구 이동이 빠지고, 본선 시간은 크레인별 마지막 작업 중 가장 늦은 것이라는 설명이 말로 되어 있다 | 시간축 그림. (a) 트럭: 게이트 진입 → 블록 도착 → 마지막 야드 작업(T_i) → 출구. (b) 본선: 예정 시작 → 크레인 1·2 종료(V_j = 가장 늦은 종료) | 새 자료 없음. 12/03 이전 판의 `figures/endpoints.tex`를 다시 쓸 수 있다 | 식이 짧아 효과는 작다 |
| 203 | 4.5절 마지막 문단 | 일곱 시나리오의 손익분기 208~585분, 학습 가중치 67의 약 3배 | 작은 점 그림. 가로는 본선 1분이 트럭 몇 분에 해당하는가, 시나리오별 손익분기점 7개, 67에 세로선. 201의 오른쪽 패널로 붙일 수 있다 | `break_even` 7개 | 본문이 이미 두 문장이라 효과는 작다 |

## 그림으로 바꾸지 않는 편이 나은 곳

- **표 7(물량별 결과)**: 날 수·호출 수와 정확한 값을 함께 읽어야 하고 한 단에 들어간다.
- **3.4절 시범 실험(5%·20%)**: 값이 두 개뿐이라 글로 충분하다.
- **4.4절 신용 할당 근거(60%, 코사인, 13,700회)**: 단위가 다른 근거 세 개라 그림 하나로 묶으면 더 복잡해진다.
- **학습 절차의 의사코드 상자**: [salimans2017]처럼 AAAI·IEEE 논문에 흔하지만, 그림 3과 3.4절 네 단계 문장과 겹친다.
- **표 1·3(설정값)**: 설정값은 표가 맞다.

## 쪽수 영향

- 197·199·200은 각각 한 단의 약 3분의 1, 198은 그림 5에 패널 하나다. 줄어드는 본문을 빼면 약 반 쪽~한 쪽이 는다.
  - 영문은 11→12쪽, 국문은 12→13쪽이 될 수 있다.
  - 학회 쪽수 상한은 없다. 게재료는 쪽당 25,000원이고, 10쪽 이상은 쪽당 35,000원이다([양식 기록](YR-332-du-official-latex-template.md)).
- 201을 넣으면서 표 6(a)를 빼면 일부가 상쇄된다.
- 권하는 순서: 198(가장 싸고 셋째 기여를 보임) → 197(둘째 기여의 이유) → 199 → 200 → 201.

## 199·200 그림 초안 (12/17, 일반 기술용어로 다시 그림)

- 처음 초안의 '공을 주는 단위', '쓰임과 순서', '못 끝냄' 같은 말을 원고 본문에 이미 있는 일반 기술용어로 바꿨다.
  - 원고에 있는 용어: 가중치 공간, 대칭 쌍(mirrored sampling), 롤아웃, 탐욕적·확률적 선택, 순위 점수, 탐색 기울기, 확률비 클리핑, 신용 할당, hold-out, 사전 등록, 재현 실험·재현 실행, 사후 점검.
  - 새로 쓰는 일반 용어는 '행동 공간'(action space) 하나다.
- 색은 그림 4와 같다(ES† 남색 174E77, GRPO 보라 6B4C9A, GSPO 주황 C0581F).

**199 — 그림 X. 최종 비용만 쓰는 세 최적화 방법의 비교 / Three optimizers that use only the final cost**

- 맨 위 공통 칸
  - 국문: "공통: 초기 정책 θ₀ · 학습 일정 48개 · 반복당 롤아웃 96회 · 16회 반복 / 관측: 롤아웃이 끝난 뒤의 가중 비용 C(식 3) 하나"
  - 영문: "Shared: initial policy θ₀ · 48 training schedules · 96 rollouts per iteration · 16 iterations / Observed: one weighted cost C per completed rollout (Eq. 3)"
- 행과 열: 열은 ES† / GRPO / GSPO이다. 앞의 세 행은 GRPO·GSPO가 같아서 두 열을 한 칸으로 합쳤고, 마지막 두 행에서만 나뉜다.

| 행 (국 / 영) | ES† | GRPO | GSPO |
|---|---|---|---|
| 탐색 공간 / Search space | 가중치 공간, θ ± σε (대칭 쌍) / Parameter space, θ ± σε (mirrored) | 행동 공간, 행동 확률에 따른 표본추출 / Action space, actions sampled from the policy (두 열 합침) | (합침) |
| 일정당 롤아웃 / Rollouts per schedule | 후보 정책 32개 × 1회, 탐욕적 선택 / 32 candidates × 1, greedy selection | 단일 정책 × 32회, 확률적 선택 / 1 policy × 32, sampled selection (합침) | (합침) |
| 학습 신호 / Learning signal | 합산 비용의 순위 점수 / Rank utilities of summed cost | 그룹 안에서 표준화한 비용 / Cost standardized within the group (합침) | (합침) |
| 가중치 갱신 / Weight update | 탐색 기울기 추정 → Adam 1회 / Search-gradient estimate → one Adam step | 결정 단위 확률비 클리핑 / Per-decision clipped ratio | 시퀀스 단위 확률비 클리핑 / Sequence-level clipped ratio |
| 신용 할당 단위 / Credit assigned to | 정책 전체 / Whole policy | 개별 결정 / Each decision | 롤아웃 전체 / Whole rollout |

- 아래 주
  - 국문: "롤아웃 하나에 배차 결정 약 24,000개가 비용 하나를 공유하므로, 결정 단위 신용 할당은 신호 대 잡음비가 낮다(4.4절)."
  - 영문: "About 24,000 dispatch decisions share one rollout cost, so per-decision credit has a low signal-to-noise ratio (Sec. 4.4)."

**200 — 그림 Y. 시나리오 구성과 평가 절차 / Scenarios and evaluation protocol**

- 다섯 칸을 세로로 잇고, 제외·사후 점검은 오른쪽 점선 칸에 둔다. 각 칸 오른쪽 위에 결과가 실린 표·절을 적는다.

| 칸 | 국문 | 영문 | 오른쪽 점선 칸 |
|---|---|---|---|
| 1 | 개발 시나리오 [표 2·4] — 학습과 방법 개발 · 고전 규칙 7개와 학습 정책 비교 | Development scenario [Tables 2, 4] — Training and method development; seven classical rules and learned policies compared | — |
| 2 | hold-out 시험 시나리오 A–C [사전 등록] — 주 비교: 학습 정책(탐욕적 선택) 대 SPT · 통과: 30일 가중 비용 감소, 평가일 19/28일 이상 턴타임 단축 · 결과: 표 5·7, 그림 5 | Held-out scenarios A–C [pre-registered] — Primary: trained policy (greedy) vs. SPT · Pass: lower 30-day cost; shorter truck time on ≥19/28 days · Results: Tables 5, 7; Fig. 5 | — |
| 3 | 재현 실험 [4.2절] — 섭동·일정 시드를 바꿔 재학습(재현 실행) · hold-out 시나리오 3개 중 비교 가능한 1개를 시나리오 D로 보고 | Replication study [Sec. 4.2] — Retrained with new perturbation and schedule seeds · One of three held-out scenarios reported as D | 제외 2개: 계획 재고가 블록 용량 초과, 모든 정책 작업 미완료 / 2 excluded: plans exceeded block capacity; no policy completed |
| 4 (점선 칸) | 사전 선별 기준 — 실행 전 모든 블록의 계획 최대 재고 ≤ 용량의 90% | Screening rule — Before any run: planned peak inventory ≤ 90% of capacity in every block | 사후 점검: D는 90% 이내, C는 블록 1개 용량 초과 / Post hoc audit: D within 90%; C one block over capacity |
| 5 | hold-out 시험 시나리오 E–G [표 6] — 선별을 통과한 첫 세 곳 · 최적화 방법 비교 · ES, ES†, GSPO†, GRPO† 대 SPT · 사전 등록 상한: 트럭 24시간, 본선 72시간 | Held-out scenarios E–G [Table 6] — First three that passed; optimizer comparison · ES, ES†, GSPO†, GRPO† vs. SPT · Registered caps: truck 24 h, vessel 72 h | — |

- 근거: 3.6절 본문, 표 6 제목(상한 24·72시간), 수치 파일 `month_d_12804801/planned_peak_share` 0.876(D는 90% 이내), 5장의 "D was checked afterwards".
