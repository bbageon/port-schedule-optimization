# YR-332-cq · 원고 수정 목록 3 — 장·절별 재점검 84~98 (2026-12-15, 제안 → 같은 날 반영)

- 상위: [[YR-332-cq]] · [수정 목록 1](YR-332-cq-fix-list.md)(1~65) · [수정 목록 2](YR-332-cq-fix-list-2.md)(66~83) · 점검 작업 [[YR-332-dy]]. 상태 표기와 반영 규칙은 목록 1과 같다.
- 사용자 지시(12/15) "일단 기본적인 다 고치고, 다시 한번 각 목차별로 소목차별로 읽으면서 점검해봐".
- **대상**: 66~83 반영본(커밋 `10de5b25`). 영문 tex와 국문 Word의 글을 초록부터 참고문헌까지 절 단위로 읽었다. 기준은 [규칙 파일](../../rules/thesis-writing-harness.md)과 하네스 가이드 7개다.
- 점검 때는 원고를 고치지 않았다(아래 항목은 제안 당시 문장). 반영은 맨 끝 '반영 결과'에 있다. 항목별 바꿀 문장과 75의 원 기록은 [반영 계획](YR-332-cq-fix-list-3-plan.md)에 있다.

## 절별 결과 한눈에

| 절 | 결과 | 절 | 결과 |
|---|---|---|---|
| 초록 | 이상 없음 | 3.5 비교 방법 | 89 |
| Ⅰ 서론 | 88 | 3.6 평가 절차 | 84 |
| 2.1 터미널과 야드 | 87(국문), 94 | 4.1 학습 과정 | 이상 없음 |
| 2.2 합성 작업량 | 96 | 4.2 SPT 대비 효과 | 84, 86(국문), 91, 93 |
| 2.3 배차 결정과 목표 | 이상 없음 | 4.3 다른 방법과의 비교 | 92 |
| 2.4 고전 규칙의 경향 | 이상 없음 | 4.4 진화 전략이 앞선 이유 | 85, 97 |
| 3.1 학습·SPT 출발 이유 | 이상 없음 | 4.5 학습된 행동 | 91 |
| 3.2 진화 전략 | 이상 없음 | Ⅴ 결론 | 84, 90 |
| 3.3 신경망·사전학습 | 이상 없음 | 참고문헌 | 98 |
| 3.4 같은 일정의 진화 전략 | 95 | 영문 전체 | 90, 91 |

## 꼭 고칠 것

- **84 · '재현 실패'가 다시 학습한 정책의 실패로 읽힌다 (국·영) — 12/15 정정**
  - 점검 때는 (가)와 (나)를 다른 것으로 적었다. [반영 계획](YR-332-cq-fix-list-3-plan.md)을 쓰며 YR-332-cr 명세를 확인해 보니 같은 연구다. 아래가 정정한 내용이다.
  - (가) 4.2·표 3·4.5·Ⅴ의 'replication run / 재현 실행'은 새 섭동·일정 시드로 다시 학습한 실행이다.
  - (나) 3.6의 "A replication study … its registered verdict was a failed replication / 재현 실험 … 재현 실패"는 (가)를 만든 연구다. 예약한 시나리오 셋 중 둘은 SPT를 포함한 어느 정책도 끝내지 못했고, 남은 하나가 D다.
  - 원고는 (가)와 (나)를 잇지 않는다. 그래서 '재현 실패'가 '다시 학습한 정책이 결과를 재현하지 못했다'로 읽힌다. 실제로 그 정책은 비교할 수 있었던 개발 시나리오와 D에서 SPT보다 쌌다.
  - (다) 4.2 "Treating each scenario as one paired replication [33]"은 통계 용어라 뜻이 또 다르다.
  - 제안: 3.6에서 재현 연구가 재현 실행을 만들었음을 밝히고, 실패 판정은 정책을 비교할 수 없었던 탓임을 적는다. (다)는 'paired observation / 짝지은 관측'으로 바꾼다. 문장은 반영 계획 84에 있다.
- **85 · 4.4 '가중치를 움직인 거리'가 어떤 거리인지 없다 (국·영)**
  - "moved the weights 0.47 (GSPO) and 0.15 (GRPO) … against 9.53". 뒤의 "a distance of 9.34"도 같다.
  - 기록상 정책 가중치 39,521개의 변화 벡터 길이(유클리드 길이, L2 노름)다. 근거: `scripts/v7/direction_extension.py`의 `learned.norm()`, 수치 파일 `diagnosis/gspo/distance` 0.467·`es_distance` 9.529.
  - 제안: "moved the weights by a Euclidean distance of 0.47 (GSPO) and 0.15 (GRPO) from the start" / "출발점에서 가중치를 움직인 거리(가중치 변화의 유클리드 길이)는".
- **86 · 국문 표 3 한글 캡션에 71 반영분이 빠졌다 (국·영 차이)**
  - 영문 캡션에는 "ES is the trained policy; the replication used new seeds."가 있다. 한글 캡션에는 없다.
  - 제안: "…비용 변화는 SPT 대비이며, ES는 학습 정책, ES, replication은 새 시드로 다시 학습한 재현 실행이다. †는 출발점·일정·예산 공유".
- **87 · 국문 2.1의 인용 두 개가 수치 세 개에 한꺼번에 붙어 있다 (국·영 차이, 77과 같은 문제)**
  - 국문 "장비 제원 [16]과 선행 모형 [17]에 따라 24베이·10열·최대 6단". 영문은 10열·6단을 [16], 24베이를 [17](Shinoda 등)에 따로 단다.
  - 제안: "블록의 10열 폭과 최대 6단은 국내 컨테이너 터미널의 장비 제원 [16]을, 24베이 길이는 Shinoda 등의 수평형 배치 [17]를 따랐다."

## 고치면 좋은 것

- **88 · 서론 기여 둘째에 비교 대상이 없다 (국·영)**
  - "from the same start and with the same budget, two group-relative policy-gradient methods saved at most 1.49%". 무엇과 같은 출발점인지, 진화 전략은 얼마였는지가 서론에 없다. ES†는 3.5에서 처음 나온다.
  - 제안: "Second, from a shared start and with the same budget, an evolution-strategy run saved 5.31–6.05% in three further scenarios, whereas two group-relative policy-gradient methods saved at most 1.49%, and we analyse why." 국문도 같게. 영문 한 줄쯤 는다.
- **89 · 국문에서 rollout을 '실행'과 '판'으로 섞어 쓴다 (국문)**
  - 3.5만 "여러 판의 비용", "판 전체의 확률비"다. 다른 절은 모두 '실행'(갱신당 96회 실행, 미완료 실행)이다. '판' → '실행'으로 맞춘다.
  - '실행'은 run(주 실행, 재현 실행)과 rollout(96회 실행)을 함께 뜻한다. 셀 때는 '회'가 붙어 구별되므로 그대로 둔다.
- **90 · 영문 철자가 영국식과 미국식으로 섞여 있다 (영문)**
  - 영국식: Behaviour(2.4·4.5 제목), behavioural(Ⅴ), analyse(서론), favour(3.5·4.2). 나머지는 미국식이다(optimize, modeled, center, initialize). 미국식으로 맞춘다.
- **91 · 영문 단위 표기가 섞여 있다 (영문)**
  - 숫자 뒤에 대부분 'min', 'h'를 쓰는데 세 곳은 'minutes', 'hours'다.
    - 4.2 둘째 문단 "11.23, 10.34 and 14.72 minutes per visit … 2.46 hours per call".
    - 4.2 넷째 문단 "9.52–10.91 minutes per visit … 0.55–1.91 hours per call".
    - 4.5 끝 문단 "from about 94 to 7 minutes per call, with truck time at 93.30 minutes".
  - 숫자 뒤는 min·h로 맞춘다. 'truck-minutes' 같은 개념어는 그대로 둔다.
- **92 · 4.3 '공통 출발점 −0.68%'가 표 3에 없다 (국·영)**
  - "On the development scenario the shared start was 0.68% below SPT, and GSPO and GRPO reached … (Table 3)". 독자는 표 3에서 출발점 행을 찾게 된다. 표 3의 Imitation(+0.10%)은 주 실행의 출발점이다.
  - 값은 수치 파일 `development_month/shared_start_of_marked_runs/cost_pct`(−0.6819)에 있다.
  - 제안: "(the shared start, not listed in Table 3, was 0.68% below SPT)"처럼 표에 없음을 밝힌다.
- **93 · 4.2 E~G 문단의 한 문장은 범위가 흐리다 (영문)**
  - "Daily truck means were shorter on 24–27 of 28 judged days."는 D~G인지 E~G인지 알 수 없다. 국문은 한 문장으로 E~G다.
  - 제안: 앞 문장에 붙인다. "In E–G, truck time fell by …, vessel time rose by …, and daily truck means were shorter on 24–27 of the 28 judged days."
- **94 · '시나리오 A'가 정의보다 먼저 나온다 (국·영 2.1)**
  - 그림 1(b) 문장이다. A~C는 3.6에서 정의된다(82에서 'test'를 뺀 자리).
  - 제안: "at the start of test scenario A (Sec. 3.6)" / "시험 시나리오 A(3.6절) 첫날".

## 선택

- **95 · 'eligible network weights / 학습 대상 가중치'가 무엇인지 없다 (국·영 3.4)**
  - 기록상 정책 가중치 39,521개(가치 머리 제외)다(YR-332-ch 명세). 본문에는 가치 머리가 나오지 않는다. "all policy weights / 정책 가중치 전체"로 쓰면 된다.
- **96 · 2.2 끝 문단 첫 문장이 서로 다른 두 사실을 'so'로 잇는다 (국·영)**
  - "Yard occupancy stayed below reported levels, and quay cranes waited for three yard tractors per block, so vessel handling took about twice its planned duration". 장치율이 원인처럼 읽힌다.
  - 제안: "Yard occupancy stayed below reported levels. Quay cranes waited for the three yard tractors per block, so vessel handling took about twice its planned duration (Table 1)." 국문도 두 문장으로.
- **97 · 4.4 국문에 해석이 하나 더 있다 (국·영 차이)**
  - 국문 "60.0%로 우연 수준(50%)을 조금 넘는 데 그쳤다", 영문 "60.0% of 150 pairs, against 50% by chance".
  - 영문에 "only slightly above 50% by chance"로 맞추거나 국문의 '조금 넘는 데 그쳤다'를 뺀다.
- **98 · 참고문헌 [21] 제목의 'a Optimal'**
  - "Simulation Model Development for Configuring a Optimal Port Gate System". 원문 영문 제목이 이렇게 실렸는지 원문으로 확인한다. 원문 그대로면 둔다.

## 점검하며 맞는지 확인한 것

- 국·영문 숫자와 표 값은 같다(반영 직후 대조, 수정 목록 2 '반영 결과').
- 합과 차이
  - A~C의 트럭 방문 합은 583,000회, 본선 합은 293척이다.
  - 표 4의 차이는 반올림 전 값으로 11.23·10.34·14.72분, 0.96·0.87·2.46시간과 맞는다.
  - 표 6의 판정일 합은 84일이다. 반입 232,962회와 반출 350,038회를 더하면 583,000회다.
- C의 상쇄 계산이 맞는다.
  - 트럭 절감: 14.72분 × 208,500회 = 306만 9천 분.
  - 본선 지연을 가중치 67로 나누고 절감과 견주면 약 208배다. 손익분기 208과 같다.
- 일곱 시나리오
  - 평균 6.07%다(7.09·4.86·6.08·6.20·5.43·6.66·6.15).
  - 부호검정 최솟값은 2/128 = 0.016이다.
- 4.5 양하 기준 29.07시간과 표 4 A의 SPT 본선 29.07시간은 우연히 같게 반올림된 다른 값이다. 각각 29.0750(co 명세 재계산 기록)과 29.0689(수치 파일)다.
- 그림 2(b) '시나리오 A 4일째'는 co 명세의 "A월 4일차"와 새 스크립트 결과(오차 0)가 같다.

## 반영 결과 (2026-12-15, 사용자 지시 "응 이거 새로 파일 만들지말고 기존 논문 버전에 수정반영해줄래?")

- 84~97을 [반영 계획](YR-332-cq-fix-list-3-plan.md)의 문장 그대로 기존 원고(영문 `manuscript.tex`, 국문 `manuscript.docx`)에 넣었다. 새 원고 파일은 만들지 않았다.
- 98은 원문을 확인했다(KoreaScience 논문 쪽). 영문 제목이 "…Configuring a Optimal Port Gate System"으로 실려 있어 그대로 둔다.
- 영문 17곳: 84(3.6·4.2 두 곳), 85, 88, 90(철자 6곳), 91·93(4.2 두 문단·4.5), 92, 94, 95, 96.
- 국문 13곳: 84(3.6·4.2 두 곳), 85, 86(표 3 한글 캡션), 87과 94(2.1 한 문장), 88, 89(두 곳), 92, 95, 96, 97.
- **검증**
  - 영문 12쪽, 경고 0. 원본 묶음(15개 파일)을 따로 풀어 빌드해도 쪽마다 글이 같다.
  - 국문 12쪽, 스키마 검증 통과(문단 343 → 343). 쪽 이미지에서 제목 상자는 1쪽, 표·그림 배치는 그대로다.
  - 고치기 전후 숫자 대조: 빠진 숫자 없음. 늘어난 것은 두 판의 5.31·6.05(88)와 국문의 42·3.6(87·94)뿐이다.
- 남은 것: 75(결과 숫자를 수치 파일에 넣기, 매핑은 반영 계획 75)와 65(국문 표·그림 한글화).
