# YR-332-cq · 수정 목록 3 반영 계획 — 84~98과 75의 수정 매핑 (2026-12-15, 제안)

- 사용자 질문(12/15): "이거 어떻게 수정할껀지 매핑해서 리스트업해볼래?" 대상은 [수정 목록 3](YR-332-cq-fix-list-3.md)의 84~98과 [수정 목록 2](YR-332-cq-fix-list-2.md)의 75다.
- 각 항목의 위치, 지금 문장, 바꿀 문장을 적었다. '영'은 `english/manuscript.tex`, '국'은 국문 Word다. 아직 원고는 고치지 않았다.
- **84 정정**: 점검 때는 3.6의 'replication study'와 4.2의 'replication run'을 다른 것으로 봤다. YR-332-cr 명세를 확인해 보니 둘은 같은 연구다(새 시드로 다시 학습한 뒤 예약 시나리오 셋에서 평가). 문제는 이름 겹침이 아니라, 원고가 둘을 잇지 않아 '재현 실패'가 '다시 학습한 정책이 실패했다'로 읽힌다는 점이다. 아래 84는 이 정정을 반영했다.

## 묶음 1 — 꼭 고칠 것

- **84 · 재현 연구와 재현 실행을 잇고, 통계 용어를 바꾼다 (국·영, 3.6·4.2)**
  - 영 3.6 지금: "A replication study reserved three scenarios. In two of them the generated plans exceeded block capacity, and no policy, including SPT, completed the workload, so its registered verdict was a failed replication."
  - 영 3.6 바꿈: "A replication study retrained the policy with new perturbation and schedule seeds (the replication run) and reserved three scenarios. In two of them the generated plans exceeded block capacity, and no policy, including SPT, completed the workload. Its registered verdict was therefore a failed replication, although no policies could be compared there."
  - 국 3.6 지금: "재현 실험은 시나리오 세 곳을 예약했으나, 두 곳은 … 작업을 끝내지 못해, 재현 실험의 등록 판정은 재현 실패였다."
  - 국 3.6 바꿈: "재현 실험은 섭동·일정 시드를 바꿔 다시 학습하고(재현 실행) 시나리오 세 곳을 예약했다. 두 곳은 생성된 계획이 블록 용량을 넘어 SPT를 포함한 모든 정책이 작업을 끝내지 못했다. 그래서 등록 판정은 재현 실패였으나, 그 두 곳에서는 정책을 비교할 수 없었다."
  - 4.2 첫 언급
    - 영: "A replication with new perturbation and schedule seeds reached −7.62%" → "The replication run reached −7.62%".
    - 국: "새 섭동·일정 시드로 다시 학습한 실행은 −7.62%" → "재현 실행은 −7.62%".
  - 4.2 통계 문장
    - 영: "one paired replication" → "one paired observation".
    - 국: "짝지은 반복 하나로" → "짝지은 관측 하나로".
- **85 · 가중치 거리가 무엇인지 적는다 (국·영, 4.4 첫 문장)**
  - 영: "moved the weights 0.47 (GSPO) and 0.15 (GRPO) from the start" → "moved the weights by a Euclidean distance of 0.47 (GSPO) and 0.15 (GRPO) from the start".
  - 국: "가중치를 움직인 거리는" → "가중치를 움직인 거리(가중치 변화의 유클리드 길이)는".
  - 근거: `scripts/v7/direction_extension.py`의 `norm()`.
- **86 · 국문 표 3 한글 캡션을 영문과 맞춘다 (국)**
  - 지금: "…의 정책별 성능. 비용 변화는 SPT 대비이며 †는 출발점·일정·예산 공유".
  - 바꿈: "…의 정책별 성능. 비용 변화는 SPT 대비다. ES는 학습 정책이고 재현(replication)은 새 시드로 다시 학습했다. †는 출발점·일정·예산 공유".
- **87 · 국문 2.1 인용을 숫자마다 단다 (국)**
  - 지금: "블록은 국내 컨테이너 터미널의 장비 제원 [16]과 선행 모형 [17]에 따라 24베이·10열·최대 6단으로 설정하였다. 21개 블록에 크레인을 두 대씩 배치하였다."
  - 바꿈: "블록의 10열 폭과 최대 6단은 국내 컨테이너 터미널의 장비 제원 [16]을 따랐고, 그 터미널의 크레인 42대를 21개 블록에 두 대씩 균등 배치하였다. 블록 길이 24베이는 Shinoda 등의 수평형 배치 [17]처럼 가정하였다." 영문 2.1과 같은 내용이다.

## 묶음 2 — 낱말·표기만 바꾸는 것

- **89 · 국 3.5 rollout 표기**: "여러 판의 비용을" → "여러 실행의 비용을", "판 전체의 확률비" → "실행 전체의 확률비".
- **90 · 영 철자 6곳을 미국식으로**: Behaviour(2.4·4.5 제목) → Behavior, behavioural(Ⅴ) → behavioral, analyse(서론) → analyze, favour(3.5·4.2) → favor.
- **91·93 · 영 4.2·4.5 단위와 범위 (함께 고친다)**
  - 4.2 둘째 문단: "14.72 minutes per visit … 2.46 hours per call" → "min per visit … h per call".
  - 4.2 넷째 문단 지금: "In E–G, truck time fell by 9.52–10.91 minutes per visit and vessel time rose by 0.55–1.91 hours per call. Daily truck means were shorter on 24–27 of 28 judged days."
  - 4.2 넷째 문단 바꿈: "In E–G, truck time fell by 9.52–10.91 min per visit, vessel time rose by 0.55–1.91 h per call, and daily truck means were shorter on 24–27 of the 28 judged days."
  - 4.5 끝 문단: "from about 94 to 7 minutes per call, with truck time at 93.30 minutes" → "from about 94 to 7 min per call, with truck time at 93.30 min".

## 묶음 3 — 나머지

- **88 · 서론 기여 둘째에 진화 전략 결과를 넣는다 (국·영)**
  - 영 바꿈: "Second, from a shared start and with the same budget, an evolution-strategy run saved 5.31–6.05% relative to SPT in three further scenarios, whereas two group-relative policy-gradient methods [shao2024, zheng2025] saved at most 1.49%, and we analyze why."
  - 국 바꿈: "둘째, 같은 출발점과 예산에서 진화 전략은 추가 시나리오 세 곳에서 SPT 대비 5.31~6.05%를 줄였지만, 그룹 상대 정책 경사 두 방법 [14][15]은 최대 1.49%에 그쳤으며, 그 원인을 측정으로 분석하였다."
- **92 · 4.3 출발점 값이 표에 없음을 밝힌다 (국·영)**
  - 영 바꿈: "On the development scenario GSPO and GRPO reached −1.31% and −0.20% (Table 3), from a shared start 0.68% below SPT that the table does not list."
  - 국 바꿈: "개발 시나리오에서 GSPO와 GRPO는 각각 −1.31%, −0.20%에 도달했다(표 3). 공통 출발점(표에는 없음)은 SPT보다 0.68% 낮았다."
- **94 · '시나리오 A' 첫 등장에 정의 위치를 단다 (국·영 2.1)**
  - 영: "at the start of scenario A" → "at the start of test scenario A (Sec. 3.6)".
  - 국: "시나리오 A 첫날" → "시험 시나리오 A(3.6절) 첫날".
- **95 · 영 3.4 "all eligible network weights" → "all policy weights" / 국 "학습 대상 가중치를 모두" → "정책 가중치 전체를".**
- **96 · 2.2 끝 문단 첫 문장을 둘로 나눈다 (국·영)**
  - 영: "Yard occupancy stayed below reported levels. Quay cranes waited for the three yard tractors per block, so vessel handling took about twice its planned duration (Table 1)."
  - 국: "야드 장치율은 보고된 수준보다 낮았다. 안벽크레인은 블록당 야드 트랙터 3대를 기다려 본선 작업시간이 계획의 약 2배였다(표 1)."
- **97 · 국 4.4의 해석 한 마디를 영문에 맞춰 뺀다**: "150쌍의 60.0%로 우연 수준(50%)을 조금 넘는 데 그쳤다" → "150쌍의 60.0%였다(우연 수준 50%)".
- **98 · 참고문헌 [21] 제목**: 학술지 누리집에서 원문 영문 제목을 확인한다. 같으면 두고, 다르면 국·영 목록을 함께 고친다.

## 75 — 수치 파일에 넣을 결과 숫자와 원 기록

- 지금 영문 본문의 숫자 180개 중 52개가 수치 파일에서 바로 찾아지지 않는다. 결과 숫자만 아래처럼 넣는다. 설정값·외부 근거값(속도 1.17, 왕복 470초, 용선료, 선박 규모 등)은 표 1과 `configs/anchors/`가 근거라서 넣지 않는다.
- 넣을 것 (`scripts/paper/v7_es_manuscript_numbers.py`)
  - 개발 시나리오 트럭 206,500회: `yr332_es_training/summary.json`의 규칙 행 → `development_month()`에 방문·척 수 추가.
  - 표 3 PPO 두 행(107.39·33.10·+5.52, 117.15·33.41·+11.95): 30분은 `yr332_gate_age_curve/flat/evaluation/retrained/result.json`, 1시간은 `yr332_one_hour_flat/evaluation/retrained/result.json` → 새 함수 `ppo_rows()`. 비용 변화는 같은 가중치 67로 SPT 대비 계산.
  - 표 4 ES 트럭 63.61·97.04·89.04와 합계 583,000·576,000: `yr332_confirmation/runs/*-es.json` → `months_abc()`·`months_efg()`에 정책별 평균과 합계 추가.
  - 표 6 Δ트럭·Δ본선: 같은 run 파일의 날짜별 `trucks·truck_min·ships·ship_min` → `demand_groups()`에 방문당·척당 차이 추가.
  - 4.5 '78%': `yr332_contested_choice/summary.json`의 `slack_at_cap`(0.779) → `behaviour()`가 가져오는 항목에 추가.
  - 후속 실행 93.30분·5.19%: `yr332_joint_es/summary.json`. 원 기록은 게이트 아웃 기준 98.30분이다. 규칙의 두 기준 차이(106.88 − 101.88 = 5.00분, 정책과 무관한 출구 이동)를 빼면 93.30분이 된다 → 새 함수 `follow_up_run()`에 이 계산을 그대로 적는다.
  - 4.5 작업 유형별 숫자 12개(12.03→11.49분, 150.74→130.78분, 29.07→30.63시간, 26.21→27.21시간, 273척·232,258건, 191척·118,836건): 로컬 원장 `build/yr332_joint_turnaround/confirmation/runs/*/trucks.jsonl.gz`와 본선 원장 → 새 함수 `job_type_breakdown()`. 원장이 없으면 기존 선택 항목처럼 null로 쓴다.
  - 2.1 재고 646개: 로컬 입력 `build/.../12304301/month.json.gz` → 그림 2(b) 확인 스크립트처럼 그림 1(b) 원본(`figures/yard-block.tex`)과 대조하는 확인 스크립트.
- 이미 있는 것(단위·반올림만 달라 자동 대조가 못 찾음)
  - C 상쇄 306만 9천·98만 8천·208만 1천 분은 `months_abc`에 있다(3,068,661, 987,617, 2,081,045).
  - 약 13,700회는 `es_noise_scale`에 있다(13,704).
  - 약 24,000번은 `diagnosis`에 있다.
- 검증
  - 스크립트를 다시 돌려 기존 값이 하나도 바뀌지 않았는지 본다.
  - 자동 대조를 다시 해 결과 숫자 중 못 찾는 값이 0개인지 본다.
  - 원고 숫자와 다른 값이 나오면 그 항목만 따로 보고한다.

## 반영 순서와 확인

1. 묶음 1·2(84~87, 89~91, 93)를 국·영에 함께 넣는다.
2. 사용자가 고르면 묶음 3을 넣는다.
3. 75는 원고 글을 바꾸지 않는 작업이라 따로 커밋한다.
4. 매번 확인한다.
   - 영문 빌드 경고 0이고, 원본 묶음 단독 빌드가 같은 문서를 낸다.
   - 국문 스키마 검증과 Word PDF 쪽 이미지에서 제목 상자가 1쪽에 있다.
   - 고치기 전후 숫자를 대조한다.
- 분량: 84·88이 영문 각 1줄쯤 늘고 97은 줄어든다. 두 판 모두 12쪽 안에 들 것으로 보지만 빌드로 확인한다.
