# 국문과 영문 원고 표현 검토 28 — 비교 기준, 설명의 정확성, 학술 문체

2026-12-24 | [논문 보강 작업](YR-332-cq-paper-strengthening.md) | [앞선 교정과 목차 확정](YR-332-cq-fix-list-27.md) | [영문 투고본](../../../docs/paper/v7/submission/ES-Yard-Crane-Job-Prioritization.pdf) | [국문 원고](<../../../docs/paper/v7/korean/컨테이너 터미널 야드크레인의 작업 우선순위 결정을 위한 진화 전략 기반 정책 학습 연구.docx>)

**종합 판단**　비교 규칙을 선정하고, 정책을 학습한 뒤, 트럭 시간 단축과 본선 시간 증가를 함께 보여 주는 구성이 명확하다. 현재 목차와 도표 배치를 유지해도 된다. 다만 일부 문장에서 비교 범위와 계산 단위가 생략되어 현장 적용이나 방법 간 우열을 실제 검증 범위보다 넓게 읽을 수 있다.

**반영 상태**　393~422번은 아래 검토 당시의 제안이다. 이후 423~444번과 함께 승인받아 두 판에 반영했다. 최종 문구와 검증 결과는 [수정 목록 29](YR-332-cq-fix-list-29.md)에 기록했다. 아래 줄 번호는 [검토 당시 영문 원본](https://github.com/bbageon/port-schedule-optimization/blob/f012f8f51e5e4b935168f603a46531ba671c1ddb/docs/paper/v7/english/manuscript.tex) 기준이다.

- 최단 처리시간 우선 규칙을 SPT로 쓴다. ES는 진화 전략으로 학습한 주 정책이다. ES†는 두 정책 경사 방법인 GRPO와 GSPO에 초기 정책과 학습 일정을 맞춘 비교용 실행이다. 롤아웃은 한 정책으로 한 일정을 한 번 시뮬레이션한 것이다.
- [수치 기록](../../../docs/paper/v7/es-manuscript-numbers.json)에서 주 정책의 7개 시나리오 평균, 별도 비교 3개의 결과, 예비실험, 검증 비용, 시간 변화와 손익분기점을 대조했다. 이 검토에서 새 실험은 하지 않았다.

## 1. 뜻을 정확히 하기 위해 우선 고칠 10곳

### 393. 초록, 4.2절, 결론 — 평균을 낸 단위 (55, 319, 372행)

- “평균 6.07%”만으로는 시나리오별 절감률을 평균했는지, 모든 방문과 기항의 비용을 합산해 절감률을 구했는지 구분하기 어렵다. 시험 시나리오 수는 실험 설계에서 밝힌다. 초록과 결론에서는 ‘시험 시나리오에서’로 바로 시작해 평균 절감률을 제시한다. 개별 시나리오의 결과와 평균 산출 방식은 4.2절에서 설명한다. 11.2분과 1.25시간도 시나리오별 평균 시간의 차이를 다시 평균한 값이다. E~G만 시간 상한을 적용했다.
- 국문안　“시험 시나리오에서 학습 정책의 가중 비용은 SPT 적용 시보다 평균 6.07% 낮았다.” 초록의 방법 문장에 국내 터미널 자료를 참고해 합성 시나리오를 구성했고, 전체 작업이 완료된 경우를 비교 대상으로 삼았다는 점을 남긴다.
- 영문안　“Across the synthetic test scenarios with complete runs, the trained policy reduced weighted cost by an average of 6.07% relative to SPT.”
- 4.2절에서는 그림 8(a)를 인용해 각 시험 시나리오에서 가중 비용이 감소했음을 밝힌다. “SPT 대비 가중 비용 절감률을 시나리오별로 구한 뒤 산술평균하였다. 방문당 트럭 턴타임과 기항당 본선 작업시간의 평균 차이도 시나리오별로 구한 뒤 같은 비중으로 평균하였다.” 신뢰구간은 한 번 학습한 정책의 시나리오 간 변동을 나타낸다는 기존 설명을 유지한다.

### 394. 2.2절과 4.5절 — 트럭 방문과 컨테이너 개수 (111, 367, 372행)

- “3,500회와 5,000회는 … 약 3,800대, … 약 5,400개와 비슷하고”는 차량 수와 컨테이너 수를 같은 단위로 읽게 한다. 관측치의 단위와 모형 설정을 분리한다.
- 국문안　“Park과 Kim[23]은 국내 컨테이너 터미널의 하루 트럭 통행량을 약 3,800대로, Kim 등[22]은 하루 컨테이너 반출입량을 약 5,400개로 보고한다. 이 수치를 참고하여 표 1과 같이 실험 환경을 구성한다.”
- 영문안　“Park and Kim [23] report a daily gate volume of about 3,800 trucks at a Korean container terminal. Kim et al. [22] report about 5,400 containers per day. We use these figures to configure the simulation environment shown in Table 1.”
- 2.2절에서는 표 1의 방문량을 다시 나열하지 않는다. 앞 문단의 표 1 안내는 이 문장과 합치고 인용이 없는 설정값은 가정이라는 설명을 남긴다. 4.5절과 결론에서는 “관측 물량에 가까운 날”을 “일일 트럭 방문량이 가장 낮은 두 집단”으로 구체화한다.

### 395. 2.3절과 3.3절 — 두 크레인의 배차 순서 (134, 187~192행)

- “한 블록의 두 크레인은 차례로 결정한다”는 크레인 순서가 고정된 것으로 읽힌다. [배차 코드](../../../src/yard_rl/v7/crane/on_policy.py#L124)는 가능한 조합에서 하나를 정한 뒤 중복과 충돌을 걸러 낸다.
- 국문안　“두 크레인이 동시에 유휴 상태이면 가능한 작업–크레인 조합 중 하나를 먼저 선택한다. 이어서 첫 배정과 양립할 수 있는 조합 중에서 다른 크레인의 작업을 정한다.”
- 영문안　“When both cranes are idle, the policy first selects a feasible job–crane pair. It then selects an assignment for the other crane from the pairs compatible with the first choice.” 식 (4)의 집합은 각 선택 단계에 남은 조합으로 정의한다.

### 396. 3.2절과 3.4절 — ‘실제 운영’의 범위 (184, 204행)

- 국문의 “실제 운영과 같은 방식”, “실제 운영과 같이”는 현장 운용 결과를 확인한 듯하다. 영문의 “primary evaluation”이 이번 실험에 맞는다.
- 국문안　“진화 전략은 학습 중 후보 평가와 주 시험 모두에서 식 (4)에 따라 점수가 가장 높은 조합을 선택한다.” 3.2절에서 원리를 소개하고 3.4절에서는 식 (4)만 연결한다.
- 영문안　“During training, each candidate uses the same greedy selection rule as in the primary simulation tests.” 결론의 “greedy selection in operation”도 “greedy selection at evaluation”으로 맞춘다.

### 397. 초록, 3.4~3.5절, 그림 5, 결론 — 같은 실행 횟수의 범위 (55, 72, 202, 220, 372~374행)

- “같은 롤아웃 횟수”, “same rollout budget”에서 같게 맞춘 것은 정책 갱신에 쓰인 표본 수다. ES와 ES†는 매 세대 세 일정에서 후보를 96회 실행하고 섭동 전 정책을 별도로 각 1회 실행했다. [순위 계산](../../../scripts/v7/es_training.py#L223)에는 후보만 들어간다. [비교용 실행](../../../scripts/v7/ship_margin_es.py#L65)도 이 절차를 쓴다.
- 국문안　“세 방법은 반복당 96회의 롤아웃을 정책 갱신에 사용한다. 진화 전략에서는 갱신 전 정책을 세 일정에서 한 번씩 별도로 평가한다. 후보 순위는 가중치를 바꾼 정책의 결과만으로 정한다.”
- 영문안　“Each method uses 96 rollouts per iteration to update the policy. For the evolution strategy, we also evaluate the unperturbed policy once per schedule and rank only the perturbed candidates.” 초록에서는 “the same number of training rollouts per iteration”으로 쓴다. 표 3에서 한 반복당 갱신 횟수가 방법마다 다르기 때문이다.
- 근거　[주 실행](../../../outputs/reports/yr332_es_training/runs/)과 [비교용 실행](../../../outputs/reports/yr332_ship_margin_es/runs/) 모두 16세대 각각에서 후보 기록 96개와 기존 정책 기록 3개를 확인했다. 96이라는 값은 유지한다. 전체 실행 시간과 계산량이 같다는 뜻으로 확장하지 않는다.

### 398. 2.2절, 3.6절, 4.2절 — 30일 비용과 28일 판정 (95, 244~246, 302행)

- “평가 대상은 … 28일”과 “30일 가중 비용”이 멀리 떨어져 있다. “중단”도 실행 도중 멈췄다는 뜻으로 읽힌다. 일별 판정과 전체 비용의 기간, 종료점을 한곳에서 구분한다.
- 국문안　“가중 비용은 30일 전체에 대해 계산한다. 일별 비교에서는 게이트 진입일을 기준으로 3~30일차의 28일을 분석한다. 각 실행이 끝나면 일평균 트럭 턴타임이 같은 날 SPT의 세 배를 초과한 날이 있는지 확인한다.”
- 영문안　“We calculate weighted cost over all 30 days. For the daily comparison, we group visits by gate-entry date and analyze days 3–30. After each run, we check whether the daily mean truck turn time exceeds three times the corresponding SPT value on any of those days.”
- 바로 다음에 일별 판정에는 출구 이동을 포함했고 식 (1)은 마지막 야드 작업 완료까지라는 점을 둔다. A~C에서 종료점을 바꿔도 일수와 중단 판정이 같았고, 사전 계획인 2~29일차를 써도 최종 판정이 같았다는 두 결과는 분리해 유지한다. [판정 기록](YR-332-cq-fix-list-27.md)

### 399. 3.6절, 4.2절, 그림 6 — 완료 사례와 사전 판정의 범위 (248, 319행)

- “네 곳에서 더 평가”, “Only A–C had a pre-specified criterion”은 재현 실험에 별도 기준이 있었고 그 기준을 충족하지 못했다는 같은 원고의 설명과 충돌할 수 있다. “네 곳”은 추가로 비용 비교까지 마친 시나리오 수다.
- 국문안　“재현 실험의 세 시나리오 중 D에서만 모든 정책이 작업을 완료하였다. 나머지 두 시나리오에서는 모든 정책에 미완료 작업이 남아 재현 기준을 충족하지 못하였다. 이후 별도의 선별 기준을 통과한 E~G에서 최적화 방법을 비교하였다.”
- 영문안　“Only scenario D of the three replication scenarios yielded complete runs for all policies. The replication failed its pre-specified criterion. We subsequently compared optimization methods on three screened scenarios (E–G).” 4.2절은 “3.6절의 주 평가 통과 기준은 A~C에 적용하였다 / The primary pass criterion in Sec. 3.6 applied to A–C.”로 한정한다.

### 400. 4.3절과 그림 7 — 비교 대상과 검증 비용의 방향 (329행)

- 영문 “only ES† substantially reduced weighted cost”는 ‘상당한’의 기준이 없고 국문의 “절감 폭이 가장 컸다”보다 강하다. 두 정책 경사 방법이 모두 “초기 수준에 머물렀다”는 문장도 그림 7의 서로 다른 추세를 가린다.
- 국문안　“개발 시나리오와 E~G 각각에서 세 방법 중 ES†가 가중 비용을 가장 많이 줄였다. 16회 반복 후 검증 비용은 초기값과 비교해 ES†에서 낮아졌고, GSPO에서는 비슷했으며, GRPO에서는 높아졌다.”
- 영문안　“Among the three methods with the same initial policy, ES† achieved the largest cost reduction relative to SPT in the development scenario and in each of E–G. After 16 iterations, validation cost was lower than its initial value for ES†, nearly unchanged for GSPO and higher for GRPO.”
- 근거　[그림 7의 값](../../../docs/paper/v7/english/figures/method-validation.tex)은 SPT 대비 공통 초기값 −1.81%, 마지막 ES† −7.94%, GSPO† −1.79%, GRPO† −0.41%다. GRPO는 초기값보다 높지만 SPT보다는 낮다. 시험 결과에서 1.49%는 두 방법을 통틀어 가장 큰 절감률이며 G에서 GRPO의 비용은 오히려 0.24% 늘었다. [시험 기록](../../../outputs/reports/yr332_grpo16/README.md)

### 401. 4.4절 — 잡음 추정의 대상과 해석 (339~341행)

- “그룹 갱신 한 번에서”는 어떤 방법의 어느 시점인지 불명확하다. 약 13,700회는 신호와 잡음의 크기가 같아지는 지점의 추정치다. 학습 완료에 필요한 횟수로 해석할 수 없다. [계산 코드](../../../scripts/v7/direction_extension.py#L204)는 비교용 ES†의 기록을 쓴다. [잡음 진단](../../../outputs/reports/yr332_direction_extension/noise/es.json)의 기울기 크기를 대조했을 때 16세대 모두 [ES† 기록](../../../outputs/reports/yr332_ship_margin_es/generations/)과 일치했다.
- 국문안　“롤아웃을 96회씩 묶어 분석했을 때 GSPO와 GRPO의 평균 기울기를 표본 잡음과 구분하기 어려웠다. ES†의 0~3세대 기록을 바탕으로, 신호 대 잡음비가 1에 이르는 데 필요한 롤아웃 수를 약 13,700회로 추정하였다.”
- 영문안　“In the 96-rollout batches examined, the mean gradients for GSPO and GRPO were difficult to distinguish from sampling noise. For ES†, data from generations 0–3 suggested that a signal-to-noise ratio of one would require approximately 13,700 rollouts.” [측정 범위](../../../outputs/reports/yr332_direction_extension/README.md)는 GSPO 0, 15세대와 GRPO 15세대다. 원인 해석은 가능성으로 남긴다.

### 402. 4.5절, 그림 10(c) — 작업시간과 완료 시각의 차이 (344행)

- “Both discharge and loading took longer”는 양하와 적하 각각의 순수 작업시간을 잰 듯하다. [집계식](../../../scripts/paper/v7_es_manuscript_numbers.py#L446)은 본선 예정 시작부터 각 유형의 마지막 안벽 작업 완료까지를 잰다. 두 값은 합산할 수 없다.
- 국문안　“본선의 예정 작업 시작을 기준으로 비교했을 때, ES에서는 SPT보다 마지막 양하 작업이 평균 1.55시간, 마지막 적하 작업이 평균 0.99시간 늦게 끝났다.”
- 영문안　“Relative to the scheduled start of vessel handling, the last discharge move ended 1.55 h later on average under ES than under SPT, and the last loading move ended 0.99 h later.” 두 유형을 모두 처리한 기항은 두 집단에 모두 포함했다는 설명을 유지한다.

## 2. 문장을 읽기 쉽게 다듬을 14곳

| 번호 | 위치와 현재 표현 | 제안과 이유 |
|---|---|---|
| 403 | 제목과 초록 34, 55행. “개발 시나리오에서 고전 규칙 7종 중 성능이 가장 좋았던 SPT보다” | 제목과 핵심 용어는 유지한다. 긴 수식어는 방법 문장으로 옮긴다. “개발 시나리오에서 고전 규칙 7종 중 가중 비용이 가장 낮았던 SPT를 모방하도록 정책을 사전학습한다.” 영문은 “We pretrain a Transformer policy to imitate SPT, the lowest-cost rule among the seven evaluated in the development scenario.” 조합에 점수를 매긴다는 설명도 남긴다. |
| 404 | 서론 62~70행. “트럭을 상대하는”, “신용 할당을 수행한다” | “트럭 작업을 처리하는”, “각 배차 결정이 최종 결과에 얼마나 기여했는지 추정한다(신용 할당)”로 쓴다. 영문 “individual effects”의 대상은 “the effect of each dispatch decision”으로 구체화한다. |
| 405 | 서론 66행과 3.1절. “기계 하나에서 … 최소로 하므로”, “같은 수준에서 출발” | 단일 기계의 이론적 성질과 이 모형의 비교 결과를 나눈다. “모든 작업이 처음부터 대기 중이고 처리시간이 고정된 단일 기계 문제에서 SPT는 완료시간의 합을 최소화한다[5]. 본 연구에서는 개발 시나리오의 가중 비용을 기준으로 초기 규칙을 선정한다.” 3.1절은 “We therefore pretrain the policy to approximate SPT before optimizing weighted cost.” 표 4의 모방 정책과 SPT는 비용이 0.10% 다르다. |
| 406 | 2.1절 76~92행 및 표 1. “그 터미널의 크레인 42대를 … 배치하였다” | 실물 장비 수와 모형 배치를 분리한다. “국내 터미널의 야드크레인 수(42대)를 참고하여 모형의 21개 블록에 두 대씩 배치한다.” “We use the terminal’s reported fleet size of 42 yard cranes and assign two cranes to each of the 21 simulated blocks.” 인용 [18]은 관측한 장비 수에 붙인다. |
| 407 | 2.2절 95~97행. “생성기는 … 생성한다”, “일평균의 38%” | “같은 모형에서 난수 시드를 달리하여 30일 단위 시나리오를 생성한다.” “하루 방문량의 38%를 24시간에 균등하게 배분하고 나머지를 세 시간대에 집중시킨다.” 영문은 “The arrival profile allocates 38% of daily visits uniformly over 24 hours and distributes the remainder across three Gaussian peaks.” 표본이 정확히 그 비율로 도착했다는 뜻은 피한다. [도착 모형](../../../src/yard_rl/v7/world/integrated/terminal_stream.py#L205) |
| 408 | 2.2절 113~115행. “큰 기항일수록”, “계획 양적하”, “Because quay cranes waited …” | “선박이 클수록 더 많은 안벽크레인과 작업을 배정한다.” “모형의 일평균 양적하 예정 건수는 장비 수를 참고한 터미널의 일평균 처리 건수보다 적었다.” 약 두 배라는 관측과 원인 해석을 분리한다. “In the simulation, vessel handling took about twice as long as planned. Quay cranes sometimes waited for yard tractors.” |
| 409 | 2.3절 식 (3) 앞뒤 144~149행. “용선료로 환산”, “모든 경과시간에 같게 적용” | “트럭 턴타임의 합에 본선 작업시간 합의 67배를 더해 가중 비용을 구한다. 두 시간은 모두 분 단위이다.” “We sum truck turn times and add 67 times the sum of vessel handling times, with both measured in minutes.” 서론은 “두 요금의 비율을 가중치로 사용한다”로 줄인다. 실제 지급액과의 구분은 유지한다. |
| 410 | 3.3절 192행. “크기가 다른 집합을 마스크로 받고”, “조합의 작업, 크레인, 조합 임베딩” | 구조 선택 이유와 계산 절차를 두 문단으로 나눈다. “결정마다 조합 수가 달라 패딩한 자리는 마스크로 제외한다. 입력 순서가 각 조합의 점수에 영향을 주지 않도록 위치 인코딩을 생략한다.” 끝은 “작업, 크레인, 두 대상을 연결한 조합의 임베딩을 이어 붙여 점수를 계산한다.” 영문은 “For each feasible pair, the scoring network concatenates the job, crane and pair embeddings.” |
| 411 | 3.3절 194행. “사전학습의 정답 레이블은 SPT의 선택이다[33].” | [33]이 이 연구의 SPT 정답도 정한 것처럼 읽힌다. “선행연구에서는 모방학습으로 배차 규칙을 도출하였다[33]. 본 연구에서는 각 상태에서 SPT가 선택한 조합을 정답으로 사용한다.” 영문은 “Following prior work on imitation learning for dispatching [33], we use the pair selected by SPT as the training label.” [원 논문의 초록](https://link.springer.com/article/10.1007/s10951-017-0534-0)은 최적화 모형으로 정답을 만든다. |
| 412 | 3.4절 202~213행, 식 (5). “방향마다 섭동을 더하거나 빼서”, “rank differences” | “매 세대 표준정규분포에서 독립적으로 뽑은 방향 벡터 16개를 사용한다. 각 벡터 εₖ에 크기 σ를 곱한 뒤 현재 가중치에 더하고 빼서 후보 정책 32개를 만든다.” 식 (5) 앞은 “For each mirrored pair, we use the difference in rank utilities to compute the update direction.” 순위 번호와 변환한 순위 점수를 구분한다. [설정값](../../../scripts/v7/es_training.py#L47) |
| 413 | 3.4절 206행. “순위가 대체로 같았다”, “Rankings usually agreed” | 32개 전체의 순위로 읽히지 않도록 “각 대칭 쌍에서 어느 후보의 비용이 더 낮은지 두 일정씩 비교하였다. 사전학습 정책의 선택이 약 20% 바뀔 때는 48번 중 40번, 약 5% 바뀔 때는 48번 중 22번 같은 후보의 비용이 낮았다.” “The same candidate had the lower cost on both schedules in 40 of 48 comparisons at the 20% setting and in 22 of 48 at the 5% setting.” [집계 기준](../../../scripts/paper/v7_es_manuscript_numbers.py#L258) |
| 414 | 3.5절 216~218행. “비용에 음의 부호를 붙여 그룹 안에서 표준화하여”와 본선 여유시간의 긴 수식어 | “같은 일정에서 얻은 평균 비용에서 각 롤아웃의 비용을 뺀 뒤 그 차이를 비용의 표준편차로 나눈다. 모든 비용이 같으면 점수는 0이다.” “Within each schedule, we subtract each rollout cost from the mean cost and divide the difference by the standard deviation. If all costs are equal, we assign a score of zero to each rollout.” 여유시간은 “야드의 추가 지원 없이 작업할 수 있는 시간에, 같은 본선에서 가장 늦게 끝나는 크레인과의 예상 완료 시각 차이를 더한다”로 분리한다. [표준화](../../../scripts/v7/group_dispatch_objective.py#L62) 및 [여유시간](../../../scripts/v7/ship_margin_feature.py#L49) |
| 415 | 4.4절 339행. “표본추출한 미래 세 개의 평균 결과”, “ranked … correctly” | “한 결정을 달리한 두 대안에 대해 이후 트럭 도착 오차를 세 번 다시 뽑았다. 세 번의 평균 최종 비용과 원래 일정의 최종 비용이 같은 대안을 더 낮게 평가한 비율은 150쌍 중 60.0%였다.” 영문은 “For 60.0% of the 150 pairs, the mean cost over three resampled continuations gave the same ordering as the cost under the original arrivals.” [원래 일정의 두 비용이 같은 쌍은 제외](YR-332-cd-predicted-remainder-horizon.md)했다. |
| 416 | 4.5절과 결론 367~378행. “트럭 절감”, “주된 주장은 … 비교이며”, “lies outside the scope” 반복 | “트럭 턴타임 단축 폭”과 “주 분석에서는 한 번 학습한 정책을 SPT와 비교하였다”로 바꾼다. 4.5절의 손익분기점은 “학습한 정책을 고정하고 시간 가중치만 바꿔 비용을 다시 계산하면 …”으로 한정한다. 결론은 아래 예시처럼 주 결과와 대가를 붙이고, 최적화 방법의 한계와 적용 가능한 야드 배치를 별도 문단으로 둔다. |

## 3. 표와 그림에서 바로잡을 6곳

| 번호 | 위치 | 현재 표현과 변경안 |
|---|---|---|
| 417 | 표 2, 2.4절 157~173행 | “거리와 대기시간 복합 / Distance and wait”를 “이동시간 − 대기시간 / Travel time minus waiting time”으로 바꾼다. [실제 규칙](../../../src/yard_rl/v7/dispatch.py#L229)은 이동거리를 속도로 나눈 시간에서 대기시간을 뺀다. 두 그룹과 행 순서는 유지한다. |
| 418 | 표 3, 3.4절 202, 213, 233행 | 본문에서 주 실행 ES의 설정을 표 3으로 안내하지만 열 제목은 ES†뿐이다. 같은 수치가 적용되는 열을 “ES, ES†”로 바꾸고, ES†와 두 정책 경사 방법만 초기 정책을 공유한다는 설명은 3.5절에 남긴다. 표의 공통 설정과 입력의 차이를 구분한다. |
| 419 | 그림 5 및 3.5절 216행 | “탐험 위치”는 “탐색 공간 / Search space”으로 바꾼다. “신용 할당 단위”는 결정마다 별도 보상을 준다는 오해를 낳을 수 있다. “순위 또는 확률비의 단위 / Unit of ranking or ratio”로 바꾸고 “후보 정책 / 개별 결정 / 롤아웃 전체”를 쓴다. 두 정책 경사 방법은 롤아웃 안에서 같은 표준화 점수를 공유한다. [계산](../../../scripts/v7/group_dispatch_objective.py#L81)에서 GRPO는 결정별 확률비에, GSPO는 그 기하평균에 클리핑을 적용한다. |
| 420 | 표 5와 4.2절 293~304행 | 위쪽 “ES” 두 행을 “ES(탐욕적 선택) / Greedy ES”로 명시한다. 아래쪽은 이미 “확률적 선택”으로 표시돼 있다. “네 실험 조건”은 처음에 “SPT, 모방 정책, ES의 탐욕적 선택과 확률적 선택”으로 풀어 쓴다. 주 비교의 비용 변화율은 그림 8(a)에서 확인할 수 있다. |
| 421 | 표 6, 표 7, 4.5절 307~317, 353~367행 | 표 6의 음수와 양수가 시간 자체로 보이지 않도록 “트럭 턴타임 변화 / Δ truck turn time”, “본선 작업시간 변화 / Δ vessel handling time”으로 쓴다. 표 7 제목에는 비교 주체를 넣어 “일일 트럭 물량별 ES와 SPT의 성능 차이 / ES–SPT differences by daily truck volume”으로 쓴다. 표 7의 변화율은 SPT 기준이고 15,000회 집단은 이틀뿐이라는 본문 설명을 유지한다. |
| 422 | 그림 7~9, 4.1~4.4절 | 그림 7과 9는 비용의 절대값을 그리지 않는다. “학습 반복별 검증 비용 변화율 / Percentage change in validation cost by training iteration”, “갱신 방향별 검증 비용 변화율 / Percentage change in validation cost along each update direction”으로 쓴다. 두 축의 SPT 기준을 유지한다. 그림 8의 “굵은 글자” 범례는 “굵은 글자 = 주 시험 A~C / Bold = primary tests A–C”로 좁히면 재현 시험의 별도 기준과 구별된다. |

## 4. 문단을 이어 읽었을 때의 예시

아래 문단은 기존 문장을 대체하는 예시다.

**초록 결과 부분**

> 국내 터미널의 혼잡 시간대와 물량을 참고해 구성한 합성 시나리오 중 전체 작업이 완료된 경우를 분석하였다. 시험 시나리오에서 학습 정책의 가중 비용은 SPT 적용 시보다 평균 6.07% 낮았다. 게이트 진입부터 마지막 야드 작업 완료까지의 트럭 턴타임은 방문당 평균 11.2분 줄었고 본선 작업시간은 기항당 평균 1.25시간 늘었다. 이 중 3개 시나리오에서 최적화 방법을 비교하였다. 세 방법은 초기 정책과 학습 일정이 같았고, 매 반복에서 정책 갱신에 사용한 롤아웃 수도 같았다. SPT 대비 가중 비용 절감률은 진화 전략의 변형 실행에서 5.31~6.05%였고, 두 정책 경사 방법(GRPO, GSPO)의 최대 절감률은 1.49%였다.

> Across the synthetic test scenarios with complete runs, the trained policy reduced weighted cost by an average of 6.07% relative to SPT. Mean truck turn time from gate entry to completion of the last yard job fell by 11.2 min per visit, while mean vessel handling time rose by 1.25 h per call. In three of these scenarios, we compared methods using the same initial policy, training schedules and number of training rollouts per iteration. Relative to SPT, the evolution strategy variant reduced weighted cost by 5.31–6.05%. The largest reduction for either policy-gradient method (GRPO or GSPO) was 1.49%.

**결론 첫 문단**

> 개발 시나리오에서 가중 비용이 가장 낮은 고전 규칙인 SPT를 모방하도록 트랜스포머 정책을 사전학습한 뒤, 같은 일정에서 후보 정책을 비교하는 진화 전략으로 개선하였다. 시험 시나리오에서 학습 정책을 적용했을 때 트럭 턴타임은 SPT 적용 시보다 짧았고 본선 작업시간은 길었다. 본선 1분에 트럭 67분의 가중치를 적용한 결과, SPT 대비 가중 비용은 평균 6.07% 감소하였다. A~C에서는 트럭 턴타임 감소분의 대부분이 반출 작업에서 나타났으며, 일일 트럭 방문량이 많은 집단에서 비용 절감률이 컸다.

> We pretrained a Transformer policy to imitate SPT, the classical rule with the lowest weighted cost in the development scenario. We then used an evolution strategy to refine the policy by comparing perturbed policies on shared schedules. Across the test scenarios, the trained policy shortened truck turn time and increased vessel handling time relative to SPT. With one vessel-minute weighted as 67 truck-minutes, the mean reduction in weighted cost relative to SPT was 6.07% across scenarios. In A–C, pickups accounted for most of the reduction in truck turn time, and cost reductions were larger on days with more truck visits.

다음 문단에서 E~G의 방법 비교를 따로 제시한다. 세 방법에 공통인 조건과 각 정책 경사 방법을 한 번씩 학습했다는 한계를 같은 문단에 둔다. 재현 실험의 미완료 두 건도 완료된 비교 결과와 함께 언급한다.

## 5. 유지할 표현과 확인 범위

- **제목과 구성**　제목은 대상, 문제, 학습법을 모두 밝힌다. 5개 장과 15개 절의 순서가 두 판에서 같다. 3.3절과 4.5절의 12월 18일 승인 문구를 유지한다. 3.2절은 원리, 3.4절은 학습 절차, 3.5절은 방법별 비교 조건을 맡는 구성이 적절하다.
- **방법과 결과**　식 (1)~(3)의 측정 구간과 가중 시간, 식 (4)의 최고점 선택, 식 (5)의 대칭 쌍 갱신을 유지한다. 그림 1~4의 배치와 시간 구간, 그림 6의 평가 순서, 표 2의 기본 규칙과 복합 규칙 구분, 표 4의 학습 정책 비교가 본문과 맞는다. 그림 5의 공통 입력과 신호를 먼저 보여 주는 배열을 유지한다.
- **해석의 한계**　세 가지 결과를 가깝게 배치한다. 트럭 시간은 짧아졌고 본선 시간은 길어졌다. 가장 물량이 많은 집단은 이틀뿐이다. C에서 블록 재고가 가득 찼다는 관측은 자정 기록에 한정된다. 적용 범위는 시험한 정책과 터미널 배치로 한정한다.
- **참고문헌과 한영 대조**　두 판의 영문 초록과 표 7개, 그림 10개의 영문 캡션은 공백과 조판 문자를 정리하면 일치한다. 본문과 표에 표시된 문헌 번호는 양쪽 모두 54개이고, 문헌별 인용 횟수도 37건 모두 같다. [10], [14], [15], [17]은 양쪽 모두 사전 공개본으로 표시한다. DOI(문헌 고유 식별번호) 추가나 문헌 교체는 제안에 포함하지 않았다.
- **검토 범위**　각 13쪽의 현행 원고와 영문 투고용 파일을 기준으로 문장, 기호, 표와 그림의 표현 및 인용 위치를 검토했다. [33]은 원 논문의 초록과 대조했다. 참고문헌 37편의 전문을 다시 검증하거나 위 대안의 새 지면을 조판하는 작업은 포함하지 않았다.
