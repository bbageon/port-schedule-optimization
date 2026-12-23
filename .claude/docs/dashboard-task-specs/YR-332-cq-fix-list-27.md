# 영문 심사본 교정 제안 27 — 문체, 기술용어, 그림과 표, 문법

2026-12-22 | [논문 보강 작업 명세](YR-332-cq-paper-strengthening.md) | [앞선 제안 346~368](YR-332-cq-fix-list-26.md) | [검토한 영문 PDF](<../../../docs/paper/v7/english/A Study on Evolution-Strategy-Based Policy Learning for Job Prioritization of Container Terminal Yard Cranes.pdf>)

**판정**　학술 영어의 기본 문체와 그림 양식은 적절하다. 명백한 철자 오류나 문장이 성립하지 않는 곳은 발견하지 못했다. 먼저 고칠 곳은 어떤 대상을 비교했고 무엇을 실제로 측정했는지에 관한 7건이다. 나머지 16건은 표현과 가독성 개선안이다. 점검 뒤 사용자 승인으로 23건을 두 판과 투고 파일에 모두 반영했다. 반영 결과는 아래에 기록했다.

- 아래 쪽수와 줄 번호는 수정 전 영문 심사본과 [영문 편집 원본](../../../docs/paper/v7/english/manuscript.tex) 기준이다. 원문을 인용한 부분은 검색할 수 있게 짧게 남겼다.
- SPT는 예상 처리시간이 가장 짧은 작업을 먼저 고르는 규칙이다. ES는 진화 전략으로 학습한 주 정책이다. ES†는 본선 여유시간 입력을 바꿔 두 정책 경사 방법(GRPO, GSPO)과 비교한 별도 실행이다. †가 붙은 세 실행은 출발 정책을 공유한다.
- 롤아웃은 정책을 주어진 일정에 따라 한 번 실행하는 것이다. 섭동은 신경망 가중치를 조금 바꿔 다른 정책을 만드는 것이다. 우선 수정 7건의 국문 설명도 함께 대조했다.

## 투고 전 우선 수정 7건

### 369　6쪽, 3.4절 204줄 — 선택이 20% 달라진 기준

- 원문 “candidates depart from SPT’s choice in about 20% of decisions”. [예비실험 코드](../../../scripts/v7/policy_level_search.py#L185)는 가중치를 바꾸기 전 모방 정책의 선택을 기준으로 삼았다. 그 정책의 SPT 일치율은 98.1%여서 두 기준을 같은 것으로 쓸 수 없다. 5% 조건도 같은 기준이다.
- 제안 “In a pilot study, we chose the perturbation size so that the perturbations changed about 20% of the pretrained policy’s greedy choices on the validation set.”
- 이어지는 “different schedules mostly agreed”는 “For each mirrored pair, we identified the lower-cost candidate on each schedule. The rankings usually agreed across schedules.”로 쓰면 비교한 대상이 보인다.

### 370　5~6쪽, 3.3~3.5절 192, 214줄 — 본선 여유시간의 정의

- 원문 “the time until a quay crane would become idle”은 계산에 들어가는 두 시간 중 하나만 설명한다. [실제 계산](../../../scripts/v7/ship_margin_feature.py#L49)은 야드 지원 없이 안벽크레인이 작업을 계속할 수 있는 시간에 그 크레인이 같은 선박에서 가장 늦게 끝날 크레인보다 앞서는 시간을 더한다. 상한은 60분이다. 먼저 멈춰도 다른 크레인의 작업이 남아 있으면 선박 완료가 바로 늦어지지 않을 수 있다.
- 제안 “For ES†, GRPO† and GSPO†, vessel slack estimates how long a yard job can be delayed before it delays vessel completion. We add the time until the quay crane would become idle without further yard support to its projected lead over the last crane to finish on the same vessel. We cap the sum at 60 min.”
- 3.3절에서 주 정책의 입력은 “In the main run, vessel slack is the time until planned completion minus the estimated remaining processing time. We clip this value to the interval [−2 h, 2 h].”로 정의하면 두 입력을 구분할 수 있다. [기존 입력과 변경 근거](../../../scripts/v7/ship_margin_feature.py#L3)

### 371　6쪽 3.5절, 8쪽 4.4절 214, 324줄 — 확률비를 자르는 대상

- 원문 “The probability-ratio clipping range bounds how much action probabilities can change in one update.”는 갱신 뒤의 행동 확률에 엄격한 한계가 있다고 읽힌다. [학습 코드](../../../scripts/v7/group_dispatch_objective.py#L62)는 비용이 평균보다 낮을수록 양의 점수를 주고, 확률비가 학습 목표에 기여하는 방식을 제한한다. 실제 확률 변화에 상한을 보장하지 않는다. [Wang 등, 2020](https://proceedings.mlr.press/v115/wang20b.html)과 [GSPO 원 논문 4.1절](https://arxiv.org/html/2507.18071v2#S4.SS1)도 대조했다.
- 3.5절 제안 “Both methods standardize negative rollout costs within each group. GRPO uses a probability ratio for each decision, whereas GSPO uses one length-normalized probability ratio for the entire rollout.” 길이를 반영한 비율은 [구현](../../../scripts/v7/group_dispatch_objective.py#L89)과 같다.
- 4.4절 제안 “Clipping limits the incentive for large changes in the probability ratio.” 표 3의 0.02는 범위의 폭을 정하는 값이므로 “Clipping parameter ε”로 적거나 기존 머리글에 ε를 붙인다. 0.02는 행동 확률이 최대 2% 변한다는 뜻이 아니다.

### 372　2, 5~6쪽, 서론과 3.2~3.5절 70, 184, 202, 214줄 — 개별 시간과 최종 비용

- 원문 “Turn and handling times are determined only when a schedule is complete”는 식 (1), (2)의 개별 종료 시점과 다르다. 먼저 끝난 트럭과 선박의 시간은 그때 정해진다. 학습에 사용하는 것은 일정별 최종 비용 한 개다.
- 3.2절 제안 “Each truck visit and vessel call has its own completion time. The evolution strategy uses a single weighted cost computed at the end of each rollout.”
- 3.4절은 최대 5일을 더 실행한다고 이미 설명한다. 그 뒤에 “For unfinished visits or calls, we count elapsed time up to the simulation cutoff.”라는 문장을 더한다. [시간 계산](../../../scripts/v7/month_crane_replay.py#L163)과 [순위 계산](../../../scripts/v7/es_training.py#L238)을 대조했다. 실제로 [주 정책](../../../outputs/reports/yr332_es_training/runs/9975163-g07-d08-p.json)과 [비교용 정책](../../../outputs/reports/yr332_ship_margin_es/runs/9975163-g07-d15-p.json) 학습 중 각각 미완료 실행이 있었다. 30일 시험 결과와는 별개다.
- 그림 5 “one cost C per completed rollout” → “one cost C per rollout”. 서론의 “a decision affects turn and handling times only after queues interact for hours or days” → “a single decision can affect subsequent jobs for hours or days”. 영향이 오래간다는 뜻을 살린다.

### 373　4, 7쪽, 식 (1)과 3.6절 136~140, 238줄 — 출구 이동과 판정

- 식 (1)은 입구부터 마지막 야드 작업 **완료**까지다. [확증 평가](../../../scripts/v7/confirmation_judgment.py#L157)의 일별 판정은 출구 이동까지 포함한다. 원문 “exit travel time is the same under every policy, so both criteria give the same verdicts”는 차이와 비율을 섞는다. 양쪽에 같은 시간을 더해도 어느 쪽이 짧은지는 같지만, 세 배를 넘는지는 바뀔 수 있다.
- 저장된 [일별 기록](../../../outputs/reports/yr332_confirmation/runs/)을 두 종료점과 두 평가 구간으로 재집계했다. A, B, C에서 주 정책이 더 빨랐던 날은 각각 28, 23, 25일로 같았고 세 배 초과 여부도 같았다. 이 결과를 직접 확인한 사실로 적는다.
- 제안 “The pre-specified daily comparisons included travel to the exit gate. In scenarios A–C, using the endpoint in Eq. (1) gave the same results for both the count of qualifying days and the stopping rule.” 평가일은 “The primary comparison yielded the same verdicts for the pre-specified window (days 2–29) and the window used in the analysis (days 3–30).”로 구체화한다.

### 374　8쪽, 4.2절 296줄 — 블록 포화 시점과 트럭 시간

- 원문 “surged once block Y17 … filled up”과 “this block never filled”는 정확한 발생 순서와 하루 종일의 상태를 단정한다. [블록 점검 코드](../../../scripts/v7/block_capacity_audit.py#L63)는 자정 재고만 비교한다. [기록](../../../docs/paper/v7/es-manuscript-numbers.json)의 `sampled_arm`에서 10일차에 진입한 트럭의 평균 시간은 이미 SPT의 3배를 넘고, 처음 포화가 관측된 자정은 시작 후 12일이 지난 시점이다. 진입일과 완료일도 달라 이 기록만으로 선후관계를 확정하기 어렵다.
- 제안 “In scenario C, truck time increased sharply under sampling. Midnight inventory records showed that block Y17 reached capacity under sampling and remained below capacity at all recorded midnights under SPT and greedy selection.” 둘의 관계는 관측 범위 안에서 설명한다.

### 375　8~9쪽, 4.4절 324줄과 그림 9 — 실제로 비교한 거리

- 원문 “extended as far as ES† moved”는 정확히 같은 거리에서 비교했다고 읽힌다. [그림 좌표](../../../docs/paper/v7/english/figures/update-distance.tex)와 [수치 기록](../../../docs/paper/v7/es-manuscript-numbers.json)의 `diagnosis`에서 초기 가중치에서 가장 멀리 떨어진 평가점까지의 거리는 GRPO† 8.73, GSPO† 9.34, ES† 9.53이다. 세 방향에서 확인한 가장 먼 지점의 비용은 비교할 수 있다.
- 제안 “We extended the GRPO and GSPO update directions to distances close to that reached by ES†. At the farthest point evaluated in each direction, both methods had higher validation costs than ES†. GRPO also had a higher cost than SPT.” 마지막 문장은 “and that of GRPO above SPT’s”의 긴 생략까지 없앤다.

## 문체와 기술용어 권장안 9건

| 번호 | 쪽과 위치 | 원문과 판단 | 교정 예시 |
|---|---|---|---|
| 376 | 1쪽 초록, 8쪽 4.3절, 10쪽 결론 | “under equal conditions”는 너무 넓다. 공통 조건은 초기 정책, 일정, 갱신에 쓴 실행 횟수다. 학습률과 반복당 갱신 횟수, 예비실험으로 설정을 조정한 기회는 다르다. 일곱 곳의 ES와 세 곳의 ES†도 구분한다. | “In three of these scenarios, we compared methods using the same initial policy, training schedules and rollout budget.” 다음 문장에 SPT 대비 절감률을 명시한다. 아래 초록 예시 참고. |
| 377 | 1쪽 초록, 2쪽 서론, 4쪽 식 (1) | “truck turn and vessel handling times”는 첫 용어를 중간에서 끊는다. [로스앤젤레스항의 정의](https://kentico.portoflosangeles.org/getmedia/6c8d4417-0ee8-442f-bd8c-a5bb6b28b37a/10_Cargo-Marketing_Permanent-Order-TTT-and-DT-Incentives_Tariff-No-4_Transmittal-3#page=2)는 출구까지 포함한다. 이 연구의 측정 구간은 첫 등장 때 밝힌다. | “truck turn time and vessel handling time” / “We measure truck turn time from gate entry to completion of the last yard job.” “ends before the exit travel”은 “excludes travel to the exit gate”로 쓴다. |
| 378 | 1쪽 초록, 2쪽 서론, 4쪽 3.1절 | “Truck waits incur waiting charges”는 같은 말이 연달아 나오고, 기다리면 항상 청구된다고 읽힌다. “follow a fixed order”는 실제 순서가 고정된 것처럼 들린다. | “Truck delays can incur waiting charges, and vessel delays can increase charter costs.” / “Each classical rule uses a fixed priority criterion.” |
| 379 | 2쪽 서론, 5쪽 3.3절 | “trained only on the final cost”는 모방학습 단계까지 한꺼번에 가리킬 수 있다. “changes size at every decision”은 매번 크기가 달라져야 한다는 말이다. | “We examine whether optimizing a pretrained policy using only the final cost of each schedule can reduce weighted cost relative to SPT.” / “The number of feasible job–crane pairs can vary across decisions.” |
| 380 | 5쪽 3.4절 202줄 | “the same three three-day schedules”는 개수와 기간이 겹친 정상 문법이다. 중복 오타로 보고 단어 하나를 지우면 정보가 사라진다. | “For each generation, we select three new schedules from those completed by SPT. All candidates use the same schedules, each covering three days with 7,500 truck visits per day.” |
| 381 | 6쪽 3.5절, 7쪽 3.6절 | ES†가 ES보다 먼저 나오고 방법 설명부터 종전 비교까지 한 문단에 이어진다. “Each iteration ran three schedules 32 times each”는 실행 주체가 어색하다. | “We denote the main evolution strategy run by ES and the variant used for the matched comparison by ES†.” / “Each method used 32 rollouts on each of three schedules per iteration.” 방법, 공통 조건, 종전 비교를 세 문단으로 나눈다. |
| 382 | 7쪽 3.6절, 8쪽 4.2절 | “at least 19 of the 28 evaluation days (two thirds)”는 분수가 정확히 같다고 읽힐 수 있다. “all four policies”는 같은 모델을 두 가지 선택 방식으로 평가했음을 가린다. | “on at least two thirds of the 28 evaluation days (i.e., at least 19 days)” / “All four configurations completed every truck visit and vessel call in scenarios A–C.” |
| 383 | 2쪽 서론, 9쪽 4.4~4.5절, 10쪽 결론 | “the cause”, “We attribute the gap to”, “As a result”는 원인을 분리해 확인했다는 인상을 준다. “uncorrelated”는 보고한 평균 코사인 유사도(두 방향이 얼마나 일치하는지)의 직접적인 이름이 아니다. | “We investigate possible explanations for this gap.” / “The results suggest that difficulty in assigning credit to individual decisions may contribute to the gap.” / “Mean cosine similarity between gradient estimates from different schedules ranged from −0.09 to 0.01.” 4.5절에서는 “In scenarios A–C, most truck time savings came from pickups.”로 바로 시작한다. |
| 384 | 10쪽 결론 364줄 | “trained a Transformer dispatch policy, initialized to imitate SPT, to a lower weighted cost than SPT”는 긴 삽입구와 어색한 동사 연결 때문에 성과가 늦게 나온다. | “We initialized a Transformer dispatch policy by imitating SPT and refined it using an evolution strategy on shared schedules. Across seven synthetic test scenarios, the trained policy reduced weighted cost by 6.07% on average relative to SPT.” |

### 문장 안에서 바로 고칠 수 있는 표현

- 2~3쪽 장비 속도와 시간(92줄)은 숫자와 대상의 순서를 명시한다. “We assumed hoisting speeds of 0.58 m/s under load and 1.17 m/s without a load. Locking and unlocking the spreader take 30 s and 20 s, respectively.”
- 4쪽 시간 가중치(149줄)의 “divided by …, rounded”는 반올림한 대상이 모호하다. “We divided the hourly vessel charter cost (approximately KRW 2.66 million) by the hourly truck waiting charge (KRW 40,000) and rounded the ratio to 67.” 두 금액에 인용은 각각 유지한다.
- 7쪽 “the verdict under the pre-specified criterion was therefore a failed replication”은 “The replication therefore failed to meet the pre-specified criterion.”으로 줄인다. 두 일정에서 모든 정책이 미완료였다는 이유는 앞 문장에 둔다.
- 1쪽과 8쪽의 “raised”, “cut”, “saved”는 문법상 쓸 수 있다. 지표가 여러 개 이어질 때는 “increased vessel handling time”, “reduced truck turn time”, “reduced weighted cost”로 지표를 명시하면 뜻이 더 선명하다.

### 초록 교정 예시

배차 결정이 서로 영향을 주는 문제, 학습 방법, 시험 조건, 트럭과 본선 간 상충관계를 순서대로 적었다. 방법 이름의 약어는 현행 초록처럼 유지했다. 초록만 독립적으로 내보낼 때는 마지막 괄호를 빼고 “the two policy-gradient methods”로 끝내도 된다. 배경을 압축하고 두 실험의 기준을 분명히 하는 안이다.

> At container terminals, yard crane dispatch decisions can affect queues for hours, making individual effects difficult to isolate. Our Transformer scores job–crane pairs and initially imitates the shortest-processing-time (SPT) rule. We then optimize the policy using an evolution strategy that ranks perturbed policies by the weighted cost of truck and vessel time on shared schedules. We tested the policy in seven synthetic scenarios informed by peak periods and traffic volumes at Korean terminals. Relative to SPT, the best of seven classical rules in the development scenario, the policy reduced weighted cost by 6.07% on average. Mean truck turn time from gate entry to completion of the last yard job fell by 11.2 min per visit, while mean vessel handling time rose by 1.25 h per call. In three of these scenarios, we compared methods using the same initial policy, training schedules and rollout budget. A variant of the evolution strategy reduced weighted cost by 5.31–6.05% relative to SPT, compared with a maximum reduction of 1.49% for the two policy-gradient methods (GRPO and GSPO).

공백 기준 173단어다. 기존 초록은 168단어다. 국문판 첫 쪽에서 한글 초록과 이 영문 초록이 각각 10줄로 들어가며 핵심어까지 한 쪽에 맞는다.

## 그림과 표 권장안 7건

| 번호 | 위치 | 판단과 수정안 |
|---|---|---|
| 385 | 3~5쪽 그림 1~4 | 그림 1의 배치와 그림 2의 선 모양, 시간축, 단위는 읽기 좋다. 그림 3은 측정 구간과 제외 구간을 선 굵기로 잘 구분했다. 점 하나가 완료 시점을 뜻하도록 “Last yard job” → “Final yard job ends”, “Quay crane 1 ends” → “Last move by crane 1”로 바꾸고 2번도 맞춘다. 그림 4(a)의 되돌림 화살표에는 여백이 허용되면 “Next decision”을 단다. |
| 386 | 6쪽 그림 5와 표 3 | 그림의 “Exploration in”은 전치사만 둘째 줄에 남는다. “Exploration”으로 줄이면 각 칸의 “Parameter space”와 “Action space”만으로 뜻이 통한다. “Costs standardized within the group”은 “Standardized negative costs”로 바꾸면 비용이 낮을수록 유리한 학습 방향이 보인다. 표 3은 설정값, 그림 5는 방법의 차이를 보여 주므로 둘 다 유지한다. |
| 387 | 7쪽 그림 6 | A–C 상자 바로 아래에서 “2 of 3 held-out scenarios dropped”가 갈라져 A–C 중 둘이 탈락한 것처럼 보인다. “Replication study” 상자 안에서 “3 new scenarios”가 “1 completed (D)”와 “2 incomplete for all policies”로 나뉘게 한다. 사전 기준상 재현 실패라는 본문 설명을 유지한다. |
| 388 | 7~9쪽 그림 7, 9와 표 4, 5 | “Validation cost vs. SPT (%)”는 비율인지 변화율인지 모호하다. 음수는 기준보다 비용이 낮다는 뜻이다. “Change in validation cost from SPT (%)”로 통일한다. 표 5의 “Cost vs. SPT, ES sampled (%)”는 “Cost change vs. SPT, sampled ES (%)”로 바꾸고, 직전 행은 “Days with shorter truck time (greedy ES)”로 구별한다. 표 4 제목은 “Policy results on the development scenario.”처럼 줄이면 “scenario” 한 단어가 두 줄로 나뉘는 현상을 줄일 수 있다. |
| 389 | 8쪽 그림 8과 표 6 | 빈 원과 채운 원으로 두 실행을 구분한 점이 좋다. (a)의 평균과 95% 신뢰구간은 ES만을 요약하며, (b)도 ES만 표시한다. (b)는 “Break-even time weight for ES”로 쓴다. 표 6은 같은 E–G에 두 ES가 있으므로 “Changes from SPT for ES in the method comparison scenarios”처럼 주 정책을 명시한다. 국문판 표 6의 영문 제목에는 이전 표현 “optimizer-comparison”이 남아 있다. |
| 390 | 9쪽 그림 9 | 가로축 0~0.5에 출발점과 두 방법의 16회 학습 지점, ES† 비교점이 몰려 겹친다. 주 그래프의 축은 유지하고 0~0.5 구간을 별도로 확대한다. “After 16 iterations” 원 표시를 유지하고, 이후 늘려 본 지점은 “Extrapolated weights”로 구분한다. ES†의 미평가 구간은 선을 끊으면 실제로 비용이 직선으로 내려간 것처럼 보이지 않는다. |
| 391 | 9쪽 그림 10과 표 7 | 그림 10(a)는 두 종류 작업이 모두 가능했던 결정만 센다. (a)는 “Vessel jobs chosen when both job types are available (%)”, (b), (c)는 “Change in truck turn time (min/visit)”, “Change in completion time (h/call)”로 적고 두 막대 위에 공통으로 “ES − SPT”를 둔다. 개발 시나리오와 A–C가 다르다는 본문 설명은 유지한다. 표 7의 15,000회 조건은 이틀뿐이라 현행 한계 문장이 적절하다. |

## 확인한 범위

- 심사본 13쪽을 이미지로 확인했다. [심사 양식](../../../docs/paper/v7/english/JKICS.cls)의 첫 쪽 분리와 임시 권호 표시, 마지막 쪽 참고문헌 여백은 오탈자에서 제외했다. [투고용 PDF](../../../docs/paper/v7/submission/ES-Yard-Crane-Job-Prioritization.pdf)와 검토 파일의 내용은 바이트 단위로 같다.
- 본문과 그림 10개, 표 7개, 수식 5개의 번호 및 참조, 인용 37개와 [서지 파일](../../../docs/paper/v7/english/references.bib)의 연결을 확인했다. 철자 검사에서 나온 고유명사와 전문용어, 편집 명령과 줄 끝 분철은 원문을 보고 구별했다. 인용 문헌 37편의 주장과 원문 전체를 다시 대조한 검토는 아니다.
- [수치 파일](../../../docs/paper/v7/es-manuscript-numbers.json)에서 7개 시나리오의 평균 변화, 표 2와 표 4~7의 결과, 그림 7~10의 표시값을 대조했다. 가중 비용 −6.07%, 트럭 방문당 −11.2분, 본선 기항당 +1.25시간이 맞다. E–G에 시간 상한을 적용한 집계이며 7개 모두에서 트럭 시간은 줄고 본선 시간은 늘었다. 5.31~6.05%는 ES†의 절감률이다. 두 정책 경사 방법의 최대 절감률은 1.49%이고 GRPO†는 G에서 비용이 0.24% 증가했다. 따라서 두 방법 모두 매번 비용을 절감했다고 쓰지 않는다.
- 제목의 “A Study on”은 기존에 확정한 형식으로 유지할 수 있다. 다만 “Job Prioritization of Container Terminal Yard Cranes”는 우선순위를 매기는 대상이 크레인으로도 읽힐 수 있다. 추후 제목 자체를 다듬는다면 “Learning to Prioritize Yard Crane Jobs at Container Terminals Using an Evolution Strategy”가 더 직접적이다. “yard crane dispatching”, “job–crane pair”, “weighted cost”, “vessel handling time”, “evolution strategy”, “greedy selection”, “rollout”도 현재 맥락에 적합하다. 주요 보완점은 측정 범위, 기준 정책, 결과의 해석이다.

## 원고 반영 결과 (2026-12-22)

사용자 요청 “응 다 수정반영해주면 될꺼같아”에 따라 369~391을 모두 반영했다. 제목 변경은 목록 밖의 선택 사항이어서 확정한 제목과 파일 이름을 유지했다. 아래 쪽수는 수정 후 영문 심사본 기준이다.

- **369~372, 2쪽과 5~6쪽**　섭동으로 선택이 바뀐 비율의 기준을 사전학습 정책으로 명시했다. 주 실행과 비교 실행의 여유시간 계산을 각각 설명했다. 음의 비용을 표준화하는 방향, 결정과 롤아웃 단위 확률비의 차이, 개별 완료와 학습 종료 시점 비용의 차이를 구분했다.
- **373~375, 7~9쪽**　출구 포함 여부와 하루 차이 나는 평가 구간은 저장 기록에서 판정이 같았다고 적었다. Y17 포화는 자정 관측에 한정했다. 세 방법이 도달한 거리가 다르므로 각 방향에서 평가한 가장 먼 지점을 비교했다고 밝혔다.
- **376~384, 초록과 본문**　주 실행의 일곱 시나리오 결과와 세 방법을 따로 비교한 세 시나리오 결과를 분리했다. 학습 조건, 시간 단위, 장비 속도, 67로 반올림한 비율과 19일 기준을 명확히 했다. 3.5절은 방법, 입력, 학습량, 앞선 정책으로 나눴다. 인과관계를 단정하던 문장과 코사인 유사도 해석을 고쳤다.
- **385~389, 그림 3~8과 표 3~6**　완료 시점과 다음 배차 결정, 학습 신호와 재현 실험의 세 시나리오를 표시했다. 그림 7과 9의 축은 기준 대비 변화율로 적었다. 표 5는 탐욕적 선택과 확률적 선택을 두 행으로 구분했다. 그림 8(b)와 표 6에 주 실행 ES를 명시했다. 국문판에서 이전 표현이 남아 있던 표 5, 7과 그림 7의 영문 제목도 맞췄다.
- **390~391, 그림 9와 10**　그림 9에서 가중치 이동거리 0~0.5를 확대했다. 16회 반복 후 지점과 외삽한 지점을 구분하고 실제로 평가하지 않은 ES† 구간의 선을 없앴다. 그림 10에서 두 작업 모두 가능한 때만 집계한 비율과 두 시간 변화의 기준을 밝혔다. 표 7에서 물량이 가장 많은 구간은 이틀뿐이라는 한계를 본문에 유지했다.

### 결과물 검증

- 국문 Word를 원본과 대조한 구조 검사를 통과했다. 문단은 384개에서 387개로 늘었고, 수식 개체와 위첨자 인용 54개, 참고문헌 37편이 유지됐다. 별도 Microsoft Open XML 검사에서도 원본과 동일한 양식 관련 경고 16건 외에 추가 지적은 없었다. Word로 PDF를 만들고 국문과 영문 각 13쪽을 화면으로 확인했다.
- 두 원고의 영문 초록 173단어와 그림 10개 및 표 7개의 영문 제목이 일치한다. 영문 수식 5개와 표의 수치는 수정 전과 같다. 학습이나 실험을 새로 실행하지 않았다. 7개 시나리오 평균 가중 비용 절감률 6.07%와 세 시나리오에서 ES†의 절감률 5.31~6.05%는 그대로다.
- [투고용 PDF](../../../docs/paper/v7/submission/ES-Yard-Crane-Job-Prioritization.pdf)와 [원본 묶음](../../../docs/paper/v7/submission/ES-Yard-Crane-Job-Prioritization.zip)은 각각 제목으로 저장한 파일과 바이트 단위로 같다. 묶음 안 20개 파일만 별도 폴더에 풀어 다시 조판했다. 저장된 PDF와 13쪽의 글자 및 60dpi 화면이 모두 같았다. 단 너비를 넘는 곳과 미해결 인용 또는 참조가 없고 PDF 저자 칸과 개인 작업 경로가 비어 있음을 확인했다.

<a id="392"></a>
## 392 · 국문과 영문 목차 확정 및 책갈피 대조 (2026-12-23)

- 사용자 선택에 따라 [12월 16일 목차](YR-332-cq-fix-list-5.md)에서 이후 바뀐 두 곳은 12월 18일 문구를 유지했다. [3.3절](YR-332-cq-fix-list-15.md)은 ‘트랜스포머 정책과 모방학습’(Transformer Policy and Imitation Learning), [4.5절](YR-332-cq-fix-list-16.md)은 ‘배차 우선순위와 트럭 및 본선 간 상충관계’(Dispatch Priorities and the Truck–Vessel Trade-off)다. 두 판 모두 5개 장과 15개 절의 순서와 제목을 대조했다.
- 영문 2.2절, 3.5절, 4.5절은 마지막 단어만 다음 줄로 넘어가지 않도록 줄을 나눴다. 조판 전후 본문과 책갈피 문구가 같고, 화면이 바뀐 쪽은 세 제목이 있는 3쪽, 6쪽, 9쪽뿐이다. 투고 원본 20개 파일만 풀어 새로 조판한 결과와 투고용 PDF의 13쪽을 대조했다. 글자와 화면이 일치했다.
- 국문 Word에서는 장과 절의 두 스타일에 개요 수준을 지정했다. 문단 387개의 본문과 나머지 파일 구성은 그대로다. Word에서 13쪽으로 열렸으나 PDF 내보내기가 끝나지 않아 기존 Word 출력본에 해당 제목으로 이동하는 책갈피 20개를 추가했다. 각 책갈피의 제목과 위치를 확인했고 13쪽의 글자와 100dpi 화면이 수정 전과 일치했다.
