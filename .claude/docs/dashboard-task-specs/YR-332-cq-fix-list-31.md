# 국문과 영문 원고 수정 목록 31 — 표현과 용어 교정 477~507번

2026-12-27 | [논문 보강 명세](YR-332-cq-paper-strengthening.md) | [이전 수정 목록](YR-332-cq-fix-list-30.md) | [작성 지침](../../rules/thesis-writing-harness.md)

사용자가 승인한 477~504번 28건과 별도로 검토한 영문 표현 3건을 두 판에 반영했다. 영문 추가 교정에는 505~507번을 부여했다. 표에는 해당 구절을 발췌하고 수식과 문헌 번호는 본문에서 보이는 형태로 표시했다.

- [국문 편집 원본](<../../../docs/paper/v7/korean/컨테이너 터미널 야드크레인의 작업 우선순위 결정을 위한 진화 전략 기반 정책 학습 연구.docx>)과 [국문 PDF](<../../../docs/paper/v7/korean/컨테이너 터미널 야드크레인의 작업 우선순위 결정을 위한 진화 전략 기반 정책 학습 연구.pdf>)
- [영문 편집 원본](../../../docs/paper/v7/english/manuscript.tex)과 [영문 PDF](<../../../docs/paper/v7/english/A Study on Evolution-Strategy-Based Policy Learning for Job Prioritization of Container Terminal Yard Cranes.pdf>)
- [영문 투고용 PDF](../../../docs/paper/v7/submission/ES-Yard-Crane-Job-Prioritization.pdf)와 [투고용 원본 묶음](../../../docs/paper/v7/submission/ES-Yard-Crane-Job-Prioritization.zip)

## 초록, 서론과 모형 설명

| 번호 | 위치 | 국문 교정 전 | 국문 반영 | 영문 반영 |
|---|---|---|---|---|
| 477 | 초록 | 같은 일정에서 트럭과 본선 시간의 가중 비용으로 후보 정책의 순위를 정하는 진화 전략을 적용한다. | 동일한 작업 일정에서 트럭 턴타임과 본선 작업시간의 가중 비용을 기준으로 후보 정책의 순위를 정하는 진화 전략을 적용한다. | After pretraining the policy to imitate the shortest-processing-time (SPT) rule, we apply an evolution strategy that ranks candidates by the weighted cost of truck turn time and vessel handling time on shared schedules. |
| 478 | 초록 | 합성 시나리오 중 작업을 완료한 경우를 분석하였다. | 합성 시나리오에서 전체 작업이 완료된 시뮬레이션 결과를 분석하였다. | We analyzed runs that completed all jobs in synthetic scenarios based on traffic volumes and peak hours at Korean terminals. |
| 479 | 초록/결론 | 이 중 3개 시나리오에서 초기 정책, 학습 일정과 반복당 정책 갱신에 사용한 롤아웃 수를 맞춰 최적화 방법을 비교하였다.<br>초기 정책, 학습 일정 및 반복당 정책 갱신에 사용한 롤아웃 수를 맞춰 비교한 결과, | 이 중 3개 시나리오에서 초기 정책, 학습 일정 및 반복당 정책 갱신에 사용한 롤아웃 수를 동일하게 설정하여 최적화 방법을 비교하였다.<br>초기 정책, 학습 일정 및 반복당 정책 갱신에 사용한 롤아웃 수를 동일하게 설정하여 비교한 결과, | In three of these scenarios, we compared methods using the same initial policy, training schedules and number of rollouts per iteration for policy updates.<br>With the same initial policy, training schedules and number of rollouts per iteration for policy updates, ES† reduced weighted cost more than GRPO and GSPO. |
| 480 | 서론 | 강화학습에서는 각 배차 결정이 최종 결과에 얼마나 기여했는지 추정한다. 이를 신용 할당(credit assignment)이라 한다. | 강화학습에서 개별 행동이 최종 결과에 기여한 정도를 추정하는 과정을 신용 할당(credit assignment)이라 한다. | In reinforcement learning, credit assignment is the process of estimating how much each action contributes to the final outcome. |
| 481 | 서론 | 한 번의 배차 결정은 대기열을 통해 이후 작업에 수 시간에서 며칠간 영향을 미칠 수 있다 | 개별 배차 결정에 따른 대기열의 변화는 이후 작업에 수 시간에서 수일간 영향을 미칠 수 있다 | Changes in queues caused by a single dispatch decision can affect subsequent jobs for hours or days |
| 482 | 서론 | 여기서 일정은 정해진 기간의 트럭 방문, 본선 기항, 초기 야드 재고를 뜻한다. | 본 연구에서는 일정 기간의 트럭 방문 정보, 본선 기항 정보 및 초기 야드 재고로 구성된 입력을 작업 일정으로 정의한다. | We define a schedule as the simulation input specifying truck visits, vessel calls and initial yard inventory for a given period. |
| 483 | 2.1 | 외부 트럭과 야드 트랙터는 각 베이 측면의 0열에서 야드크레인과 컨테이너를 인계한다. | 외부 트럭과 야드 트랙터는 각 베이 측면의 0열에서 야드크레인으로부터 컨테이너를 인수하거나 야드크레인에 인계한다. | In row 0 beside each bay, external trucks and yard tractors either receive containers from yard cranes or transfer containers to them. |
| 484 | 2.1 | 스프레더 체결에는 30초, 해제에는 20초가 걸린다. | 스프레더의 체결시간과 해제시간은 각각 30초와 20초로 설정한다. | We set spreader locking and unlocking times to 30 and 20 s, respectively. |
| 485 | 2.1 | 대상 컨테이너 위의 컨테이너는 블록 안에서 재취급한다. | 작업 대상 컨테이너의 상부에 적재된 컨테이너는 동일 블록 내에서 재취급한다. | Cranes relocate containers stacked above the target container within the same block and wait in place when idle. |
| 486 | 2.1 | 트럭은 표본추출한 시각에 게이트 대기 없이 진입하며 블록에서 출구까지 평균 5.0분이 걸린다. | 트럭은 표본추출한 시각에 게이트 대기 없이 진입한다. 야드 블록에서 출구 게이트까지의 평균 이동시간은 5.0분이다. | Mean travel time from the yard block to the exit gate is 5.0 min. |
| 487 | 2.2 | 시간대별 물량이 공개되지 않아 균등 배분 비율과 저녁 집중 시간대는 가정한다. | 시간대별 물량 자료의 제약으로 균등 배분 비율과 저녁 집중 시간대에는 가정값을 적용한다. | Because hourly volumes were unavailable, we use assumed values for the uniform share of arrivals and the timing of the evening peak. |
| 488 | 2.2 | 모형의 일평균 양적하 예정 건수는 장비 제원을 참고한 터미널의 일평균 처리 건수보다 적었다 | 시뮬레이션의 일평균 양적하 예정 건수는 장비 제원의 기준으로 삼은 터미널의 일평균 처리 실적보다 적었다 | The mean number of planned moves per day in the simulation was lower than the mean daily throughput of the terminal used as the reference for equipment specifications |
| 489 | 2.2 | 모형은 수입, 수출, 공컨테이너를 한 종류로 취급한다. | 본 모형에서는 수입 컨테이너, 수출 컨테이너 및 공컨테이너에 동일한 처리 방식을 적용한다. | The model applies the same handling procedures to import, export and empty containers. |
| 490 | 2.4 | 일별 비교에서도 SPT는 전 평가일에 걸쳐 가장 짧은 평균 트럭 턴타임을 기록하였다. | 일별 평균 트럭 턴타임 역시 모든 평가일에서 SPT 적용 시 가장 짧았다. | SPT yielded the shortest mean truck turn time and vessel handling time. It also minimized daily mean truck turn time among the rules on every evaluation day. |

## 정책 학습과 평가 기준

| 번호 | 위치 | 국문 교정 전 | 국문 반영 | 영문 반영 |
|---|---|---|---|---|
| 491 | 3.3 | 상태 s의 각 선택 단계에 남은 배정 가능한 조합의 집합을 ℱ(s), 가중치 θ인 신경망이 조합 a에 부여한 점수를 fθ(s,a)라 한다. | 상태 s에서 현재 배정 가능한 작업–크레인 조합의 집합을 ℱ(s)로 정의한다. 가중치 θ를 갖는 정책 신경망은 각 조합 a에 대한 우선순위 점수 fθ(s,a)를 산출한다. | Let ℱ(s) denote the set of job–crane pairs currently feasible in state s. The policy network with weights θ computes a priority score fθ(s,a) for each pair a. The policy selects a pair with the highest score |
| 492 | 3.3 | 입력 길이를 맞추기 위해 추가한 자리는 마스크로 제외하고, 입력 순서가 점수에 영향을 주지 않도록 위치 인코딩을 생략한다. | 입력 길이를 맞추기 위해 추가한 패딩 영역에는 마스킹을 적용한다. 각 조합의 점수가 입력 순서에 영향을 받지 않도록 위치 인코딩을 생략한다. | We mask the padding used to equalize input lengths. We omit positional encoding so that reordering the input pairs leaves each pair's score unchanged. |
| 493 | 3.3 | 앞선 PPO 신경망을 초기값으로 사용하여 SPT 결정 336,184건의 평균 음의 로그우도를 최소화한다. | PPO로 학습한 신경망의 가중치를 초기값으로 설정하고, SPT의 배차 결정 336,184건에 대한 평균 음의 로그우도를 최소화한다. | We initialize the network with weights learned by PPO and minimize the mean negative log-likelihood of 336,184 SPT dispatch decisions. |
| 494 | 3.4 | 진화 전략의 주 실험을 ES로 표기한다(그림 4). | 그림 4는 진화 전략을 이용한 배차 정책의 학습 절차를 나타낸다. 이하 진화 전략의 주 실험을 ES로 표기한다. | Figure 4 illustrates how we train the dispatch policy using an evolution strategy. We denote the main run by ES. |
| 495 | 3.4 | 두 일정에서 대칭 쌍 중 동일한 후보의 비용이 더 낮은 비율을 순위 일치율로 정의한다. | 대칭을 이루는 두 후보 정책의 비용 순위가 두 작업 일정에서 일치하는 비율을 순위 일치율로 정의한다. 섭동 크기별로 작업 일정 3개를 두 개씩 짝지어 3쌍을 구성하고, 각 쌍에서 섭동 방향 16개를 비교하였다(총 48회). | For each perturbation size, we compared 16 mirrored candidate pairs across all three pairings of the three schedules (48 comparisons). Pairwise rank agreement is the proportion of comparisons in which the same candidate has the lower cost on both schedules. |
| 496 | 3.5 | 그림과 표에서 †로 표시한 세 실행은 초기 정책과 학습 일정을 공유한다. | 최적화 방법을 비교하기 위해 동일한 초기 정책과 학습 일정을 적용한 실험을 표와 그림에서 †로 표기한다. | In tables and figures, † identifies the runs that share the same initial policy and training schedules for the method comparison. |
| 497 | 3.6 | 대기열이 다음 날까지 이어지므로 기준을 충족한 일수만 집계한다.<br>실행 종료 후 일평균 트럭 턴타임이 하루라도 같은 날 SPT 적용 시의 3배를 초과하면 해당 실행을 실패로 판정한다. | 대기열의 이월로 인해 일별 관측값 간의 독립성을 가정하기 어려우므로 평가 기준을 충족한 일수를 집계한다.<br>실행 종료 후 평가일 중 하루라도 일평균 트럭 턴타임이 같은 날 SPT 적용 시의 3배를 초과하면 해당 실행을 실패로 판정한다. | Because queues carry over from one day to the next, we count qualifying days without assuming that daily observations are independent.<br>After each run, we classify it as a failure if the mean truck turn time on any evaluation day exceeds three times the corresponding mean under SPT. |

## 실험 결과와 결론

| 번호 | 위치 | 국문 교정 전 | 국문 반영 | 영문 반영 |
|---|---|---|---|---|
| 498 | 4.1 | 고정된 3일 검증 일정 두 개의 비용을 4회 반복마다 합산하여 비교한다. | 학습 과정에서 4회 반복 간격으로 두 개의 고정된 3일 검증 일정에 대한 가중 비용을 합산하여 정책의 성능을 평가한다. | Every four training iterations, we evaluate the policy by summing the weighted costs of two fixed three-day validation schedules. |
| 499 | 4.2 | 작업을 완료한 각 시험 시나리오를 하나의 대응 관측으로 두고[36] SPT 대비 가중 비용 절감률을 시나리오별로 구한 뒤 산술평균한다. | 각 시험 시나리오에서 ES와 SPT의 결과를 대응시켜 가중 비용 절감률을 산출한다[36]. 평균 절감률은 시나리오별 절감률의 산술평균으로 정의한다. | For each completed test scenario, we pair the ES and SPT results to calculate the percentage reduction in weighted cost relative to SPT [36]. We report the arithmetic mean of these reductions. |
| 500 | 4.2 | 평균 절감률은 6.07%였으며 대응표본 t 분포에 따른 95% 신뢰구간은 5.38~6.75%였다. | 평균 가중 비용 절감률은 6.07%였으며, 시나리오별 절감률에 대해 t분포를 이용하여 산출한 95% 신뢰구간은 5.38~6.75%였다. | The mean reduction was 6.07%. The 95% confidence interval for the mean, calculated from the scenario-level reductions using the t-distribution, was 5.38–6.75%. Removing the caps in E–G increased the mean reduction to 6.29%. |
| 501 | 4.4 | 해당 결정부터 마지막으로 영향을 받은 작업의 완료까지 경과한 시간의 중앙값은 32.14시간이었다. | 배차 결정을 변경한 시점부터 작업 시각이 달라진 트럭 중 마지막 트럭의 작업이 완료될 때까지 경과한 시간의 중앙값은 32.14시간이었다. | The median elapsed time from the modified dispatch decision to the completion of the last affected truck job was 32.14 h. |
| 502 | 4.5 | 일일 물량이 많은 날에도 학습 정책은 트럭 작업을 더 자주 선택하였다. | 일일 트럭 방문량이 증가할수록 학습 정책의 트럭 작업 선택 비율이 증가하였다. | The proportion of truck jobs selected by ES increased with daily truck volume. |
| 503 | 4.5/그림 8 | 학습 정책을 고정하고 식 (3)의 시간 가중치만 바꾸어 비용을 다시 계산하였다. 본선 작업시간이 1분 늘어날 때 절약한 트럭 시간인 손익분기 시간 가중치는 208~585였다(그림 8(b), E~G는 상한 적용). 손익분기 시간 가중치의 최솟값인 208은 학습에 사용한 시간 가중치의 약 3배이다. 시간 가중치가 208 미만일 때 모든 시험 시나리오에서 ES의 가중 비용이 SPT보다 낮았다.<br>그림 8. 가중 비용 변화율과 손익분기 시간 가중치. | 학습 정책을 고정하고 식 (3)의 시간 가중치만 바꾸어 가중 비용을 다시 계산하였다. ES와 SPT의 가중 비용이 같아지는 시간 가중치를 임계값으로 정의한다. 두 시간을 분 단위로 환산한 뒤 SPT 대비 트럭 턴타임 총감소량을 본선 작업시간 총증가량으로 나누어 임계값을 산출하였다. 시나리오별 임계값은 208~585였다(그림 8(b), E~G는 상한 적용). 최솟값인 208은 학습에 사용한 시간 가중치의 약 3배이다. 시간 가중치가 208 미만일 때 모든 시험 시나리오에서 ES의 가중 비용이 SPT보다 낮았다.<br>그림 8. 가중 비용 변화율과 시간 가중치의 임계값. | We varied the time weight in Eq. (3) with the policy fixed. The time weight threshold is the value at which ES and SPT yield equal weighted costs. We divided the reduction in total truck turn time by the increase in total vessel handling time relative to SPT, both in minutes. Thresholds ranged from 208 to 585 (Fig. 8(b), with caps in E–G). The minimum was approximately three times the time weight used during training. Below 208, ES yielded a lower weighted cost than SPT in every test scenario.<br>Percentage change in weighted cost and time weight threshold. |
| 504 | 결론 | 주 분석은 한 번 학습한 정책을 대상으로 수행하였으며 재현 실험의 두 시나리오에서 미완료 작업이 발생하였다. 두 정책 경사 방법은 한 번씩만 학습하였고 방법별 설정 조정 기회에도 차이가 있었다. | 본 연구의 주 분석은 단일 학습 결과를 기반으로 수행하였다. 재현 실험에서는 두 시나리오에서 작업이 완료되지 않아 재현성 검증에 한계가 있었다. 또한 GRPO와 GSPO는 각각 한 차례 학습하였으며, 최적화 방법별 매개변수 조정 기회의 차이가 비교 결과에 영향을 미쳤을 수 있다. | The primary analysis compared a policy from a single training run with SPT. Unfinished jobs in two replication scenarios limited our ability to assess reproducibility. We trained GRPO and GSPO once each, and differences in opportunities to tune hyperparameters may have affected the comparison. |

## 추가 영문 교정과 대응 국문

| 번호 | 위치 | 국문 교정 전 | 국문 반영 | 영문 반영 |
|---|---|---|---|---|
| 505 | 3.5 | 두 정책 경사 방법은 일정별 평균 비용에서 각 롤아웃 비용을 뺀 뒤 표준편차로 나누어 상대 성능 점수를 구한다. 비용이 모두 같으면 점수는 0이다. | GRPO와 GSPO에서는 일정별 평균 비용에서 각 롤아웃의 비용을 뺀 뒤 해당 일정의 비용 표준편차로 나누어 상대 성능 점수를 구한다. 같은 일정에서 비용이 모두 같으면 점수는 0이다. | For GRPO and GSPO, we compute a relative score for each rollout by subtracting its cost from the mean cost for that schedule and dividing by the standard deviation of costs on the same schedule. If all costs on a schedule are equal, each rollout receives a score of zero. |
| 506 | 4.4 | 이러한 차이에는 개별 결정에 대한 신용 할당의 어려움이 영향을 미쳤을 수 있다. | 이러한 성능 차이는 부분적으로 개별 배차 결정에 대한 신용 할당의 어려움에서 비롯되었을 수 있다. | The observed performance differences may be partly attributable to difficulties in credit assignment. |
| 507 | 결론 | A~C에서 트럭 턴타임 단축 효과는 주로 반출 작업에서 나타났고, 비용 절감 폭은 물량이 많은 날에 컸다. | 시나리오 A~C에서 트럭 턴타임 단축 효과는 주로 반출 작업에서 나타났다. 가중 비용 절감 폭은 일일 트럭 방문량이 많은 날에 더 컸다. | In scenarios A–C, reductions in truck turn time were primarily associated with pickup operations, while weighted cost savings were greater on days with higher truck volumes. |

## 교정 근거와 검증 결과

- 492번에서 패딩에 대한 마스킹과 입력 순서가 각 조합의 점수에 영향을 미치지 않도록 위치 인코딩을 생략한 이유를 구분했다. 495번은 작업 일정 3개로 구성한 3쌍에 각각 섭동 방향 16개를 적용해 총 48회 비교한 절차를 명시했다.
- 501번의 32.14시간은 [배차 결정 변경의 영향 분석](../../../scripts/v7/effect_duration.py#L35)에서 작업 시각이 달라진 마지막 트럭의 작업 완료까지 경과한 시간의 중앙값이다. 502번은 일일 트럭 방문량별 선택 비율과 대조했다.
- 503번에서 4.5절, 그림 8의 제목 및 (b)의 표기를 ‘시간 가중치의 임계값’과 ‘time weight threshold’로 통일했다. 학습 정책을 고정한 상태에서 진화 전략으로 학습한 정책(ES)과 최단 처리시간 우선 규칙(SPT)의 가중 비용이 같아지는 값이다. [계산식](../../../scripts/paper/v7_es_manuscript_numbers.py#L328)에 따라 두 시간의 총변화량을 분으로 환산한다. 시나리오 E~G에 상한을 적용한 임계값 범위는 반올림하면 208~585이다. 학습에 사용한 시간 가중치는 67이다.
- 505~507번에서는 비용을 표준화하는 방향, 성능 차이의 가능한 원인, 트럭 턴타임과 가중 비용의 변화가 각각 어떤 조건에서 나타나는지 명시했다. [원고 수치](../../../docs/paper/v7/es-manuscript-numbers.json)와 대조했으며 학습이나 시뮬레이션을 새로 수행하지 않았다.
- 국문과 영문의 영문 초록, 도표의 영문 제목 17개, 인용 53곳의 순서가 일치했다. 절 제목과 식 (1)~(5), 참고문헌 37편과 DOI는 유지했다. 국문 수식 개체 29개를 원본과 대조했다. Word 문서 구조 검사에서 원본과 동일한 경고 16건을 확인했고 새 경고는 없었다.
- 국문 13쪽과 영문 12쪽의 조판을 확인했다. 국문은 첫 쪽 영문 초록이 10줄이며 그림 6과 9를 해당 설명 가까이로 옮겼다. 각 PDF의 책갈피는 20개다. 영문에 단 너비 초과나 미해결 참조가 없었다. 투고용 압축 파일의 원본 20개로 독립 조판한 영문 12쪽의 글자와 96dpi 화면이 배포본과 일치했다. 영문 PDF와 압축 파일은 각각 투고용 사본과 일치했다.
