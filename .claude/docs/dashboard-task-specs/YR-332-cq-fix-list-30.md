# 국문과 영문 원고 수정 목록 30 — 학술 문체 교정 445~476번

2026-12-24 | [논문 보강 명세](YR-332-cq-paper-strengthening.md) | [이전 수정 목록](YR-332-cq-fix-list-29.md) | [작성 지침](../../rules/thesis-writing-harness.md#학술-문체와-비교-기준)

사용자가 승인한 32건을 두 판에 반영했다. 445~462번은 국문 표현 18건, 463~466번은 문장 구성 4건, 467~476번은 영문 표현 10건이다. 같은 문장을 다룬 국문과 영문 항목은 아래 교정표에서 서로 연결했다. 인용 번호와 수식은 그대로 두었으며 표에는 교정에 해당하는 구절만 제시한다.

- [국문 편집 원본](<../../../docs/paper/v7/korean/컨테이너 터미널 야드크레인의 작업 우선순위 결정을 위한 진화 전략 기반 정책 학습 연구.docx>)과 [국문 PDF](<../../../docs/paper/v7/korean/컨테이너 터미널 야드크레인의 작업 우선순위 결정을 위한 진화 전략 기반 정책 학습 연구.pdf>)
- [영문 편집 원본](../../../docs/paper/v7/english/manuscript.tex)과 [영문 PDF](<../../../docs/paper/v7/english/A Study on Evolution-Strategy-Based Policy Learning for Job Prioritization of Container Terminal Yard Cranes.pdf>)
- [영문 투고용 PDF](../../../docs/paper/v7/submission/ES-Yard-Crane-Job-Prioritization.pdf)와 [투고용 원본 묶음](../../../docs/paper/v7/submission/ES-Yard-Crane-Job-Prioritization.zip)

## 국문 표현과 영문 대조 18건

| 번호 | 위치 | 국문 교정 전 | 국문 반영 | 대응 영문 |
|---|---|---|---|---|
| 445 | 2.2 | 본문과 표에서 출처를 밝히지 않은 값은 가정값이다. | 별도의 출처를 명시하지 않은 매개변수는 모형의 가정에 따라 설정한다. | 467번과 같은 문장 |
| 446 | 2.2 | 하루 트럭 방문량이 5,000회를 초과하는 조건은 혼잡 상황을 모의한다. | 일일 트럭 방문량이 5,000회를 초과하는 시나리오에서는 혼잡 상황을 모의한다. | We model congestion in scenarios with more than 5,000 truck visits per day. To isolate the effect of volume, we hold hourly arrival shares and crane capacity constant |
| 447 | 2.4 | 본선 우선 규칙은 SPT보다 본선 시간이 길었고 트럭 시간은 두 배를 넘었다. | 본선 우선 규칙을 적용한 경우 SPT 적용 시보다 평균 본선 작업시간이 길었으며 평균 트럭 턴타임은 SPT 적용 시의 2배를 초과하였다. | Relative to SPT, both vessel-first rules increased mean vessel handling time and more than doubled mean truck turn time. |
| 448 | 2.4 | 차이는 물량이 많은 날에 가장 컸다. | 규칙 간 성능 차이는 일일 트럭 물량이 많은 조건에서 가장 크게 나타났다. | 468번과 같은 문장 |
| 449 | 3.2 | 배차 결정이 대기열에 미치는 장기 영향을 반영하기 위해 한 정책으로 한 일정을 실행하는 롤아웃(rollout)의 최종 가중 비용으로 정책을 평가한다. | 특정 정책을 적용하여 하나의 작업 일정을 모의하는 과정을 롤아웃(rollout)이라 한다. 배차 결정이 대기열에 미치는 장기 영향을 반영하기 위해 롤아웃의 최종 가중 비용으로 정책을 평가한다. | A rollout simulates one schedule under a given policy. To account for the delayed effects of dispatch decisions on queues, we evaluate each policy using the final weighted cost of the rollout. |
| 450 | 3.3 | 본 연구의 사전학습 정답은 SPT가 선택한 조합 aₛₚₜ(s)이다. | 사전학습의 목표값으로 SPT가 선택한 작업–크레인 조합 aₛₚₜ(s)를 사용한다. | We use the job–crane pair selected by SPT, aₛₚₜ(s), as the pretraining target. |
| 451 | 3.4 | 각 벡터에 섭동 크기를 곱한 뒤 현재 가중치에 더하고 빼서 대칭 쌍을 이루는 후보 정책 32개를 구성한다. | 각 방향 벡터에 섭동 크기를 곱하고 현재 가중치에 양방향 섭동을 적용하여 대칭 쌍을 이루는 후보 정책 32개를 구성한다. | We perturb the current weights by ±σεₖ in each direction to generate 32 candidate policies in mirrored pairs. |
| 452 | 3.4 | 혼잡한 일정이 합산 비용을 좌우할 수 있다. | 혼잡도가 높은 일정은 합산 비용에 상대적으로 큰 영향을 미칠 수 있다. | although schedules with high congestion may have a disproportionate effect on the summed cost. |
| 453 | 3.4 | 롤아웃을 16개씩 병렬로 실행하여 학습에 13.5시간이 걸렸다. | 롤아웃을 16개씩 병렬로 실행하였으며 총 학습시간은 13.5시간이었다. | Total training time was 13.5 h with 16 parallel rollouts. |
| 454 | 3.4 | 최고 순위에 0.5, 최저 순위에 −0.5를 부여하고 사이를 균등하게 나누며 동점은 평균 순위로 처리한다. | 순위 점수는 최저 순위 −0.5에서 최고 순위 0.5까지 등간격으로 부여하며 동점은 평균 순위로 처리한다. | We assign evenly spaced scores from −0.5 for the lowest rank to 0.5 for the highest and use average ranks for ties. |
| 455 | 3.5 | 본선 여유시간은 본선 작업 완료를 늦추지 않고 야드 작업을 미룰 수 있는 시간이다. | 본선 여유시간은 본선 작업 완료 시각에 영향을 미치지 않는 범위에서 야드 작업을 지연할 수 있는 시간으로 정의한다. | For these methods, we define vessel slack as the time by which a yard job can be delayed without affecting vessel completion time. |
| 456 | 3.6 | 실행 후 일평균 트럭 턴타임이 같은 날 SPT의 3배를 초과한 날이 있으면 실패로 판정한다. | 실행 종료 후 일평균 트럭 턴타임이 하루라도 같은 날 SPT 적용 시의 3배를 초과하면 해당 실행을 실패로 판정한다. | 470번과 같은 문장 |
| 457 | 4.2 | 시나리오별 평균 시간 차이를 같은 비중으로 평균하면 트럭 턴타임은 방문당 11.2분 감소하고 본선 작업시간은 기항당 1.25시간 증가하였다 | 시나리오별 평균 시간 차이의 산술평균을 산출한 결과, 트럭 턴타임은 방문당 11.2분 감소하였고 본선 작업시간은 기항당 1.25시간 증가하였다 | Averaging the within-scenario mean differences with equal weights, we found that truck turn time decreased by 11.2 min per visit and vessel handling time increased by 1.25 h per call |
| 458 | 4.4 | ES† 방향으로 두 방법이 도달한 거리만큼 이동했을 때 검증 비용은 초기 정책과 비슷하였다. | ES†의 갱신 방향은 유지하고 가중치 변화량을 GRPO와 GSPO의 변화량에 각각 맞추었을 때, 검증 비용은 초기 정책과 유사하였다. | 474번과 같은 문장 |
| 459 | 4.4 | 작은 신호를 누적하는 데 도움이 될 수 있다. | 미약한 학습 신호를 누적하는 데 기여할 수 있다. | Large updates based on policy rankings may contribute to the accumulation of weak learning signals, given the consistency of pairwise rankings across schedules |
| 460 | 4.5 | 개발 시나리오의 배차 결정 중 약 3분의 1에서 본선과 트럭 작업을 함께 선택할 수 있었다. | 개발 시나리오의 배차 결정 중 약 3분의 1에서 본선 작업과 트럭 작업 중 하나를 선택할 수 있었다. | In approximately one-third of dispatch decisions in the development scenario, the policy could choose between a vessel job and a truck job. |
| 461 | 4.5 | 방문량이 많을수록 가중 비용 절감률이 높았으며 방문량이 가장 낮은 두 집단에서는 절감 폭이 작았다. | 일일 트럭 방문량이 많을수록 가중 비용 절감률이 높았으며 트럭 방문량이 가장 낮은 두 집단에서는 비용 절감률이 상대적으로 낮았다. | Percentage savings in weighted cost increased with daily truck volume and were relatively low in the two lowest-volume groups. |
| 462 | 결론 | C의 결과는 시험 조건에서 탐욕적 선택의 사용을 뒷받침한다. | 시나리오 C의 실험 결과는 해당 조건에서 탐욕적 선택의 적용이 적절함을 시사한다. | The results for scenario C suggest that greedy selection is appropriate under the conditions tested. |

## 문장 구성과 해석 4건

| 번호 | 위치 | 국문 교정 전 | 국문 반영 | 대응 영문 |
|---|---|---|---|---|
| 463 | 3.4 | 두 일정에서 대칭 쌍 중 같은 후보의 비용이 더 낮았던 비율은 48회 중 40회(83.3%)였다. 선택 변경 비율이 약 5%인 조건에서는 48회 중 22회(45.8%)였다. | 두 일정에서 대칭 쌍 중 동일한 후보의 비용이 더 낮은 비율을 순위 일치율로 정의한다. 배차 선택 변경률이 약 20%인 조건에서 순위 일치율은 83.3%(40/48)였으며, 약 5%인 조건에서는 45.8%(22/48)였다. | We define pairwise rank agreement as the proportion of comparisons in which the same member of a mirrored pair incurred the lower cost on both schedules. Agreement was 83.3% (40/48) when approximately 20% of decisions changed and 45.8% (22/48) when approximately 5% changed. |
| 464 | 4.4 | 모방 정책에서 출발한 PPO에서 기준선과 신용 할당 구간에 따른 일정 간 기울기 추정치의 평균 코사인 유사도는 −0.09~0.01이었다. | 모방 정책을 초기 정책으로 설정한 PPO 실험에서 일정 간 기울기 추정치의 평균 코사인 유사도는 기준선과 신용 할당 구간에 따라 −0.09~0.01의 범위를 보였다. | When PPO was initialized with the imitation policy, the mean cosine similarity between gradient estimates across schedules ranged from −0.09 to 0.01, depending on the baseline and credit assignment window. |
| 465 | 4.5 | 다만 하루 15,000회 조건은 관측일이 이틀에 그쳐 해석에 주의가 필요하다. | 일일 트럭 방문량이 15,000회인 조건의 관측 기간은 2일로, 해당 조건의 성능을 일반화하는 데 한계가 있다. | Observations at 15,000 truck visits per day were limited to two days, restricting the generalizability of the results at this volume. |
| 466 | 결론 | 향후 연구에서는 다양한 작업 수요와 무작위 운영 지연을 고려하고, 시간 가중치를 달리하여 재학습한 정책을 평가할 필요가 있다. | 향후 연구에서는 작업 수요의 변동성과 확률적 운영 지연을 반영한 환경에서 제안 정책의 강건성을 검증하고, 시간 가중치를 달리하여 재학습한 정책의 성능 변화를 분석할 필요가 있다. | Future work should assess the robustness of the proposed policy under variable demand and stochastic operating delays and examine how performance changes when the policy is retrained with different time weights. |

## 영문 표현과 국문 대조 10건

| 번호 | 위치 | 영문 교정 전 | 영문 반영 | 대응 국문 |
|---|---|---|---|---|
| 467 | 2.2 | Uncited settings are assumptions. | Parameter values without cited sources are model assumptions. | 445번과 같은 문장 |
| 468 | 2.4 | The gaps peaked on busy days. | Performance differences were largest on days with high truck volumes. | 448번과 같은 문장 |
| 469 | 3.4 | Tied candidates contribute zero. | A mirrored pair with equal costs contributes zero to the update. | 대칭 쌍을 이루는 두 후보의 합산 비용이 같으면 해당 방향의 기여도는 0이다. |
| 470 | 3.6 | After each run, we flag failure if any daily mean exceeds three times SPT's on the same day. | A simulation run is classified as a failure if the daily mean truck turn time on any day exceeds three times the corresponding mean under SPT. | 456번과 같은 문장 |
| 471 | 3.6 | The primary verdicts also agreed for the planned window | The primary evaluation outcomes also agreed for the planned window | 사전에 정한 2~29일차와 실제 분석한 3~30일차의 주 평가 결과도 일치하였다. |
| 472 | 4.2 | ES cut weighted cost | ES reduced weighted cost | 개발 시나리오에서 ES는 SPT 대비 가중 비용을 8.63% 절감하였다 |
| 473 | 4.3 | ES† saved the most | ES† achieved the largest reduction in weighted cost | 동일한 초기 정책을 사용한 방법 중 ES†가 개발 시나리오와 E~G 각각에서 가장 높은 가중 비용 절감률을 보였다 |
| 474 | 4.4 | At the distances reached by GRPO and GSPO, moving along the ES† direction barely changed validation cost. | Scaling the ES† update to match the magnitude of each policy-gradient update resulted in only a small change in validation cost relative to the initial policy. | 458번과 같은 문장 |
| 475 | 4.5 | Calls with both move types enter both bars. | Vessel calls involving both discharge and loading were included in both groups. | 양하와 적하를 모두 수행한 기항은 양하 집단과 적하 집단에 각각 포함하였다. |
| 476 | 4.5 | Below about 208, roughly three times the training weight, ES cost less than SPT in every test scenario. | For time weights below 208, ES incurred a lower weighted cost than SPT in every test scenario. This threshold is approximately three times the time weight used during training. | 손익분기 시간 가중치의 최솟값인 208은 학습에 사용한 시간 가중치의 약 3배이다. 시간 가중치가 208 미만일 때 모든 시험 시나리오에서 ES의 가중 비용이 SPT보다 낮았다. |

## 반영 기준과 검증

- [작성 지침](../../rules/thesis-writing-harness.md#학술-문체와-비교-기준)에 연구 행위와 측정 대상, 방법과 절차, 결과와 비교, 해석과 한계, 영문 표현에 대한 원칙 5개 및 교정 후 점검 항목 5개를 추가했다.
- 454번에서 순위 점수의 부호와 동점 처리, 456번에서 일별 비교 기준인 3배 초과를 유지했다. 463번은 두 일정에서 대칭 쌍 중 같은 후보의 비용이 더 낮은 비율로 정의했다. 466번은 시간 가중치를 달리한 재학습을 명시하여 4.5절의 고정 정책 비용 계산과 구분했다.
- 473번과 같은 문단의 비용 지표와 비교 기준을 명확히 하였다. 4.3절의 −0.60%에서 부호와 수치가 한 줄에 놓이도록 점검했다. 국문에서 그림 7, 표 6, 그림 8을 처음 설명한 문단 뒤로 옮기고 결론 제목과 첫 문단을 같은 단에 배치했다.
- [원고 수치](../../../docs/paper/v7/es-manuscript-numbers.json)와 주요 결과를 대조했다. 학습과 실험을 다시 수행하지 않았다. 초록, 장과 절 제목 20개, 식 (1)~(5), 표 7개와 그림 10개의 내용, 참고문헌 37편과 DOI를 유지했다.
- 양쪽 원고의 영문 초록, 도표 영문 제목 17개, 문헌 인용 53곳과 인용 순서가 일치했다. 국문 Word의 수식 개체 29개와 인용 위첨자를 대조했다. Word 문서 구조 검사에서 원본과 같은 경고 16건을 확인했고 추가 경고는 없었다.
- 국문 Word 출력은 13쪽이며 첫 쪽 영문 초록은 10줄이다. 영문은 11쪽에서 12쪽으로 늘었다. 두 PDF에서 책갈피 20개를 확인했다. 공식 영문 양식에서 단 너비 초과와 미해결 참조가 없었다. 투고용 ZIP 안의 원본 20개를 별도 폴더에서 조판하여 12쪽의 추출 글자와 96dpi 화면이 모두 일치함을 확인했다. 제목으로 저장한 영문 파일과 투고용 사본은 PDF와 ZIP 모두 각각 일치했다.
